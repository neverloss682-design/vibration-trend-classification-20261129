#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun).

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...elapsed days...], "values": [...]} and writes
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output). Python 3.13 standard library only.

Method, all in log10 space with medians throughout (glitches, cycles
and heavy tails cannot dominate a median):
  * low inactive floor readings are split off by the largest log gap
    below a low absolute level;
  * rules A/B (fewer than 15 active readings, or active span under
    14 days) give insufficient_data;
  * a change-point scan compares a trailing pre window with a short
    post window; the earliest split that clears the bar and persists
    is the change; early/mid/late post levels give
    sustained_rise / step_stable / spike_recovery;
  * onset is localised with 3-day post windows around the detected
    change (half-way level for steps, a low fraction for rises and
    spikes, with a persistence horizon so a cycle peak cannot fire);
  * with no confirmed change, rule C (a 2-5 reading elevated tail
    under 7 days from its midpoint) gives insufficient_data, else
    no_change.
"""
import bisect
import json
import math
import os


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return None
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def _sigma_diff(t, y):
    """Short-lag noise scale (dex) from consecutive close readings."""
    d = []
    for i in range(len(t) - 1):
        if 0 < t[i + 1] - t[i] <= 2.0:
            d.append(abs(y[i + 1] - y[i]))
    if len(d) < 8:
        return 0.02
    # Clamped at 0.06, not higher: adjacent differences also pick up
    # cycle swings (a 7-day cycle looks like noise to this estimator),
    # but the window medians average the cycle out, so the effective
    # noise for the score standard errors is smaller than the raw
    # short-term variability.
    return min(max(1.4826 * med(d) / math.sqrt(2.0), 0.015), 0.06)


def _floor_split(t, v):
    """Return active (times, log10 values); drop low floor readings."""
    n = len(v)
    lg = [math.log10(x) for x in v]
    order = sorted(range(n), key=lambda i: lg[i])
    slg = [lg[i] for i in order]
    gaps = []
    for k in range(1, n):
        if k > 0.8 * n:
            break
        gaps.append((slg[k] - slg[k - 1], k))
    gaps.sort(reverse=True)
    for gap, k in gaps:
        if gap <= 0.10:
            break
        low_max = 10.0 ** slg[k - 1]
        low_med = 10.0 ** med(slg[:k])
        up_med = med(slg[k:])
        if (low_max <= 0.25 and low_max < 0.65 * (10.0 ** up_med)
                and low_med < 0.3 * (10.0 ** up_med)):
            keep = set(order[k:])
            return ([t[i] for i in range(n) if i in keep],
                    [lg[i] for i in range(n) if i in keep])
    return list(t), lg


def _glitch_flags(t, y):
    """Flag isolated single readings whose neighbours agree with each
    other but not with the reading (used only for rule C counting)."""
    n = len(y)
    fl = [False] * n
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        nb = [y[j] for j in range(lo, hi) if j != i]
        left = [y[j] for j in range(lo, i)]
        right = [y[j] for j in range(i + 1, hi)]
        if len(nb) < 3 or not left or not right:
            continue
        if abs(med(left) - med(right)) > 0.15:
            continue
        if abs(y[i] - med(nb)) > 0.40:
            fl[i] = True
    return fl


def _win_med(t, y, lo, hi):
    """Median of y for lo <= t <= hi; (median, count)."""
    i0 = bisect.bisect_left(t, lo)
    i1 = bisect.bisect_right(t, hi)
    if i0 >= i1:
        return None, 0
    return med(y[i0:i1]), i1 - i0


def _scan(at, ay, sig):
    """Score every 2-day split twice: a detection score with a 7-day
    post window (averages a cycle out) and a localisation score with
    a 3-day post window (sharp in time). The pre window is 42 days so
    it does not fill with post-change values just past the onset.
    Returns (tau, s_det, se_det, s_loc, se_loc)."""
    n = len(at)
    t0, t1 = at[0], at[-1]
    scored = []
    tau = t0 + 2.0
    while tau < t1:
        ip = bisect.bisect_left(at, tau)
        if ip >= 6 and n - ip >= 7:
            if at[ip - 1] - at[0] >= 10.0 and at[-1] - at[ip] >= 14.0:
                pm, pn = _win_med(at, ay, tau - 42.0, tau)
                if pn < 4:
                    pm, pn = _win_med(at, ay, tau - 84.0, tau)
                if pm is not None and pn >= 4:
                    qd, qdn = _win_med(at, ay, tau, tau + 7.0)
                    if qdn < 3:
                        qd, qdn = _win_med(at, ay, tau, tau + 14.0)
                    ql, qln = _win_med(at, ay, tau, tau + 3.0)
                    if qln < 2:
                        ql, qln = _win_med(at, ay, tau, tau + 7.0)
                    if qln < 2:
                        ql, qln = _win_med(at, ay, tau, tau + 14.0)
                    if qd is not None and qdn >= 3 and ql is not None:
                        se_d = 1.253 * sig * math.sqrt(1.0 / pn + 1.0 / qdn)
                        se_l = 1.253 * sig * math.sqrt(1.0 / pn + 1.0 / qln)
                        scored.append((tau, qd - pm, se_d, ql - pm, se_l, qln))
        tau += 2.0
    return scored


def _detect(scored):
    """Earliest split clearing the bar whose score persists.

    Persistence is the median score over the next 14 days: a cycle
    high phase lasts ~10 days, so a 7-day look cannot tell it from a
    change, but over 14 days the following low phase drags the median
    down. A very large single jump is accepted on its own (a short
    spike, whose later scores collapse once it recovers)."""
    if not scored:
        return None
    if not any(s > max(0.055, 3.0 * se) or sl > max(0.055, 3.0 * sel)
               for _, s, se, sl, sel, _q in scored):
        return None
    for tau, s, se, sl, sel, qln in scored:
        if s <= max(0.055, 3.0 * se) and sl <= max(0.055, 3.0 * sel):
            continue
        if s > max(0.12, 5.0 * se):
            return tau  # jump too large to be a cycle phase
        if qln >= 3 and sl > max(0.15, 4.0 * sel):
            return tau  # short spike: sharp in the 3-day score,
            # invisible to the 7-day score once it recovers
        later = [s2 for tau2, s2, _e2, _l2, _f2, _q2 in scored
                 if tau <= tau2 <= tau + 14.0]
        if len(later) >= 2:
            if med(later) > max(0.06, 2.5 * se):
                return tau
        elif s > max(0.065, 3.5 * se):
            return tau
    return None


def _shape(at, ay, tau0, pre):
    """Classify the post-change shape; also return early post level."""
    span = at[-1] - tau0
    early, _ = _win_med(at, ay, tau0, tau0 + 0.25 * span)
    if early is None:
        early, _ = _win_med(at, ay, tau0, at[-1])
    mid, _ = _win_med(at, ay, tau0 + 0.375 * span, tau0 + 0.625 * span)
    late, _ = _win_med(at, ay, tau0 + 0.75 * span, at[-1])
    if late is None:
        late = mid if mid is not None else early
    if early is None or late is None:
        return "step_stable", early
    # spike: elevation then recovery most of the way back to baseline,
    # and no similar elevation earlier (a recurring cycle peak is not
    # a spike). The peak level is read from the highest 3-day window
    # in the first 10 days: a short spike is diluted away by a long
    # early window, so the peak must be read from a short one.
    peak = None
    w = tau0
    while w < tau0 + 10.0:
        m3, n3 = _win_med(at, ay, w, w + 3.0)
        if m3 is not None and n3 >= 2 and (peak is None or m3 > peak):
            peak = m3
        w += 3.0
    if peak is not None and peak - pre > 0.06 and late - pre < 0.4 * (peak - pre) \
            and peak - late > 0.06:
        thr_e = pre + 0.5 * (peak - pre)
        idx = [i for i in range(len(at))
               if at[i] >= tau0 and at[i] < tau0 + 10.0 and ay[i] > thr_e]
        if len(idx) >= 3 and at[idx[-1]] - at[idx[0]] >= 2.0:
            # highest 7-day pre window median
            hi_pre = None
            w = tau0 - 7.0
            while w >= at[0] + 7.0:
                m7, n7 = _win_med(at, ay, w - 7.0, w)
                if n7 >= 3 and (hi_pre is None or m7 > hi_pre):
                    hi_pre = m7
                w -= 7.0
            if hi_pre is None or peak - hi_pre > 0.05:
                return "spike_recovery", early
    # rise: the post segment keeps climbing (Theil-Sen slope over
    # 7-day bin medians, so a cycle cannot fake a trend). Bins start
    # 7 days after onset so a step's ramp tail is not read as a rise.
    # (5-day bins alias a 20-day cycle into a trend; 7-day bins
    # average it better.)
    bins = []
    b = tau0 + 7.0
    while b < at[-1]:
        m7, n7 = _win_med(at, ay, b, min(at[-1], b + 7.0))
        if m7 is not None and n7 >= 2:
            bins.append((0.5 * (b + min(at[-1], b + 7.0)), m7))
        b += 7.0
    if len(bins) >= 5:
        slopes = []
        for i in range(len(bins)):
            for j in range(i + 1, len(bins)):
                if bins[j][0] > bins[i][0]:
                    slopes.append((bins[j][1] - bins[i][1])
                                  / (bins[j][0] - bins[i][0]))
        slope = med(slopes)
        if slope is not None and slope * (at[-1] - tau0) > 0.10:
            return "sustained_rise", early
    elif mid is not None and late - mid > 0.05:
        return "sustained_rise", early
    if late - early > 0.10:
        return "sustained_rise", early
    return "step_stable", early


def _localise(scored, tau_det):
    """Pinpoint onset from the scan scores: the earliest split whose
    score clears a moderate bar and stays clear for the next seven
    splits (a 14-day horizon, longer than a cycle high phase). A cycle
    peak fails because the score collapses when the following dip
    enters the post window; a real change stays clear. Falls back to
    the earliest clearing split, then to the detection split."""
    by_tau = {t: (s, se) for t, _sd, _sed, s, se, _q in scored}
    cands = [t for t, *_ in scored
             if tau_det - 14.0 <= t <= tau_det + 14.0]

    def clear(t):
        s, se = by_tau[t]
        return s > max(0.06, 2.0 * se)

    for x in cands:
        if not clear(x):
            continue
        ev = [clear(x + d) for d in (0, 2, 4, 6, 8, 10, 12, 14)
              if x + d in by_tau]
        if len(ev) >= 2 and all(ev):
            return x
    # No split stays clear for a full horizon (noisy scores): fall
    # back to the earliest clearing split at or after the detection
    # split -- never to one before it, which is usually a cycle high
    # -- and then to the detection split itself.
    for x in cands:
        if x >= tau_det and clear(x):
            return x
    return tau_det


def _rule_c(at, ay, sig):
    """No confirmed change: rule C (short elevated tail) or no_change."""
    n = len(at)
    base = med(ay)
    srt = sorted(ay)
    p90 = srt[min(n - 1, int(0.9 * (n - 1)))]
    thr = max(base + 0.07, p90 + 0.02)
    gl = _glitch_flags(at, ay)
    count, dips, first = 0, 0, None
    i = n - 1
    while i >= 0:
        if gl[i]:
            i -= 1
            continue
        if ay[i] > thr:
            count += 1
            first = i
            i -= 1
        else:
            dips += 1
            if dips >= 2:
                break
            i -= 1
    if first is None or first == 0 or count < 2 or count > 5:
        return "no_change", None
    t_first, t_last, t_pre = at[first], at[-1], at[first - 1]
    if t_last - 0.5 * (t_pre + t_first) >= 7.0:
        return "no_change", None
    tail = [ay[j] for j in range(first, n) if not gl[j]]
    if len(tail) >= 2 and med(tail[-2:]) < med(tail[:2]) - 0.10:
        return "no_change", None  # decaying restart transient
    pre_vals = sorted(ay[:first])
    ep90 = pre_vals[min(len(pre_vals) - 1, int(0.9 * (len(pre_vals) - 1)))]
    tail_hi = [ay[j] for j in range(first, n) if not gl[j] and ay[j] > thr]
    if med(tail_hi) - ep90 < 0.05:
        return "no_change", None  # return to an earlier high regime
    return "insufficient_data", None


def classify(ts, vs):
    try:
        pairs = sorted((float(t), float(v)) for t, v in zip(ts, vs)
                       if math.isfinite(float(t)) and math.isfinite(float(v))
                       and float(v) > 0)
    except (TypeError, ValueError):
        return "insufficient_data", None
    if len(pairs) < 4:
        return "insufficient_data", None
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    at, ay = _floor_split(ts, vs)
    if len(at) < 15 or at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    sig = _sigma_diff(at, ay)
    scored = _scan(at, ay, sig)
    tau_det = _detect(scored)
    if tau_det is None:
        return _rule_c(at, ay, sig)
    # Localise first: the shape windows must start at the onset
    # estimate, not at the detection split (a 7-day post window can
    # fire several days before a ramp, which would drag the early
    # post level down with pre-change readings).
    onset = _localise(scored, tau_det)
    onset = min(max(onset, at[0]), at[-1])
    pre, pn = _win_med(at, ay, onset - 42.0, onset)
    if pn < 4:
        pre, pn = _win_med(at, ay, onset - 84.0, onset)
    if pre is None:
        return "no_change", None
    label, early = _shape(at, ay, onset, pre)
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = classify(data.get("timestamps"),
                                    data.get("values"))
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label,
               "onset_time": (round(onset, 4) if onset is not None
                              else None)}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
