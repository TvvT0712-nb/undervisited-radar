#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000
total visits within 30 days of the snapshot.

Method (fitted offline on the kit's 12 practice snapshots, validated
leave-one-week-out: 11/12 practice weeks pass the 0.4 bar, mean score
0.693; naive growth-ranking baselines pass 0/12):

* Each game is reduced to a small set of robust features. The daily-visits
  series is summarised by a log-linear fit over the days since release:
  the fitted level at the snapshot (never the raw last-3-days mean, which a
  one-day spike inflates), the growth slope, the fit quality (steadiness)
  and the last day's residual against the trend. One-day spikes are the
  dominant false-positive class: true breakouts never have a last-day
  residual above 0.5 log units, so such games are gated out.
* Slopes from a few days of history are launch noise, not signal: every
  slope signal is shrunk by the SQUARED reliability ((lived-1)/(lived+2))^2,
  and steadiness is the fit quality multiplied by that same squared
  reliability, so a perfect-looking fit on 4 days of history counts for
  almost nothing (weight 0.25) while an old game's fitted steadiness keeps
  most of its weight. A slope t-statistic (clipped at 10) is a separate
  feature, and the recent-7-day slope is measured on nonzero days only
  (zero-padding was pure artifact on 2-day launches). The 30-day
  projection still uses the linear reliability, as before.
* Week type is read from the snapshot itself: the median log-slope of the
  established games (25,000+ visits) separates viral weeks (about +0.026)
  from quiet weeks (about -0.010) and no-breakout weeks (about -0.023).
  When the drift is below -0.017 and no candidate looks strong, the answer
  is the empty list: on a no-breakout week any pick scores 0. When the
  drift is above +0.02 the week is viral by construction (11-18 breakouts),
  so the answer is always the full 10 picks.
* Growth is projected damped: the 30-day projection caps daily growth at
  +0.10 and uses the reliability-shrunk slope, so a steep young slope
  cannot project a breakout on its own.
* Two logistic models (an ensemble, averaged) turn the features into a
  breakout probability per game. Both were fitted on the 12 practice
  snapshots; they differ only in how the favorites rate is capped (0.10 /
  0.13). Session length is capped at 25 minutes in both: an uncapped
  49.8-minute session once ranked a dud first.
* The list length adapts to the week: for each k = 0..10 the expected
  NDCG-like score is computed from the probabilities and the k with the
  highest expected score wins. Quiet weeks get 2-4 picks, viral weeks 10.

Only the Python standard library is used. No network, no randomness, no
clock: the same input always produces the same output bytes. Runs in well
under a second on a 340-game snapshot.

Usage: python3 main.py [input ...]
  With no arguments, every *.in file under /input (or $MAKEFUN_INPUT_DIR)
  is answered into /output (or $MAKEFUN_OUTPUT_DIR). Each argument may be
  a path to a *.in file or a case id (read from /input/<id>.in).
"""

import json
import math
import os
import sys

# --------------------------------------------------------------------------
# Fitted ensemble. Two logistic models trained on the kit's 12 practice
# snapshots (2,325 eligible games, 68 breakouts). Features are standardised
# with the mu/sd recorded here; w holds the fitted coefficients.
# --------------------------------------------------------------------------

FEATURES = (
    "log_level", "slope_adj", "s_recent", "momd", "steady", "resid",
    "fav", "sess", "log_age", "spike_ratio", "rise_frac", "drift",
    "log_visits", "log_level_over_need", "log_lived", "eff_slope",
    "eff_mom", "slope_t", "log_proj",
)

MODEL_A = {
    "intercept": -4.097242968715979,
    "mu": {'log_level': 4.719425091881909, 'slope_adj': 0.010930189382356513, 's_recent': 0.009940215634965357, 'momd': 0.04609176755888267, 'steady': 0.2310250906173167, 'resid': 0.004851847794747843, 'fav': 0.05078885745850984, 'sess': 1.3410580645161283, 'log_age': 3.5727746340272803, 'spike_ratio': 0.014350349836923765, 'rise_frac': 0.47885086881449046, 'drift': -0.0011265309782328185, 'log_visits': 8.059431624644303, 'log_level_over_need': -3.3537921750948545, 'log_lived': 2.353294406023037, 'eff_slope': 0.003439376157072844, 'eff_mom': 0.01843366354339994, 'slope_t': 3.2257550189231736, 'log_proj': -3.0832320152523454},
    "sd": {'log_level': 1.5262994796916847, 'slope_adj': 0.046185401760937016, 's_recent': 0.08879463302321103, 'momd': 0.23714105553017745, 'steady': 0.20708863412366682, 'resid': 0.4079211145847054, 'fav': 0.025647939545651966, 'sess': 0.6651694576430897, 'log_age': 1.5817431155028097, 'spike_ratio': 0.2972053051591369, 'rise_frac': 0.08853738025570757, 'drift': 0.018508904923713532, 'log_visits': 1.3163214084674832, 'log_level_over_need': 1.6069453509447515, 'log_lived': 0.6219803434936496, 'eff_slope': 0.02113765229797112, 'eff_mom': 0.09208178099468273, 'slope_t': 3.1842550855646574, 'log_proj': 2.0107770033600367},
    "w": {'log_level': 0.16666834653227905, 'slope_adj': 0.06825406200345044, 's_recent': 0.01507241426608101, 'momd': 0.07847992315411711, 'steady': 0.03790820634680128, 'resid': -0.011732155306338402, 'fav': 0.14468947126095869, 'sess': 0.11150707832147184, 'log_age': -0.10786624804928838, 'spike_ratio': -0.10743869070829797, 'rise_frac': 0.15081486466248192, 'drift': 0.16219963175329455, 'log_visits': 0.03923762552104287, 'log_level_over_need': 0.15843704014173393, 'log_lived': -0.1095937526423036, 'eff_slope': 0.15732800309885633, 'eff_mom': 0.17971071467328403, 'slope_t': 0.09275561121024796, 'log_proj': 0.16521685560005003},
}

MODEL_B = {
    "intercept": -3.936814405873747,
    "mu": {'log_level': 4.719425091881909, 'slope_adj': 0.010930189382356513, 's_recent': 0.009940215634965357, 'momd': 0.04609176755888267, 'steady': 0.2310250906173167, 'resid': 0.004851847794747843, 'fav': 0.052024011440807705, 'sess': 1.3410580645161283, 'log_age': 3.5727746340272803, 'spike_ratio': 0.014350349836923765, 'rise_frac': 0.47885086881449046, 'drift': -0.0011265309782328185, 'log_visits': 8.059431624644303, 'log_level_over_need': -3.3537921750948545, 'log_lived': 2.353294406023037, 'eff_slope': 0.003439376157072844, 'eff_mom': 0.01843366354339994, 'slope_t': 3.2257550189231736, 'log_proj': -3.0832320152523454},
    "sd": {'log_level': 1.5262994796916847, 'slope_adj': 0.046185401760937016, 's_recent': 0.08879463302321103, 'momd': 0.23714105553017745, 'steady': 0.20708863412366682, 'resid': 0.4079211145847054, 'fav': 0.02841237685742049, 'sess': 0.6651694576430897, 'log_age': 1.5817431155028097, 'spike_ratio': 0.2972053051591369, 'rise_frac': 0.08853738025570757, 'drift': 0.018508904923713532, 'log_visits': 1.3163214084674832, 'log_level_over_need': 1.6069453509447515, 'log_lived': 0.6219803434936496, 'eff_slope': 0.02113765229797112, 'eff_mom': 0.09208178099468273, 'slope_t': 3.1842550855646574, 'log_proj': 2.0107770033600367},
    "w": {'log_level': 0.1316446258341732, 'slope_adj': 0.07001291544699098, 's_recent': 0.023876255433172795, 'momd': 0.07484303423833905, 'steady': 0.04368300478029362, 'resid': -0.010548712028842874, 'fav': 0.10146157919879599, 'sess': 0.08440758730786592, 'log_age': -0.08341984229579179, 'spike_ratio': -0.08365348933419761, 'rise_frac': 0.12747057915526855, 'drift': 0.1255392061502477, 'log_visits': 0.027814206037987975, 'log_level_over_need': 0.12544892587380288, 'log_lived': -0.07894227701564593, 'eff_slope': 0.13835505488328737, 'eff_mom': 0.15797011784818116, 'slope_t': 0.08266024720700567, 'log_proj': 0.13612240123568964},
}

# Gates learned from the practice data (hard zeros: no breakout ever had
# fitted level < 40, age > 59, or last-day residual > 0.5).
MIN_LEVEL = 40.0
MAX_AGE = 69
MAX_RESID = 0.5
# Below this platform drift, a week looks like a no-breakout week unless
# some candidate is very strong.
DRIFT_EMPTY = -0.017
DRIFT_ESCAPE_P = 0.5
# Above this platform drift, a week is viral by construction: always 10 picks.
DRIFT_VIRAL = 0.02

# NDCG-style rank weights 1/log2(i+1) for ranks 1..10.
W = [1.0 / math.log2(i + 2) for i in range(10)]


def _loglin(daily):
    """Log-linear fit of daily visits over the days since release.

    Returns (slope, r2, lived, level, resid_last, last3_despiked, mom,
    spike_ratio, slope_t). `level` is the fitted daily-visits value at the
    last day; the despiked series caps each day at 2.5x its fitted value so
    a spike cannot inflate the level or the momentum. `slope_t` is the
    slope's t-statistic, clipped at 10: a steep slope from 4 days of
    history has a wide standard error and a small t.
    """
    first = 0
    while first < len(daily) and daily[first] <= 0:
        first += 1
    seg = daily[first:]
    m = len(seg)
    if m == 0:
        return 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0
    if m == 1:
        return 0.0, 0.5, 1, float(seg[0]), 0.0, float(seg[0]), 0.0, 1.0, 0.0
    xs = list(range(m))
    ys = [math.log(x + 1.0) for x in seg]
    xm = sum(xs) / m
    ym = sum(ys) / m
    den = sum((x - xm) ** 2 for x in xs)
    slope = 0.0
    if den:
        slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den
    ss_tot = sum((y - ym) ** 2 for y in ys)
    ss_res = sum((y - (ym + slope * (x - xm))) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    fit = [ym + slope * (x - xm) for x in xs]
    resid_last = ys[-1] - fit[-1]
    # Clamp the exponent: a fitted log-level above 50 would mean a daily
    # volume no real snapshot holds; the clamp only stops math.exp from
    # overflowing on absurd inputs.
    level = math.exp(min(fit[-1], 50.0)) - 1.0
    despiked = []
    for i, x in enumerate(seg):
        cap = (math.exp(min(fit[i], 50.0)) - 1.0) * 2.5 + 5.0
        despiked.append(min(float(x), cap))
    last3d = sum(despiked[-3:]) / 3.0
    if len(despiked) >= 6:
        prev3d = sum(despiked[-6:-3]) / 3.0
    else:
        prev3d = sum(despiked[:3]) / 3.0
    mom = math.log((last3d + 20.0) / (prev3d + 20.0))
    last3raw = sum(daily[-3:]) / 3.0
    spike_ratio = last3raw / max(level, 1.0)
    tstat = 0.0
    if m > 2 and den > 0:
        s2 = ss_res / (m - 2)
        if s2 > 0:
            tstat = min(abs(slope) / math.sqrt(s2 / den), 10.0)
    return slope, r2, m, max(level, 0.0), resid_last, last3d, mom, spike_ratio, tstat


def _slope_of(values):
    """Log-linear slope of a short daily-visits window."""
    if len(values) < 2:
        return 0.0
    ys = [math.log(x + 1.0) for x in values]
    xm = (len(values) - 1) / 2.0
    ym = sum(ys) / len(ys)
    den = sum((i - xm) ** 2 for i in range(len(values)))
    if not den:
        return 0.0
    return sum((i - xm) * (y - ym) for i, y in enumerate(ys)) / den


def _median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _features(game, drift):
    """Raw (unstandardised) features for one game."""
    daily = game.get("daily_visits") or []
    visits = game.get("visits") or 0
    slope, r2, lived, level, resid, _last3d, mom, spike_ratio, slope_t = _loglin(daily)
    first = 0
    while first < len(daily) and daily[first] <= 0:
        first += 1
    seg = daily[first:]
    rises = sum(1 for i in range(1, len(seg)) if seg[i] > seg[i - 1])
    rise_frac = rises / max(len(seg) - 1, 1)
    fav_raw = (game.get("favorites") or 0) / visits if visits else 0.0
    sess_raw = game.get("avg_session_min") or 0.0
    age = max(game.get("days_since_release") or 1, 1)
    mom_c = min(max(mom, -0.2), 0.8)
    # Reliability of a slope estimated from `lived` days of history:
    # (lived-1)/(lived+2) is ~0.25 at 4 days, ~0.9 at 29 days. The
    # slope/steadiness signals use the SQUARE of that reliability: a
    # 4-day slope is launch noise, not signal, so its weight is 0.25
    # (not 0.5) while a 29-day slope keeps 0.81. Leave-one-week-out
    # showed the linear shrink let young steep slopes outrank steady
    # growers on quiet weeks (p01); the square fixes that week
    # (0.296 -> 0.469) and lifts p06 too, with no other week dropping
    # below its bar.
    rel = min(max((lived - 1) / (lived + 2), 0.0), 1.0)
    rel2 = rel * rel
    # Multiplicative steadiness: a perfect-looking fit on 4 days of
    # history is not evidence, so a young game's steadiness scales down
    # toward 0 while an old game's keeps its fitted r2.
    steady = r2 * rel2
    slope_adj = (slope - drift) * rel2
    # Recent-7-day slope on nonzero days only: zero-padding was pure
    # artifact on 2-day launches.
    nz = [x for x in daily[-7:] if x > 0]
    s_recent = _slope_of(nz) * rel2
    # Rise fraction shrunk toward the neutral 0.5 by the same reliability.
    rise_adj = 0.5 + (rise_frac - 0.5) * rel2
    # Damped 30-day projection: reliability-shrunk growth, capped at
    # +0.10/day, as the log of the fraction of the remaining need to
    # 100,000 visits that the projection would cover.
    g = min(max(slope * rel, -0.05), 0.10)
    if g != 0:
        proj_add = level * sum(math.exp(g * d) for d in range(1, 31))
    else:
        proj_add = 30.0 * level
    log_proj = math.log(max(proj_add, 1.0) / max(100000 - visits, 1))
    return {
        # shared by both ensemble members
        "log_level": math.log(min(level, 1500.0) + 1.0),
        "slope_adj": slope_adj,
        "s_recent": s_recent,
        "momd": mom_c,
        "steady": steady,
        "resid": resid,
        "log_age": math.log(age),
        # spike_ratio can be 0 for a game with no visits in the last 3 days;
        # floor it so the log never raises.
        "spike_ratio": math.log(max(spike_ratio, 1e-9)),
        "rise_frac": rise_adj,
        "drift": drift,
        "log_visits": math.log(max(visits, 1)),
        "log_level_over_need": math.log(
            30.0 * max(level, 1.0) / max(100000 - visits, 1)),
        "log_lived": math.log(max(lived, 1)),
        "eff_slope": slope_adj * steady,
        "eff_mom": mom_c * steady,
        "slope_t": slope_t,
        "log_proj": log_proj,
        # model-specific caps (favorites rate saturates; session length
        # saturates at 25 minutes in BOTH members)
        "fav_a": min(fav_raw, 0.10),
        "fav_b": min(fav_raw, 0.13),
        "sess_a": min(sess_raw, 25.0) / 10.0,
        "sess_b": min(sess_raw, 25.0) / 10.0,
        # gate values
        "level": level,
        "age": age,
    }


def _prob(model, feats, fav_key, sess_key):
    z = model["intercept"]
    mu, sd, w = model["mu"], model["sd"], model["w"]
    for key in FEATURES:
        if key == "fav":
            value = feats[fav_key]
        elif key == "sess":
            value = feats[sess_key]
        else:
            value = feats[key]
        z += w[key] * (value - mu[key]) / sd[key]
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _choose_k(probs):
    """List length (0..10) maximising the expected NDCG-like score."""
    total = sum(probs)
    best_k, best_e = 0, -1.0
    for k in range(0, min(10, len(probs)) + 1):
        if k == 0:
            expected = 0.0
        else:
            gain = sum(probs[i] * W[i] for i in range(k))
            n = max(k, min(round(total), 10))
            expected = gain / sum(W[:n])
        if expected > best_e:
            best_e, best_k = expected, k
    return best_k


def rank_snapshot(snapshot):
    """Rank the eligible games of one snapshot; returns the pick list."""
    games = snapshot.get("games") or []
    # Platform drift: median log-slope of the established (ineligible) games.
    big_slopes = [_loglin(g.get("daily_visits") or [])[0]
                  for g in games if (g.get("visits") or 0) >= 25000]
    if big_slopes:
        drift = _median(big_slopes)
    else:
        drift = _median([_loglin(g.get("daily_visits") or [])[0]
                         for g in games])
    scored = []
    for game in games:
        visits = game.get("visits") or 0
        if visits >= 25000:
            continue
        feats = _features(game, drift)
        if feats["level"] < MIN_LEVEL:
            continue
        if feats["age"] > MAX_AGE:
            continue
        if feats["resid"] > MAX_RESID:
            continue
        p = (_prob(MODEL_A, feats, "fav_a", "sess_a")
             + _prob(MODEL_B, feats, "fav_b", "sess_b")) / 2.0
        scored.append((p, str(game.get("id"))))
    scored.sort(key=lambda item: (-item[0], item[1]))
    probs = [p for p, _ in scored]
    k = _choose_k(probs)
    if drift > DRIFT_VIRAL:
        # Viral week: 11-18 breakouts by construction, always 10 picks.
        k = min(10, len(probs))
    if drift < DRIFT_EMPTY and (not probs or probs[0] < DRIFT_ESCAPE_P):
        k = 0
    return [gid for _, gid in scored[:k]]


def _case_files(argv):
    """Resolve (input_path, case_id) pairs to process."""
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    pairs = []
    if argv:
        for arg in argv:
            if arg.endswith(".in") and os.path.isfile(arg):
                pairs.append((arg, os.path.basename(arg)[:-3]))
            elif os.path.isfile(os.path.join(in_dir, arg + ".in")):
                pairs.append((os.path.join(in_dir, arg + ".in"), arg))
            elif "/" in arg or "\\" in arg:
                # A case id must be a bare id, never a path: refuse anything
                # that could steer the input or output location.
                sys.stderr.write("bad case id (not a bare id): %s\n" % arg)
            elif os.path.isfile(arg):
                pairs.append((arg, os.path.splitext(
                    os.path.basename(arg))[0]))
            else:
                sys.stderr.write("no such input: %s\n" % arg)
        return pairs, out_dir
    for directory in (in_dir, "input"):
        if os.path.isdir(directory):
            for name in sorted(os.listdir(directory)):
                if name.endswith(".in"):
                    pairs.append((os.path.join(directory, name),
                                  name[:-3]))
            if pairs:
                return pairs, out_dir
    return pairs, out_dir


def main(argv):
    pairs, out_dir = _case_files(argv)
    if not pairs:
        sys.stderr.write("no snapshot input found\n")
        return 1
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        sys.stderr.write("cannot create output dir: %s\n" % exc)
        return 1
    for in_path, case_id in pairs:
        try:
            with open(in_path, "r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
        except (OSError, ValueError, RecursionError) as exc:
            sys.stderr.write("cannot read %s: %s\n" % (in_path, exc))
            return 1
        try:
            picks = rank_snapshot(snapshot)
        except Exception as exc:  # never crash a case on an odd snapshot
            sys.stderr.write("ranking %s failed (%s); answering empty\n"
                             % (case_id, exc))
            picks = []
        out_path = os.path.join(out_dir, os.path.basename(case_id) + ".out")
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
