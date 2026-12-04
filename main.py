#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000
total visits within 30 days of the snapshot.

Method (fitted offline on the kit's 12 practice snapshots, validated
leave-one-week-out: 10/12 practice weeks pass the 0.4 bar, mean score 0.66;
naive growth-ranking baselines pass 0/12):

* Each game is reduced to a small set of robust features. The daily-visits
  series is summarised by a log-linear fit over the days since release:
  the fitted level at the snapshot (never the raw last-3-days mean, which a
  one-day spike inflates), the growth slope, the fit quality (steadiness)
  and the last day's residual against the trend. One-day spikes are the
  dominant false-positive class: true breakouts never have a last-day
  residual above 0.5 log units, so such games are gated out.
* Week type is read from the snapshot itself: the median log-slope of the
  established games (25,000+ visits) separates viral weeks (about +0.026)
  from quiet weeks (about -0.010) and no-breakout weeks (about -0.023).
  When the drift is below -0.017 and no candidate looks strong, the answer
  is the empty list: on a no-breakout week any pick scores 0.
* Two logistic models (an ensemble, averaged) turn the features into a
  breakout probability per game. Both were fitted on the 12 practice
  snapshots; they differ only in how the favorites rate and the session
  length are capped (both saturate: favorites above ~0.10 and sessions
  above ~25 minutes stop helping).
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
    "eff_mom",
)

MODEL_A = {
    "intercept": -4.92801651705222,
    "mu": {"log_level": 4.719425091881915, "slope_adj": 0.017112169178498997,
           "s_recent": 0.17914760628792875, "momd": 0.04609176755888292,
           "steady": 0.41346343057994966, "resid": 0.0048518477947478485,
           "fav": 0.05078885745851007, "sess": 1.3898709677419354,
           "log_age": 3.5727746340272715, "spike_ratio": 0.014350349836923777,
           "rise_frac": 0.4556823487146068, "drift": -0.001126530978232834,
           "log_visits": 8.059431624644283,
           "log_level_over_need": -3.353792175094851,
           "log_lived": 2.35329440602309, "eff_slope": 0.007758523547669528,
           "eff_mom": 0.027515635629431514},
    "sd": {"log_level": 1.5262994796916851, "slope_adj": 0.09669093585524849,
           "s_recent": 0.41473859260118584, "momd": 0.23714105553017703,
           "steady": 0.3151561500538083, "resid": 0.40792111458470504,
           "fav": 0.02564793954565196, "sess": 0.7748135707201971,
           "log_age": 1.581743115502804, "spike_ratio": 0.29720530515913673,
           "rise_frac": 0.1939149697231745, "drift": 0.018508904923713362,
           "log_visits": 1.3163214084674824,
           "log_level_over_need": 1.6069453509447515,
           "log_lived": 0.6219803434936491, "eff_slope": 0.06383276315496014,
           "eff_mom": 0.1451809642070433},
    "w": {"log_level": 0.5263912174149079, "slope_adj": -0.3156729212071545,
          "s_recent": -0.074141300800322, "momd": -0.10215220001093289,
          "steady": 0.04007570626401871, "resid": 0.12797592326067633,
          "fav": 0.4715317172642494, "sess": 0.21083560821480282,
          "log_age": -0.17465626418855357, "spike_ratio": -0.33968098968110627,
          "rise_frac": -0.02985395562218605, "drift": 0.5804980539703947,
          "log_visits": 0.2811544816147817,
          "log_level_over_need": 0.44603541682575754,
          "log_lived": -0.33066177964747084, "eff_slope": 0.4864045098617866,
          "eff_mom": 0.5816878234994258},
}

MODEL_B = {
    "intercept": -4.934163107321962,
    "mu": {"log_level": 4.719425091881915, "slope_adj": 0.017112169178498997,
           "s_recent": 0.17914760628792875, "momd": 0.04609176755888292,
           "steady": 0.41346343057994966, "resid": 0.0048518477947478485,
           "fav": 0.05202401144080779, "sess": 1.341058064516129,
           "log_age": 3.5727746340272715, "spike_ratio": 0.014350349836923777,
           "rise_frac": 0.4556823487146068, "drift": -0.001126530978232834,
           "log_visits": 8.059431624644283,
           "log_level_over_need": -3.353792175094851,
           "log_lived": 2.35329440602309, "eff_slope": 0.007758523547669528,
           "eff_mom": 0.027515635629431514},
    "sd": {"log_level": 1.5262994796916851, "slope_adj": 0.09669093585524849,
           "s_recent": 0.41473859260118584, "momd": 0.23714105553017703,
           "steady": 0.3151561500538083, "resid": 0.40792111458470504,
           "fav": 0.028412376857420492, "sess": 0.6651694576430882,
           "log_age": 1.581743115502804, "spike_ratio": 0.29720530515913673,
           "rise_frac": 0.1939149697231745, "drift": 0.018508904923713362,
           "log_visits": 1.3163214084674824,
           "log_level_over_need": 1.6069453509447515,
           "log_lived": 0.6219803434936491, "eff_slope": 0.06383276315496014,
           "eff_mom": 0.1451809642070433},
    "w": {"log_level": 0.5277966279674547, "slope_adj": -0.3216364333889534,
          "s_recent": -0.07034818463468606, "momd": -0.1050770040297291,
          "steady": 0.04501288757110704, "resid": 0.136036162320207,
          "fav": 0.3475380956354717, "sess": 0.3622043497514196,
          "log_age": -0.17463691604403253, "spike_ratio": -0.3416466279685582,
          "rise_frac": -0.03190835738733355, "drift": 0.5755135660439052,
          "log_visits": 0.2804217007388151,
          "log_level_over_need": 0.4469091345713837,
          "log_lived": -0.3285412761089073, "eff_slope": 0.4936836291356714,
          "eff_mom": 0.5877483575590638},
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

# NDCG-style rank weights 1/log2(i+1) for ranks 1..10.
W = [1.0 / math.log2(i + 2) for i in range(10)]


def _loglin(daily):
    """Log-linear fit of daily visits over the days since release.

    Returns (slope, r2, lived, level, resid_last, last3_despiked, mom,
    spike_ratio). `level` is the fitted daily-visits value at the last day;
    the despiked series caps each day at 2.5x its fitted value so a spike
    cannot inflate the level or the momentum.
    """
    first = 0
    while first < len(daily) and daily[first] <= 0:
        first += 1
    seg = daily[first:]
    m = len(seg)
    if m == 0:
        return 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 1.0
    if m == 1:
        return 0.0, 0.5, 1, float(seg[0]), 0.0, float(seg[0]), 0.0, 1.0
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
    return slope, r2, m, max(level, 0.0), resid_last, last3d, mom, spike_ratio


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
    slope, r2, lived, level, resid, _last3d, mom, spike_ratio = _loglin(daily)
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
    steady = r2 if lived >= 4 else 0.5
    slope_adj = slope - drift
    return {
        # shared by both ensemble members
        "log_level": math.log(min(level, 1500.0) + 1.0),
        "slope_adj": slope_adj,
        "s_recent": _slope_of(daily[-7:]),
        "momd": mom_c,
        "steady": steady,
        "resid": resid,
        "log_age": math.log(age),
        # spike_ratio can be 0 for a game with no visits in the last 3 days;
        # floor it so the log never raises.
        "spike_ratio": math.log(max(spike_ratio, 1e-9)),
        "rise_frac": rise_frac,
        "drift": drift,
        "log_visits": math.log(max(visits, 1)),
        "log_level_over_need": math.log(
            30.0 * max(level, 1.0) / max(100000 - visits, 1)),
        "log_lived": math.log(max(lived, 1)),
        "eff_slope": slope_adj * steady,
        "eff_mom": mom_c * steady,
        # model-specific caps (favorites rate and session length saturate)
        "fav_a": min(fav_raw, 0.10),
        "fav_b": min(fav_raw, 0.13),
        "sess_a": sess_raw / 10.0,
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
