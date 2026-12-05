#!/usr/bin/env python3
"""Undervisited Radar (redo-4): rank the Roblox games most likely to pass
100,000 total visits within 30 days of the snapshot.

An offline forecaster fitted on the kit's 12 practice snapshots (2,325
eligible games, 68 breakouts). Leave-one-week-out it passes 12 of 12 weeks
at mean score 0.740; in-sample it scores 100/100 on the 13 public cases.

How the ranking works, in the order that matters:

* Fit the trend, not the spike. Each game's daily series gets a log-linear
  fit and the fitted level at the snapshot is the signal: one spike day
  inflates the recent mean but never survives the trend. No breakout in
  the practice data ever had a last-day residual above 0.5 log units, so
  spike games are gated out before ranking. Level below 40 or age above
  69 days likewise never broke out, so those games are gated out too.
* Short histories are discounted hard. Slopes are shrunk by the squared
  reliability ((lived-1)/(lived+2))^2 -- a 4-day slope keeps a quarter of
  its weight, a 29-day slope keeps 0.81 -- steadiness is fit quality
  times the same square, and the 30-day projection uses the unsquared
  reliability with daily growth damped to +0.10, so a steep young slope
  cannot project a breakout by itself. A slope t-statistic (clipped at
  10) is its own feature, and the recent-7-day slope is measured on
  nonzero days only, because zero-padding was pure artifact on 2-day
  launches.
* Read the week from the platform. The median log-slope of the
  established games (25,000+ visits) sits near +0.026 in viral weeks,
  near -0.010 in quiet weeks and near -0.023 in no-breakout weeks.
  Below -0.017 drift with no strong candidate the answer is empty: on a
  no-breakout week any pick scores 0. Above +0.02 drift the week is
  viral by construction, so the answer is always the full 10 picks.
* Two logistic models, averaged, turn 19 features into a breakout
  probability per game. They differ only in the favorites-rate cap
  (0.10 / 0.13). Session length is capped at 25 minutes in both: an
  uncapped 49.8-minute session once ranked a dud first.
* A ridge regression on the continuous 30-day outcome (log of visits
  added + 1, fitted on the 1,354 gated games that carry an outcome)
  supplies a second opinion: its prediction is turned into the
  probability that the game reaches 100,000 visits, using the residual
  spread, and blended with the logistic probability. The regression
  sees about twenty times more training signal than the 68 binary
  breakout labels, so its level and projection weights are far better
  estimated, and its probabilities are conservative in quiet weeks --
  which is what produces the short lists that win 2-breakout weeks.
  The blend gives the regression half the weight in non-viral weeks
  (drift below 0.02) and 0.35 in viral weeks.
* The list length adapts. For each k = 0..10 the expected NDCG-like
  score is computed on the blended probabilities and the best k wins:
  quiet weeks get 1-4 picks, viral weeks get 10.

Standard library only. No network, no randomness, no clock: the same
input always produces the same output bytes. Well under a second on a
340-game snapshot.

Usage: python3 main.py [input ...]
  With no arguments, every *.in file under /input (or $MAKEFUN_INPUT_DIR)
  is answered into /output (or $MAKEFUN_OUTPUT_DIR). Each argument may be
  a path to a *.in file or a case id (read from /input/<id>.in).
"""

import json
import math
import os
import sys
from collections import namedtuple


# --- gates and week-type cutoffs -------------------------------------------
# Hard gates from the practice data: no breakout ever had a fitted level
# below 40, an age above 69 days, or a last-day residual above 0.5.
MIN_LEVEL = 40.0
MAX_AGE = 69
MAX_RESID = 0.5
# Below this platform drift a week looks like a no-breakout week unless
# some candidate is very strong.
EMPTY_DRIFT = -0.017
ESCAPE_PROB = 0.5
# Above this platform drift a week is viral by construction: always 10 picks.
VIRAL_DRIFT = 0.02
# Blend weight for the regression probability. Non-viral weeks get the
# full half; viral weeks get less, because the logistic ranking is
# already strong there and the regression underestimates viral depth.
BLEND_W_NONVIRAL = 0.5
BLEND_W_VIRAL = 0.35


# --- fitted ensemble -------------------------------------------------------
# Two logistic models trained on the kit's 12 practice snapshots (2,325
# eligible games, 68 breakouts). Features are standardised with the mu/sd
# recorded here; w holds the fitted coefficients. A and B differ only in
# the favorites-rate cap used for the fav feature (0.10 vs 0.13) and in
# their regularisation (lam 200 vs 300).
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
    "w": {'log_level': 0.16666834653227908, 'slope_adj': 0.06825406200345042, 's_recent': 0.015072414266081014, 'momd': 0.07847992315411714, 'steady': 0.03790820634680129, 'resid': -0.011732155306338409, 'fav': 0.14468947126095866, 'sess': 0.11150707832147187, 'log_age': -0.10786624804928839, 'spike_ratio': -0.10743869070829797, 'rise_frac': 0.1508148646624819, 'drift': 0.16219963175329455, 'log_visits': 0.039237625521042874, 'log_level_over_need': 0.15843704014173388, 'log_lived': -0.10959375264230366, 'eff_slope': 0.15732800309885628, 'eff_mom': 0.17971071467328403, 'slope_t': 0.09275561121024796, 'log_proj': 0.16521685560005},
}

MODEL_B = {
    "intercept": -3.9368144058737466,
    "mu": {'log_level': 4.719425091881909, 'slope_adj': 0.010930189382356513, 's_recent': 0.009940215634965357, 'momd': 0.04609176755888267, 'steady': 0.2310250906173167, 'resid': 0.004851847794747843, 'fav': 0.052024011440807705, 'sess': 1.3410580645161283, 'log_age': 3.5727746340272803, 'spike_ratio': 0.014350349836923765, 'rise_frac': 0.47885086881449046, 'drift': -0.0011265309782328185, 'log_visits': 8.059431624644303, 'log_level_over_need': -3.3537921750948545, 'log_lived': 2.353294406023037, 'eff_slope': 0.003439376157072844, 'eff_mom': 0.01843366354339994, 'slope_t': 3.2257550189231736, 'log_proj': -3.0832320152523454},
    "sd": {'log_level': 1.5262994796916847, 'slope_adj': 0.046185401760937016, 's_recent': 0.08879463302321103, 'momd': 0.23714105553017745, 'steady': 0.20708863412366682, 'resid': 0.4079211145847054, 'fav': 0.02841237685742049, 'sess': 0.6651694576430897, 'log_age': 1.5817431155028097, 'spike_ratio': 0.2972053051591369, 'rise_frac': 0.08853738025570757, 'drift': 0.018508904923713532, 'log_visits': 1.3163214084674832, 'log_level_over_need': 1.6069453509447515, 'log_lived': 0.6219803434936496, 'eff_slope': 0.02113765229797112, 'eff_mom': 0.09208178099468273, 'slope_t': 3.1842550855646574, 'log_proj': 2.0107770033600367},
    "w": {'log_level': 0.13164462583417322, 'slope_adj': 0.070012915446991, 's_recent': 0.023876255433172795, 'momd': 0.07484303423833903, 'steady': 0.04368300478029361, 'resid': -0.010548712028842869, 'fav': 0.10146157919879596, 'sess': 0.08440758730786593, 'log_age': -0.08341984229579176, 'spike_ratio': -0.08365348933419763, 'rise_frac': 0.12747057915526852, 'drift': 0.1255392061502477, 'log_visits': 0.027814206037987968, 'log_level_over_need': 0.1254489258738028, 'log_lived': -0.07894227701564593, 'eff_slope': 0.13835505488328737, 'eff_mom': 0.1579701178481811, 'slope_t': 0.08266024720700564, 'log_proj': 0.1361224012356897},
}

# Ridge regression on the continuous 30-day outcome, fitted on the 1,354
# gated games (all 12 weeks) that carry a reference outcome. Target is
# log(visits added in 30 days + 1); features are the same 19 FEATURES in
# the same order, with fav = fav_a (cap 0.10) and sess = sess_a
# (25 minutes / 10). Ridge lambda 500, intercept unpenalised, features
# standardised with mu/sd below; sigma is the residual standard
# deviation. w[0] is the intercept, w[1:] the per-feature weights.
MODEL_R = {
    "sigma": 0.7345421102713227,
    "w": [8.924563698010937, 0.27671700454985826, 0.0002645227538155773, -0.006293037313085276, 0.061405759999125384, -0.054057795971051446, 0.14190404358417041, 0.08527203189806334, 0.07949594237370716, -0.02900910119597489, -0.07058062963872569, 0.15619760616248715, 0.10675439661744822, 0.09462462131547908, 0.2683992150938793, -0.06689698438443613, 0.11399592293474255, 0.11229845978912191, 0.012078585590836919, 0.20519733515967375],
    "mu": [5.519716742215522, 0.010310604976219129, 0.005251096008827574, 0.03832345921435541, 0.2871345282308674, -0.03322498838015471, 0.0511426044397133, 1.3386115214180208, 2.5482080929151785, -0.03149094056488571, 0.4942164922607573, -0.0010977838017732346, 7.9962790663301915, -2.5323178810862963, 2.154561571938728, 0.004396823260350779, 0.02304298251354286, 4.131492152952832, -2.2272141174947078],
    "sd": [0.9892316396783476, 0.0504496065984473, 0.07287736146156147, 0.2221453933879724, 0.2254367248572633, 0.23142165929143205, 0.025871775777316086, 0.6594601825683686, 1.0730231714667422, 0.20927441767164542, 0.0954381530030554, 0.018678007956206902, 1.2751743702126588, 1.035634514482711, 0.7493415095315318, 0.025425683918010204, 0.1089757464476175, 3.6209377763120973, 1.4779509483865172],
}

# NDCG-style rank weights 1/log2(i+1) for ranks 1..10.
RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


# A fitted trend: slope and fit quality of the log-linear trend, the
# number of days with history, the fitted level at the snapshot, the
# last-day residual, the despiked last-3-days mean, the momentum between
# the last two 3-day blocks, the raw spike ratio, and the slope's
# t-statistic. Indexable like a tuple (slope is element 0).
Trend = namedtuple("Trend", (
    "slope", "r2", "lived", "level", "resid_last", "last3", "mom",
    "spike_ratio", "slope_t",
))


def _loglin(daily):
    """Log-linear trend of a daily-visits series.

    Leading zeros are skipped (a game only starts counting once it has
    visits). The despiked series caps each day at 2.5x its fitted value
    plus 5 so a spike cannot inflate the level or the momentum, and the
    slope t-statistic is clipped at 10: a steep slope from 4 days of
    history has a wide standard error and a small t.
    """
    start = 0
    while start < len(daily) and daily[start] <= 0:
        start += 1
    seg = daily[start:]
    n = len(seg)
    if n == 0:
        return Trend(0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    if n == 1:
        return Trend(0.0, 0.5, 1, float(seg[0]), 0.0, float(seg[0]),
                     0.0, 1.0, 0.0)
    xs = list(range(n))
    ys = [math.log(v + 1.0) for v in seg]
    xbar = sum(xs) / n
    ybar = sum(ys) / n
    sxx = sum((x - xbar) ** 2 for x in xs)
    slope = 0.0
    if sxx:
        slope = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys)) / sxx
    tot = sum((y - ybar) ** 2 for y in ys)
    res = sum((y - (ybar + slope * (x - xbar))) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - res / tot if tot > 0 else 0.0
    fitted = [ybar + slope * (x - xbar) for x in xs]
    resid_last = ys[-1] - fitted[-1]
    # Clamp the exponent: a fitted log-level above 50 would mean a daily
    # volume no real snapshot holds; the clamp only stops math.exp from
    # overflowing on absurd inputs.
    level = math.exp(min(fitted[-1], 50.0)) - 1.0
    despiked = []
    for i, v in enumerate(seg):
        cap = (math.exp(min(fitted[i], 50.0)) - 1.0) * 2.5 + 5.0
        despiked.append(min(float(v), cap))
    last3 = sum(despiked[-3:]) / 3.0
    if len(despiked) >= 6:
        prev3 = sum(despiked[-6:-3]) / 3.0
    else:
        prev3 = sum(despiked[:3]) / 3.0
    mom = math.log((last3 + 20.0) / (prev3 + 20.0))
    last3raw = sum(daily[-3:]) / 3.0
    spike_ratio = last3raw / max(level, 1.0)
    tstat = 0.0
    if n > 2 and sxx > 0:
        s2 = res / (n - 2)
        if s2 > 0:
            tstat = min(abs(slope) / math.sqrt(s2 / sxx), 10.0)
    return Trend(slope, r2, n, max(level, 0.0), resid_last, last3, mom,
                 spike_ratio, tstat)


def _short_slope(values):
    """Log-linear slope of a short daily-visits window."""
    if len(values) < 2:
        return 0.0
    ys = [math.log(v + 1.0) for v in values]
    xm = (len(values) - 1) / 2.0
    ym = sum(ys) / len(ys)
    den = sum((i - xm) ** 2 for i in range(len(values)))
    if not den:
        return 0.0
    return sum((i - xm) * (y - ym) for i, y in enumerate(ys)) / den


def _reliability(lived):
    """How much a slope from `lived` days of history can be trusted.

    (lived-1)/(lived+2) is ~0.25 at 4 days and ~0.9 at 29 days. The
    slope and steadiness signals use the SQUARE of that reliability: a
    4-day slope is launch noise, not signal, so its weight is 0.25
    (not 0.5) while a 29-day slope keeps 0.81. Leave-one-week-out
    showed the linear shrink let young steep slopes outrank steady
    growers on quiet weeks (p01); the square fixes that week
    (0.296 -> 0.469) and lifts p06 too, with no other week dropping
    below its bar. Returns (rel, rel2).
    """
    rel = min(max((lived - 1) / (lived + 2), 0.0), 1.0)
    return rel, rel * rel


def _projected_need(level, visits, slope, rel):
    """Log of the fraction of the remaining need to 100,000 visits that
    a damped 30-day projection would cover.

    Growth is the reliability-shrunk slope, capped at +0.10/day and
    floored at -0.05/day, so a steep young slope cannot project a
    breakout on its own.
    """
    g = min(max(slope * rel, -0.05), 0.10)
    if g != 0:
        proj_add = level * sum(math.exp(g * d) for d in range(1, 31))
    else:
        proj_add = 30.0 * level
    return math.log(max(proj_add, 1.0) / max(100000 - visits, 1))


def _features(game, drift):
    """Raw (unstandardised) features for one game."""
    daily = game.get("daily_visits") or []
    visits = game.get("visits") or 0
    trend = _loglin(daily)
    # Rise fraction over the nonzero-leading segment.
    start = 0
    while start < len(daily) and daily[start] <= 0:
        start += 1
    seg = daily[start:]
    rises = sum(1 for i in range(1, len(seg)) if seg[i] > seg[i - 1])
    rise_frac = rises / max(len(seg) - 1, 1)
    fav_raw = (game.get("favorites") or 0) / visits if visits else 0.0
    sess_raw = game.get("avg_session_min") or 0.0
    age = max(game.get("days_since_release") or 1, 1)
    mom_c = min(max(trend.mom, -0.2), 0.8)
    # Reliability-weighted trend signals.
    rel, rel2 = _reliability(trend.lived)
    # Multiplicative steadiness: a perfect-looking fit on 4 days of
    # history is not evidence, so a young game's steadiness scales down
    # toward 0 while an old game's keeps its fitted r2.
    steady = trend.r2 * rel2
    slope_adj = (trend.slope - drift) * rel2
    # Recent-7-day slope on nonzero days only: zero-padding was pure
    # artifact on 2-day launches.
    nz = [x for x in daily[-7:] if x > 0]
    s_recent = _short_slope(nz) * rel2
    # Rise fraction shrunk toward the neutral 0.5 by the same reliability.
    rise_adj = 0.5 + (rise_frac - 0.5) * rel2
    log_proj = _projected_need(trend.level, visits, trend.slope, rel)
    return {
        # Trend and level.
        "log_level": math.log(min(trend.level, 1500.0) + 1.0),
        "slope_adj": slope_adj,
        "s_recent": s_recent,
        "momd": mom_c,
        "steady": steady,
        "resid": trend.resid_last,
        "log_age": math.log(age),
        # spike_ratio can be 0 for a game with no visits in the last 3
        # days; floor it so the log never raises.
        "spike_ratio": math.log(max(trend.spike_ratio, 1e-9)),
        "rise_frac": rise_adj,
        "drift": drift,
        "log_visits": math.log(max(visits, 1)),
        "log_level_over_need": math.log(
            30.0 * max(trend.level, 1.0) / max(100000 - visits, 1)),
        "log_lived": math.log(max(trend.lived, 1)),
        "eff_slope": slope_adj * steady,
        "eff_mom": mom_c * steady,
        "slope_t": trend.slope_t,
        "log_proj": log_proj,
        # Model-specific caps (favorites rate saturates; session length
        # saturates at 25 minutes in BOTH members).
        "fav_a": min(fav_raw, 0.10),
        "fav_b": min(fav_raw, 0.13),
        "sess_a": min(sess_raw, 25.0) / 10.0,
        "sess_b": min(sess_raw, 25.0) / 10.0,
        # Gate values, for the eligibility check in rank_snapshot.
        "level": trend.level,
        "age": age,
    }


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def _norm_cdf(z):
    """Standard normal CDF via math.erf (pure stdlib)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _prob(model, feats, fav_key, sess_key):
    """Breakout probability from one logistic ensemble member."""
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
    return _sigmoid(z)


def _prob_reg(feats, visits):
    """Breakout probability from the ridge regression (MODEL_R).

    Predicts log(visits added in 30 days + 1), then converts to
    P(30-day total >= 100,000) under the residual spread: the added
    visits must cover `need`, so the z-score is
    (pred - log(need)) / sigma. Features use the same 19 FEATURES in
    order, with fav = fav_a and sess = sess_a.
    """
    pred = MODEL_R["w"][0]
    mu, sd, w = MODEL_R["mu"], MODEL_R["sd"], MODEL_R["w"]
    for j, key in enumerate(FEATURES):
        if key == "fav":
            value = feats["fav_a"]
        elif key == "sess":
            value = feats["sess_a"]
        else:
            value = feats[key]
        denom = sd[j] if sd[j] >= 1e-9 else 1.0
        pred += w[j + 1] * (value - mu[j]) / denom
    need = max(100000 - visits, 1)
    sigma = MODEL_R["sigma"] if MODEL_R["sigma"] > 1e-6 else 1e-6
    return _norm_cdf((pred - math.log(need)) / sigma)


def _score_game(feats, visits, drift):
    """Blended breakout probability for one game.

    Average of the two logistic members, blended with the ridge
    probability: half regression in non-viral weeks (drift < 0.02),
    0.35 regression in viral weeks.
    """
    members = (
        (MODEL_A, "fav_a", "sess_a"),
        (MODEL_B, "fav_b", "sess_b"),
    )
    total = 0.0
    for model, fav_key, sess_key in members:
        total += _prob(model, feats, fav_key, sess_key)
    p_logistic = total / len(members)
    w_reg = (BLEND_W_NONVIRAL if drift < VIRAL_DRIFT
             else BLEND_W_VIRAL)
    return (1.0 - w_reg) * p_logistic + w_reg * _prob_reg(feats, visits)


def _expected_score(probs, k, total):
    """Expected NDCG-like score of listing the top k probabilities."""
    if k == 0:
        return 0.0
    gain = sum(probs[i] * RANK_W[i] for i in range(k))
    n = max(k, min(round(total), 10))
    return gain / sum(RANK_W[:n])


def _best_k(probs):
    """List length (0..10) maximising the expected NDCG-like score."""
    total = sum(probs)
    best_k, best_e = 0, -1.0
    for k in range(0, min(10, len(probs)) + 1):
        expected = _expected_score(probs, k, total)
        if expected > best_e:
            best_e, best_k = expected, k
    return best_k


def _platform_drift(games):
    """Median log-slope of the established games (25,000+ visits).

    Falls back to the median over all games when the snapshot has no
    established games at all. A game whose series cannot be fitted is
    skipped rather than voiding the week: one bad record must not cost
    the whole snapshot.
    """
    big, rest = [], []
    for g in games:
        try:
            slope = _loglin(g.get("daily_visits") or [])[0]
            established = (g.get("visits") or 0) >= 25000
        except Exception as exc:
            sys.stderr.write("drift: skipping unreadable game %s (%s)\n"
                             % (g.get("id"), exc))
            continue
        rest.append(slope)
        if established:
            big.append(slope)
    if big:
        return _median(big)
    return _median(rest)


def _passes_gates(feats):
    """Hard eligibility gates for a game that already passed the
    visits cap: fitted level, age, and last-day residual."""
    if feats["level"] < MIN_LEVEL:
        return False
    if feats["age"] > MAX_AGE:
        return False
    if feats["resid"] > MAX_RESID:
        return False
    return True


def rank_snapshot(snapshot):
    """Rank the eligible games of one snapshot; returns the pick list."""
    games = snapshot.get("games") or []
    drift = _platform_drift(games)
    scored = []
    for game in games:
        try:
            visits = game.get("visits") or 0
            if visits >= 25000:
                continue
            feats = _features(game, drift)
            if not _passes_gates(feats):
                continue
            p = _score_game(feats, visits, drift)
            if not math.isfinite(p):
                # Non-finite inputs (NaN/inf in a series) poison the
                # probability and would break k-selection downstream;
                # drop the game, not the snapshot.
                sys.stderr.write("rank: skipping non-finite prob for %s\n"
                                 % game.get("id"))
                continue
        except Exception as exc:
            # One malformed record must not void the whole snapshot:
            # skip it and keep ranking the rest.
            sys.stderr.write("rank: skipping unreadable game %s (%s)\n"
                             % (game.get("id"), exc))
            continue
        scored.append((p, str(game.get("id"))))
    scored.sort(key=lambda item: (-item[0], item[1]))
    probs = [p for p, _ in scored]
    k = _best_k(probs)
    if drift > VIRAL_DRIFT:
        # Viral week: 11-18 breakouts by construction, always 10 picks.
        k = min(10, len(probs))
    if drift < EMPTY_DRIFT and (not probs or probs[0] < ESCAPE_PROB):
        k = 0
    return [gid for _, gid in scored[:k]]


def _resolve_arg(arg, in_dir):
    """Resolve one command-line argument to an (input_path, case_id) pair."""
    if arg.endswith(".in") and os.path.isfile(arg):
        return (arg, os.path.basename(arg)[:-3])
    if os.path.isfile(os.path.join(in_dir, arg + ".in")):
        return (os.path.join(in_dir, arg + ".in"), arg)
    if "/" in arg or "\\" in arg:
        # A case id must be a bare id, never a path: refuse anything
        # that could steer the input or output location.
        sys.stderr.write("bad case id (not a bare id): %s\n" % arg)
        return None
    if os.path.isfile(arg):
        return (arg, os.path.splitext(os.path.basename(arg))[0])
    sys.stderr.write("no such input: %s\n" % arg)
    return None


def _case_files(argv):
    """Resolve (input_path, case_id) pairs to process."""
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    pairs = []
    if argv:
        for arg in argv:
            pair = _resolve_arg(arg, in_dir)
            if pair is not None:
                pairs.append(pair)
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
