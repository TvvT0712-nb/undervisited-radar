# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/TvvT0712-nb/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/TvvT0712-nb/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout": an offline program that reads one snapshot of Roblox game records
and ranks the games under 25,000 total visits most likely to pass 100,000
visits within 30 days.

## Run it

```sh
python3 main.py /input/p07.in   # writes /output/p07.out
```

With no arguments it answers every `*.in` file under `/input` (or
`$MAKEFUN_INPUT_DIR`) into `/output` (or `$MAKEFUN_OUTPUT_DIR`). `main.py`
(Python 3.13, standard library only) reads `/input/<id>.in` and writes
`/output/<id>.out` as `{"ranked": ["g123", ...]}` — at most 10 ids, each an
eligible game in the snapshot. No network, no randomness, no clock: the same
input always produces the same output bytes. About 70 ms per snapshot.

## Method

Built from the kit's 12 practice snapshots (2,325 eligible games, 68
breakouts), validated leave-one-week-out:

- **Despiked level, not raw recent visits.** Each game's daily series is
  summarised by a log-linear fit over the days since release. The fitted
  level at the snapshot is the signal; the raw last-3-days mean is not,
  because a one-day spike inflates it. True breakouts never have a
  last-day residual above 0.5 log units against the trend, so spike games
  are gated out. Raw growth ratios are useless (they explode for breakouts
  and non-breakouts alike).
- **Steady growth beats a spike.** The strongest predictors are the
  growth slope multiplied by the fit quality (a steep slope with a bad fit
  is a spike), recent momentum capped at a sweet spot (0.2–0.8 log units;
  above 1.2 no breakout ever occurred), the fitted level, the level
  relative to the daily rate still needed to reach 100,000, and the
  favorites rate / session length (both saturate).
- **The week type is read from the snapshot.** The median log-slope of the
  established games (25,000+ visits) is about +0.026 in viral weeks, about
  −0.010 in quiet weeks and about −0.023 in no-breakout weeks. Below −0.017
  drift with no strong candidate, the answer is the empty list — on a
  no-breakout week any pick scores 0.
- **Adaptive list length.** Two logistic models (an averaged ensemble)
  give a breakout probability per game; the list length 0–10 is chosen by
  maximising the expected NDCG-like score, so quiet weeks get 2–4 picks
  and viral weeks get 10.

## Verification (local, kit's public examples)

| case | score | bar | result |
| ---- | ----: | --: | ------ |
| ex1 | 1.000 | 1.0 | pass (names g114 alone) |
| p01–p03 (quiet) | 0.000 / 0.469 / 0.765 | 0.4 | 2 of 3 |
| p04–p06 (normal) | 0.384 / 0.637 / 0.479 | 0.4 | 2 of 3 |
| p07–p09 (viral) | 0.712 / 0.934 / 0.691 | 0.4 | 3 of 3 |
| p10–p12 (no breakout) | 1.000 / 1.000 / 1.000 | 0.4 | 3 of 3 (empty) |

11 of 13 pass; leave-one-week-out (train on 11 weeks, test the 12th)
passes 10 of 12 practice weeks at mean score 0.66. Naive baselines
(rank by recent growth ratio alone, or by last-day visits alone) pass
0 of 12 practice weeks at mean score ~0.14.

<sub>Entered on [make.fun](https://make.fun/?ref=kwj3kjn3&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
