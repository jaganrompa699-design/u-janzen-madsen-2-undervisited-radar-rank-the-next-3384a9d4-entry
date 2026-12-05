# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4` ($500).

`main.py` (Python 3.13, standard library only) reads one snapshot of Roblox
games and writes a ranked list of at most 10 eligible game ids (visits <
25,000) most likely to reach 100,000 total visits within the 30 days after
the snapshot. It runs under the grader's program/v1 harness: it reads the
case from `/input/<id>.in` and writes its answer to `/output/<id>.out`
(also accepts `main.py <input> <output>` or a snapshot on stdin for local
runs). Deterministic, ~50 ms on a 340-game snapshot.

## Strategy

The hidden snapshots are simulated, so the forecaster is a small regression
model fitted (ordinary least squares on log future 30-day visits) to the 12
public practice snapshots shipped with the kit, whose outcomes are known.

- **Two models by history length.** Games with ≥ 7 non-zero daily counts use
  the "established" model; games with fewer use the "new launch" model, which
  leans on the last day's level plus quality signals (favorites share,
  session length).
- **From predicted visits to probability.** Each model predicts
  log(future 30-day visits); with the fit's residual sigma, the breakout
  chance is P = Φ((μ − log(100000 − visits)) / σ). Games are ranked by P.
- **Features.** Log level of the last 3 / 7 days, log-linear growth slope of
  daily visits, recent momentum, favorites share, average session length, log
  age, log spike (max daily / median daily — a one-day spike that fades is a
  strong negative), growth consistency (R² of the log-linear fit), surge of
  recent daily visits over the game's lifetime average, share of all visits
  that came in the last 14 days, and daily variability.
- **Only list likely picks.** Games with P < 0.12 are never listed, and the
  list is capped by the week kind: 10 picks in a viral week, 6 in a normal
  week, 3 in a quiet week. Extra weak picks only grow the score's
  denominator.
- **Week-kind gate.** The platform drift (median log ratio of second-half to
  first-half daily visits across the established games, visits ≥ 25,000)
  separates the week kinds in the practice data: viral weeks drift up
  (+0.19…+0.22), normal weeks are flat, quiet weeks drift down (−0.03…−0.09)
  and no-breakout weeks drift down hardest (−0.15…−0.18). Below a drift of
  −0.115 the answer is the empty list — the only answer that scores on a
  no-breakout week.

## Verification

- **Public examples (house checker):** 11/13 pass — ex1 scores 1.000; the
  practice snapshots score 0.47 / 0.00 / 0.77 / 0.55 / 0.43 / 0.14 / 0.53 /
  0.68 / 0.59 / 1.00 / 1.00 / 1.00 (bar 0.4). Dev points: 84/100.
  Leave-one-case-out on the practice set (refitting per fold): mean score
  0.61, 9/12 pass.
- **Simulated snapshots:** a generator written to follow the rules'
  description of the simulation (week kinds with their drift ranges,
  flat / steady-grower / spiker / fading / new-launch / late-riser
  archetypes, quality signals in favorites share and session length,
  rejection sampling to each kind's breakout range) — 200 snapshots, 50 per
  kind: mean score 0.68 overall (quiet 0.39, normal 0.52, viral 0.85,
  no-breakout 0.98; 49/50 no-breakout weeks answered with the empty list).
- **Determinism:** two runs from different working directories produce
  byte-identical outputs on all 13 public examples.
- **Known limits.** Some breakouts are unpredictable by design: games flat
  at the snapshot that only start rising inside the 30 days, and a share of
  brand-new launches whose first days say little about whether they sustain.
  The forecaster accepts missing those rather than diluting the list.
