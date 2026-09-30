# ad_auction optimisation, Mon Sep 28 (local only, 0 simulator steps)

Peak = **0.8681 public** (v12: `ad_auction_core` grey-box, late100 fit, `submission/ad_auction`).
Judges: LORO = leave-one-run-out on runs 001-004. h200 = fit on each run's first 200 steps, score t >= 200.
"eval" = eval-like steps only (every control at recovery or 65-105% of the pulse). All scores use calibrated sigma (proxy x 0.62).
Scripts: `experiments/ad_lab.py` (weighted fits, LORO/h200, `show`), `ad_core_seg*.py` (new cores), `ad_blend.py`,
`ad_long.py` (4,000-step checks), `ad_edge.py` (edge tests), `ad_insample.py`, `ad_plot.py`, `ad_build.py`, `ad_sweep.sh`.
Fits and predictions are in `experiments/preds/ad_lab/<tag>/` (params_full / params_fold<i> / params_h200 / loro__*.npy / h200__*.npy).

## TL;DR
- **New core `ad_core_seg3`** (nested audience segments + fatigue/commitment pools + **priming**) is a clean held-out gain on every judge.
  LORO 0.832 -> 0.867-0.870, better on 4/4 folds. h200 0.861 -> 0.876-0.885. Eval-like steps +0.05 (LORO) and +0.02 to +0.03 (h200).
  Averaging two fits (two basins) and 0.25 of the peak gives the best h200.
- Recommended: **slot 1 today = `uploads/v23a_ad-seg3ens-b75.zip`**. Slot 2 depends on its score (see Upload order).
- **NaN guard:** `submission/ad_auction` (and the Final zips `v20_FINAL_all10_peak_set.zip` / `v20b_FINAL_9sys_no-market.zip`)
  do **NOT** have the guard. The core still has `spend = xp.smin(desired, budget, 1.0)`, so with bid == 0 and budget < ~10
  it predicts the constant centre (0.32 / 20.2 / 3.14) for the rest of the episode. Verified today: bid 0 + budget 0 gives
  0.32 / 20.2 / 3.14 at t = 60 and 99 (truth: 0 / 0 / ~0).
  `uploads/v16_ad-bid0-nan-guard.zip` has the fix, but **it was never uploaded or scored** (there is no ad v16 result in LOG.md).
  Every v23a candidate includes the guard. `uploads/v23a_ad-guard.zip` is file-for-file identical to v16.

## What the data say (plots of held-out forecasts vs truth)
1. **Startup = recovery after a long rest.** At reset, and again after 200 steps of bid ~0 (run 004 t=200), spend is pinned at the
   budget (20) for ~28 steps while win_rate climbs 0.14 -> 0.25. Then spend falls 20 -> 13.4.
   So budget pacing binds while the audience is fresh. The peak model misses this (it has one shared audience).
2. **Pulse onset spike.** Spend is 74 (001) or 85 (002) at the start of a pulse after recovery, then decays to 33 in ~25 steps.
   The peak predicts ~51. In 003 (breadth 0.1 -> 0.65) spend is 92 (budget-capped), and win_rate dips 0.575 -> 0.415, then recovers in ~20 steps.
   A freshly reached outer audience is big and harder to win.
3. **Slow conversions from fresh audiences (priming).** In 003 at t=305, breadth 0.65 -> 0.75 at high bid. Spend jumps immediately,
   but conversions rise only slowly (3.8 -> 5.0 over ~80 steps). A bid pulse from recovery (001/002), whose audience is already reached,
   raises conversions within ~20 steps. This matches the brief: "people are available and unprepared",
   "broad introduction may change the effect of later follow-up".

## Variants (LORO all: overall and per fold; per-observable win/spend/conv; h200; eval-like; agreement with the peak on 8 eval-like 4,000-step schedules)
| variant | LORO all | LORO folds 001/002/003/004 | LORO per-obs | LORO eval | h200 all | h200 folds | h200 eval | agreement |
|---|---|---|---|---|---|---|---|---|
| **peak recipe** (base core, late100; reproduces 0.832/0.861) | 0.8323 | .850 .849 .784 .927 | .886 .809 .803 | .839 | 0.8610 | .972 .934 .841 .823 | .877 | 1.000 |
| base, ramp100 / ramp200 (0.1 -> 1 linear) | .823 / .821 | | | .835 / .835 | .850 / .852 | | .863 / .866 | |
| base, exp50 / exp100 | .822 / .821 | | | .834 / .835 | .842 / .845 | | .853 / .857 | |
| base, late75 / late150 | .831 / .814 | | | .838 / .834 | .858 / .854 | | .873 / .861 | |
| base, first 100 x0.3 / x0.03 | .825 / .835 | | | .838 / .841 | .851 / .850 | | .862 / .862 | |
| base, late100 + calibrated sigma in the loss | .8331 | .849 .850 .785 .928 | .886 .809 .804 | .841 | .8624 | | .881 | ~1 |
| seg (segments only), late100 / eq | .829 / .826 | .855 .847 .777 .926 | .890 .805 .793 | .831 | .837 / .832 | | .836 | .952 |
| seg2 (+ fatigue/commit pools), late100 | .8337 | .870 .861 .773 .933 | .890 .807 .803 | .841 | .8485 | .951 .937 .817 .852 | .858 | .945 |
| seg2, eq | .821 | .862 .846 .749 .950 | | .827 | .831 | | .829 | |
| 0.5 peak + 0.5 seg2 | .8433 | .862 .856 .799 .931 | .890 .810 .830 | .841 | .8651 | | **.869 (-0.008)** | |
| **seg3** (+ priming), late100, warm start | .8671 | .893 .898 .810 .962 | .896 .878 .827 | .890 | .8761 | .925 .910 .859 .902 | .897 | .896 |
| seg3, cold start (seed 5) | .8701 | .903 .899 .813 .962 | .905 .874 .831 | .892 | .8699 | .911 .917 .846 .920 | .906 | .891 |
| 0.75 seg3 + 0.25 peak | .8675 | .894 .902 .811 .955 | .894 .863 .845 | .888 | .8779 | .940 .918 .858 .908 | .901 | .917 |
| **seg3 ens2** (warm + cold)/2 = `v23a_ad_seg3ens` | **.8694** | .900 .900 .811 .962 | .901 .877 .830 | .893 | **.8845** | .918 .916 .869 .912 | .904 | .894 |
| **0.75 ens2 + 0.25 peak** = `v23a_ad_seg3ens_b75` | **.8695** | .900 .903 .812 .958 | .898 .861 .849 | .890 | **.8885** | .934 .923 .871 .923 | .906 | .915 |

Other checks:
- GRU/M1 per-observable splices were not built. On every judge the GRU and trees are far below the grey-box on all three
  observables (oof all-steps: GRU .727/.657/.644 vs gb .862/.790/.813; h200: .778/.770/.757 vs .919/.869/.795). M1+GRU
  also scored 0.6585 publicly vs 0.847 for the grey-box.
- A residual GRU was not tried. The structural fix removed most of the systematic residuals.

## What worked / what didn't
- **Worked: mechanism fixes, not re-weighting.** Nested audience segments alone (seg) or plus removal pools (seg2) were ~neutral.
  The gain came from **preparation state Q_i**: people start unprepared (q0 ~0.03: unprepared people barely convert), and won
  exposure prepares them (prep ~0.013/step, fades with qdec ~0.03, i.e. ~35 steps).
  The fits also switch on the rival EMA (rival 0.4-0.9, tau ~28), which the old core always fitted to 0.
  Fold fits agree on the mechanism parameters: opp_pow 0.94-1.01, w_seg -6.5..-7.1, price_pow 0.26-0.36, prep 0.008-0.02,
  qdec 0.024-0.04, q0 0.02-0.044.
- **Fit stability:** 3 jittered refits of the full fit converge to the same basin (in-sample 0.8945 each; 0.996 agreement on
  4,000-step schedules). A cold-start fit finds a second basin (slow commitment return crec 0.017 vs 0.45; in-sample 0.8985).
  Its agreement with the first is 0.977, and it is as good held-out. Averaging the two (idea 4: every member is good) adds +0.008 on h200.
- **Didn't work:** any late-weight shape other than the hard 100-step cut (ramps, exp, 75, 150 are all worse). late100 is a local optimum.
  Calibrated sigma in the loss is a tie. seg/seg2 alone are neutral. peak + seg2 blends gain on LORO all-steps (+0.011) but lose
  on h200 eval-like (-0.008), so they were not packaged.
- **Long-run / edge:** all candidates are finite. There is no drift: the same 1,000-step block repeated 4x gives identical
  blocks 2 and 4. Late eval-like levels are close to the peak (win/spend/conv 0.335/19.4/3.42 vs 0.347/19.6/3.48).
  Edge tests are clean: all-min, all-max, mid, per-step toggling, int-typed inputs, bid 0 + budget 5, 1- and 10-step episodes,
  with numeric warnings raised as errors. `tools/validate.py` 40 x 4,000 steps: 14-16 s (the peak takes 2 s).
  Candidate predict.py reproduces the lab forecasts exactly (max diff 0.0 on all 4 runs).
- **Where the new model and the peak disagree (risk):** the steady state of a **bid-alone pulse** (bid 4.5, budget 20,
  breadth 0.55, budget-bound). seg3 predicts win 0.34 / conv 3.34; the peak predicts 0.45 / 3.74. No run covers this regime.
  Also sustained holds (kind 0, win agreement 0.84), and fresh breadth near 1.0: in held-out 003 at t=528-578, seg3 keeps spend
  at the cap too long. Eval-like pulses stay at breadth <= 0.775.

## Predictions (recorded BEFORE any public score)
Calibration: LORO-all beta 0.93 (LOG, n=23). Current `tools/predict_public.py` betas: h200 all 0.71, h200 eval 0.66
(LORO eval has negative correlation, so it is ignored).
| zip | LORO all (delta) | h200 all / eval (delta) | pred LORO | pred h200 all / eval | mean pred | agreement with peak |
|---|---|---|---|---|---|---|
| `uploads/v23a_ad-seg3ens-b75.zip` | 0.8695 (+0.037) | 0.8885 / 0.9064 (+0.028 / +0.029) | 0.903 | 0.888 / 0.887 | **0.892** | 0.915 |
| `uploads/v23a_ad-seg3ens.zip` | 0.8694 (+0.037) | 0.8845 / 0.9035 (+0.024 / +0.026) | 0.903 | 0.885 / 0.885 | **0.891** | 0.894 |
| `uploads/v23a_ad-guard.zip` (= v16) | = peak | = peak | 0.8681 exact (higher only if public episodes contain bid == 0 with budget < 10) | | 0.8681 | 1.000 |
Caveat: these deltas are far outside the calibration range. Physics-model deltas for social and market were mispredicted by
0.06-0.08 in the past, so treat this as ~0.88 +- 0.03, with a real chance of a loss if the budget-bound bid-alone regime is wrong.
For ad specifically, h200 tracked both earlier public moves (v6 +0.023 -> +0.016; v12 +0.010 -> +0.005), and h200 is positive
here on all and eval-like steps.

## Recommended upload order
1. **Today slot A: `uploads/v23a_ad-seg3ens-b75.zip`** (the hedge: 75% new structure, 25% the validated peak).
2. **Today slot B:**
   - if A >= 0.871: `uploads/v23a_ad-seg3ens.zip` (pure new structure; tests w = 1.0 like the reservoir quality line search).
   - if A < 0.868: `uploads/v23a_ad-guard.zip` (restore; exact 0.8681).
   - if A is between the two: keep A and use the slot elsewhere.
3. **Tue:** keep the best scored version. **The Final tab must get an ad version with the guard.** Either the best v23a zip, or
   v23a_ad-guard if nothing wins. The current Final zips (v20 / v20b) carry the unguarded peak, so rebuild the Final package
   with the chosen `candidates/v23a_ad_*/ad_auction` folder.

## Proposed simulator run (optional, 150 of the 300 remaining steps; the user runs it)
Design: `experiments/designs/ad_auction.json`, a max-disagreement search (`tools/design_search.py`, 200 random eval-like designs)
of the peak vs seg3. Agreement 0.738 (win 0.69, spend 0.88, conv 0.64).
Segments from reset: recovery 8, **bid alone 4.32 (budget 20 -> budget-bound)** 60, recovery 18,
full pulse (4.35 / 76.9 / 0.722) 23, recovery 34, bid alone 4.01 7 = 150 steps.
It covers the one common scored regime no run has seen (single-control bid pulse with the budget binding), where the two
models disagree most.
```
cd "/Users/vihaank/Desktop/deepmind hackathon/gt"
export GROUNDTRUTH_GATEWAY_URL=...   GROUNDTRUTH_KEY=...
.venv/bin/python research/run_designs.py ad_auction        # -> data/ad_auction/runs/005_maxdis150.json
```
Use it as TRAINING data inside seg3 plus a holdout check, never to switch families. First score the packaged candidates on it
unseen (`experiments/ad_edge.py`-style or `tools/eval_sub.py`). Then refit with
`experiments/ad_lab.py fit --tag seg3_r5 --core ad_core_seg3 --weighting late100 --starts 8 --init experiments/preds/ad_lab/seg3_late100/params_full.json`
(LORO now runs 5 folds automatically) and accept the refit only if the 4 old folds do not get worse.
Remember that designed runs from reset over-reward physics models, so do not use it to choose between the peak and seg3.
