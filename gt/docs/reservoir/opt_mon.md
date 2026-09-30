# Reservoir optimisation, Mon 2026-09-28 (local only; 0 simulator steps; submission/ untouched)

Peak = v13b, public **0.8088**: v1.1 hybrid (HGB "fouling efficiency" on control history + mass balance) for
level/inflow/outflow, GRU5 for quality, all outputs clipped to the training range (level >= 185.8).

## What the data say (structural residuals of the mass balance)
1. **The outlet capacity depends on the water level, not on control history.** Whenever the request
   (release + irrigation) exceeds it, outflow = c0 + c1*sqrt(level) (fit 4.6 + 0.39*sqrt(L), rmse 0.08 over 569
   restricted steps in 3 runs). Runs 001/002/003 give the same outflow at the same level (L=579-590 -> 13.85-13.99).
   The v1.1 hybrid learned this as "fouling" (efficiency falling with time since the pulse began), so under long
   pulses it drains the level to 0 (the peak's clip holds it at 186). The truth settles at an equilibrium
   (~260-320 in run 003 under an 18/tick request). No fouling was left to find: a fouling state added to the model fits
   to "aeration has no effect".
2. **Spill level is 941**, not the 947-956 the fits choose. The observed level while spilling averages 940.4-941.3
   in all 4 runs (noise sd ~5.5). The level sits there during every long recovery (~60% of eval-like steps).
3. **Inflow = seasonal sinusoid anchored at reset (P = 67.70) - 0.054 x (level - 600)/100** in every run. When the
   level is above 850, the residual is -0.145 in all 4 runs; run 003 at level < 450 gives +0.2.
4. There is a **slow extra inflow driver.** After the level term, the residual is -0.15 in the low-release,
   shallow segments (run 004, run 003 t<70) and +0.15 after long deep/high-release pulses (run 003 t=157-360). A
   withdrawal-depth EMA (tau 100) and a release EMA (tau 300) fit it equally well. They are collinear in our data,
   so which one drives it is not identified.
5. Losses are about l0 + l1*L (~1.6/tick at the spill level), plus an instant irrigation return g*irr (g ~0.1).

## Variants: leave-one-run-out, per observable, proxy sigma
Quality = live GRU5 in every row (identical to the peak), so the rows differ only in level/inflow/outflow.
| variant | LORO mean4 | folds 001/002/003/004 | level | inflow | outflow | quality |
|---|---|---|---|---|---|---|
| peak-like (v1.1 hybrid, clipped, + GRU5 quality) | 0.8311 | 0.811 / 0.872 / 0.770 / 0.871 | 0.860 | 0.899 | 0.881 | 0.685 |
| hybrid unclipped + GRU5 | 0.8245 | 0.811 / 0.872 / 0.744 / 0.871 | 0.834 | 0.899 | 0.881 | 0.685 |
| GRU5 on all 4 obs (HANDOFF idea: GRU level/outflow splice) | 0.6765 | 0.683 / 0.717 / 0.610 / 0.696 | 0.716 | 0.563 | 0.742 | 0.685 |
| capL: capacity c0+c1*sqrt(L), free spill level | 0.8695 | 0.878 / 0.877 / 0.838 / 0.885 | 0.935 | 0.899 | 0.960 | 0.685 |
| capLi: + inflow level feedback | 0.8749 | 0.883 / 0.887 / 0.845 / 0.884 | 0.937 | 0.920 | 0.959 | 0.685 |
| **capLiC: + spill level fixed at 941** | **0.8767** | 0.884 / 0.891 / 0.846 / 0.885 | 0.954 | 0.920 | 0.949 | 0.685 |
| capLif: + fouling state (fits to no aeration effect) | 0.8767 | 0.883 / 0.891 / 0.849 / 0.884 | 0.949 | 0.920 | 0.954 | 0.685 |
| capLiR: delayed irrigation return | 0.8758 | 0.884 / 0.892 / 0.852 / 0.874 | 0.942 | 0.918 | 0.958 | 0.685 |
| capLiCD: capLiC + depth EMA(100) on inflow | 0.8838 | 0.889 / 0.896 / 0.862 / 0.888 | 0.945 | 0.945 | 0.960 | 0.685 |
| capLiCR300: capLiC + release EMA(300) on inflow | 0.8879 | 0.890 / 0.897 / 0.867 / 0.899 | 0.964 | 0.941 | 0.962 | 0.685 |
| capLiCDR / capLiCDI / capLiCO (outflow EMA) | 0.8851 / 0.8858 / 0.8820 | | | | | |
| fit on the score itself (_m) / startup x0.1 (_w) | 0.8867-0.8871 / 0.8853 | no gain over the plain soft_l1 fits | | | | |
| **physRD = mean(capLiCR300, capLiCD)** | **0.8879** | 0.889 / 0.897 / 0.870 / 0.895 | 0.959 | 0.946 | 0.961 | 0.685 |
Every physics variant beats the peak-like model in every fold (+0.04..+0.10 per fold). On eval-like steps
(folds 001/002 are 100% eval-like) the gains are the same size: 0.811 -> 0.889 and 0.872 -> 0.897.

Quality (per-observable LORO). Local quality judges do not reproduce the public line search (all-steps LORO
prefers the tree, but public preferred GRU 1.0 > 0.5 > 0). The only local measure that agrees is eval-like t>=300.
| quality model | all steps | eval-like t>=300 |
|---|---|---|
| tree (v1.1) | 0.699 | 0.726 |
| GRU5 seeds 0-4 (live) | 0.677 | **0.737** |
| GRU5 seeds 5-9 / GRU10 | 0.680 / 0.681 | 0.709 / 0.731 |
| GRU5 + physics covariates (simulated level/outflow/inflow as inputs) | 0.656 | 0.631 |
| GRU5 with quality-only loss | 0.697 | 0.687 |
k-seed curve (quality, all steps): k=1 .655, 2 .668, 3 .675, 5 .680, 10 .681, so it saturates at 5. No quality
change has a clean held-out gain, so quality stays the exact live GRU5. That makes every candidate below an
exact per-observable test: any public change comes only from level/inflow/outflow.

## Long-horizon / eval-like checks (16 synthetic 4,000-step eval-like schedules, all 4 kinds)
- All finite. Level stays in 199-941 (peak: 186-947, clipped). About 60% of steps sit at the spill level. Under a
  held full pulse the level settles at 281-293 (run 003 data: 256-320), with no drift. Outflow 2.0-16.4.
- Edge tests (all-min / all-max / mid / toggling every step / 1- and 10-step / int inputs / initial level 0 or 2000,
  numpy warnings raised as errors): no failures. tools/validate.py: OK, 11 s for 40 x 4,000 steps.
- Agreement with the peak (tools/compare_subs.py): physRD 0.939 (t<800) / 0.934 (t>=800); capLiC 0.937 / 0.929.
  Per observable vs the peak: level 0.90, inflow 0.90, outflow 0.91, quality 1.000. The peak's sinusoid has
  P = 67.72 and no level feedback, so its inflow phase drifts by 0.11 rad by t = 4,000.
- physRD vs capLiC agreement: level 0.99, inflow 0.95-0.96, outflow 0.97.

## Packaged candidates (validated; zips contain only reservoir/; quality file gru.joblib byte-identical to the peak's)
Predictions recorded BEFORE any public score. The LORO judge is calibrated on public results: beta 0.93 (Sat,
n=23, corr 0.84); today tools/predict_public.py gives beta 1.17 (n=9, corr 0.82).
| zip | candidate | LORO mean4 vs peak-like | per-obs LORO delta (L / I / O / Q) | predicted public | agreement w/ peak |
|---|---|---|---|---|---|
| uploads/v23r_res-physRD.zip | candidates/v23r_res_physRD | 0.8879 vs 0.8311 (+0.057) | +0.099 / +0.047 / +0.080 / 0 | 0.862-0.875 by the judge; my central estimate 0.85 (range 0.83-0.87) | 0.934 |
| uploads/v23r_res-capLiC.zip | candidates/v23r_res_capLiC | 0.8767 (+0.046) | +0.094 / +0.021 / +0.068 / 0 | 0.851-0.862 by the judge; central 0.845 | 0.929 |
I discount the central estimates because physics-model predictions overshot publicly for social and market
(by 0.06-0.08). Here the discount should be smaller: the mechanisms (level-dependent capacity, spill level,
equilibrium level) are observed directly in the data, not extrapolated.
The main public risks: (a) the slow inflow driver attributed to the wrong control (physRD averages the depth
and release versions as a hedge); (b) behaviour below level ~250, which the models reach only briefly.

## Recommended upload order
1. **Today: uploads/v23r_res-physRD.zip.** Expected > 0.8088 by a wide margin.
2. If it wins, use the next slot (today or Tue) for **uploads/v23r_res-capLiC.zip**. It is the same core without the
   slow inflow term, so the difference measures whether that term transfers. Keep the better of the two for the
   Final.
   If physRD scores below 0.8088, don't try capLiC. The core is shared, so it would most likely lose too.
   Restore the peak (submission/reservoir) instead.
3. **Final tab:** submission/reservoir is NOT updated. If a v23r candidate wins, copy
   candidates/v23r_res_<tag>/reservoir into the final package (it replaces all 7 peak files with 4:
   predict.py, grucore.py, gru.joblib, phys.json).

## Simulator run: optional, not needed for the uploads above
The only unresolved question local data can't answer: does the slow inflow term follow withdrawal depth or
release? Design (experiments/designs/reservoir.json): 150 steps from reset, recovery action with
withdrawal_depth = 1.0 held throughout. The depth model predicts +0.2 inflow over the last 50 steps; the release
model predicts none. Their agreement over the whole run is 0.968; tools/design_search.py's best random design
reached 0.979.
Command (after `export GROUNDTRUTH_GATEWAY_URL=... GROUNDTRUTH_KEY=...`): `python research/run_designs.py reservoir`
(150 steps; reservoir 300 -> 150). Use it as training data: refit capLiCD and capLiCR300 on 5 runs, keep the
term that survives, and check that runs 001-004 LORO doesn't drop. Worth about +0.003-0.005 at most. Skip it if
slots or time are short.

## Files
experiments/res_phys.py (physics variants + LORO + all-run fits; params in experiments/preds/res/phys/*.json),
res_gru_loro.py / res_gruq.py (GRU LORO seeds, quality variants; experiments/preds/res/{loro,q_phys,q_only}),
res_score.py (per-observable tables), res_long.py (4,000-step checks), res_edge.py (edge tests),
res_build.py + res_templates/predict_phys.py (candidate builder), res_jobs*.txt (job lists).
Candidate folders: candidates/v23r_res_{physRD,capLiC,capLiCR300,capLiCD,capLiCDR,capLiCO,capLi}.
