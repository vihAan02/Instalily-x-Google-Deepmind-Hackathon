# hospital_queue optimisation, Tue Sep 29 (local only, 0 simulator steps — hospital's step budget is 0)

Peak = **0.7486 public** (v15: 0.75 x grey-box `hospital_queue_core_v2h_h` 5-run fit + 0.25 x live v3 mix
[0.25 ExtraTrees + 0.75 GRU5]; `submission/hospital_queue`). Sun's 6-run refit scored 0.7400 (worse), Mon's
slot-1 restore put the peak back.

Judges (`experiments/hq_gb_eval.py`): LORO = leave-one-run-out over runs 001-005 (006 has no saved OOF for the
trees/GRU), h200 = fit on the first 200 steps of every run and score t >= 200. Calibrated sigma
[wait 19.26, queue 38.38, discharges 1.70]. Diagnostics: `experiments/hq_resid.py {base,drivers}`.

## Where the peak model actually loses (held-out)
| run | gb v2h_h | gru | et | live mix | 0.75 gb + 0.25 live |
|---|---|---|---|---|---|
| 001_probe | 0.756 | 0.814 | 0.774 | 0.815 | 0.773 |
| 002_recovery_spacing | 0.657 | 0.750 | 0.701 | 0.749 | 0.694 |
| 003_random800 | 0.723 | 0.598 | 0.537 | 0.595 | 0.704 |
| 004_sustain300 | **0.586** | 0.523 | 0.373 | 0.567 | 0.573 |
| 005_valid150 | 0.725 | 0.662 | 0.695 | 0.694 | 0.730 |

Per observable the grey-box is wait 0.700 / queue 0.742 / discharges 0.636. **Every v2 mechanism variant ties**
(LORO 0.6925-0.6928 for _h, _hr, _fr; _fh 0.685, _gh 0.676) — the mechanism question is not identified, because
the wait estimate absorbs the error. Worst segments (held-out, |err|/sigma): run 003 t 692-735 at staffing 1.0
(**wait off by 7 sigma**), run 004's whole 200-step sustain (wait +28 = 1.5 sigma, queue +50 = 1.3 sigma), run
002's long recovery tail (queue -80 = 2.1 sigma at t 340-360).

## What the data say
1. **The reported wait is Little's law, not a power law of the count.** Over the 10 long constant segments of
   runs 001-006, `wait ~ queue / gross_discharges`: ratio 0.81-1.06 in loaded segments (001 60-140: 325/3.31 vs
   79.6; 003 568-674: 326/3.07 vs 93.8; 004 0-200: 271.6/3.24 vs 89.0; 005 90-150: 321.7/5.04 vs 67.1) and
   1.3-1.9 while draining (001 140-240, 002 115-175, 004 200-300 — high staffing, population mostly in beds).
   Decisive case: at the **same** queue (~326) the wait is 93.8 at staffing 5.8 / dg 0.59 but **121.1 at staffing
   10.7 / dg 0.80** — more staff, longer wait, because the diagnostic split cuts treatment capacity
   (D 3.07 -> 2.53). No `f(Q)/S^beta` form can do that; `Q/D` does it exactly.
   At staffing 1.0 (003 t 692-735) the truth reaches 346 = 322 / (0.5 + 0.43): the ratio needs a small floor.
2. **Handover is real and directly visible.** After staffing is restored to 20 the throughput ramps: run 001
   t 140+ D(roll20) 7.0 -> 10.6 -> 11.8 over ~50 steps; run 002 t 210+ 7.3 -> 9.3 -> 10.7 -> 11.5. Constant
   action, rising capacity = orientation of new staff (v2h's `o_eff`/`tau_o`, fitted 0.83 / 14.5 steps).
3. **The population plateau is set by diagnostic_allocation, and 4 of 6 runs sit at the overflow cap.** Sorting
   all 26 constant segments >= 28 steps by dg: every segment with dg >= 0.58 plateaus at **320-331** (the cap;
   observed max 334.6), and the only loaded plateaus below it are dg 0.35 -> 271.6 (run 004) and dg 0.10 -> 249.0
   (run 003 t 482-520). Run 006 does the brief's own controlled experiment ("change diagnostic allocation at
   fixed staffing"): at staffing 20 / elective 0 / fu 1.0, dg 0.40 drains the queue at -2.33/step (D 11.4),
   dg 0.69 *fills* it at +1.00/step (D 8.5), dg 0.40 drains again at -3.13/step (D 12.4). High dg starves
   treatment, patients enter the system and stay; low dg starves assessment, so they wait in the room and leave.
   **This kills the followup hypothesis** an earlier pass of this doc recorded: the two sub-cap plateaus have
   fu 0.95 *and* fu 0.23, so there is no fu pattern, and at run 004's throughput (D 3.24) a returns flow of
   r_frac*D could not hold the ~50-patient gap anyway. The fu correlation in (5) is a by-product of dg.
   Consequence: **1400 of 1850 steps are at the cap**, where the truth is pinned whatever the parameters do, so
   the population dynamics are constrained by ~450 steps only - and those steps are concentrated in the two folds
   that fail (004, 006). This is an identifiability problem, not a missing mechanism.
4. **Discharge capacity tracks the treatment share, not staffing.** D(roll20) pooled: 0.47 at staffing 1-3,
   3.2 at 3-6, 3.4 at 6-9, 4.5 at 9-13, 6.6 at 13-18, 10.7 at 18-21; within run 006 (staffing 20 throughout)
   D falls 11.3 -> 8.1 exactly while dg = 0.69 (t 66-94) and returns to 13.6 when dg goes back to 0.4.
5. Residual-vs-driver correlations (held-out gb residual in sigma): wait_time residual vs cumulative overtime
   -0.64 and vs ot_ema300 -0.51, but this is confounded with run position (it is driven by run 003's late
   low-staffing blowup, which (1) explains); vs followup_capacity +0.23 (wait) / +0.18 (queue) — the model is
   too high when follow-up is on, the sign (3) predicts. No signal on staffing-change magnitude (+0.01 to +0.04)
   because handover is already in the model.

## The local judge's noise floor (matters for where the headroom is)
Observation noise from second differences at constant action (var(y_t - 2y_{t+1} + y_{t+2}) = 6 sigma^2, n=1918):
wait_time ~0.1-0.5, queue ~1.2-2.3, **discharges ~0.9-2.9** against a calibrated sigma of only 1.70. So a
*perfect* model scored against our noisy observations tops out at ~0.99 (wait), ~0.98 (queue) and **0.55-0.74
(discharges)**. The grey-box is already at 0.636 on discharges = at or near that floor, while wait_time 0.700 has
~0.3 of headroom and queue 0.742 has ~0.24. Two consequences: (a) all the available local gain is in wait_time
and queue, and chasing discharges is chasing noise; (b) the local LORO (~0.695) understates the public score
(0.7486) mostly through the discharge term, which the public judge scores against the noiseless observable.

## v3 core
`modeling/greybox/hospital_queue_core_v3.py` = v2h queueing structure (stages, finite chairs/beds, blocked
chairs, FIFO patience bins, deterioration, overflow cap, all three memory mechanisms) with **one change**: the
wait estimate becomes Little's law on the model's own pools and its own throughput,

    Ds = EMA_{1/tau_d}(D);  ahead = R + wu*U + wa*A + wbk*Bk + wtq*Tq + wbd*B
    X  = kw * ahead / (Ds + q0);  W += aw * (X - W)

replacing `kw * EMA_wq_a((relu(Q - 2 LAM)/100)^wp) / (S/10)^beta`. The draining-composition offset of (1) is a
stage weight instead of a power; the staffing dependence is inherited from D, so the diagnostic split and the
staffing=1 blowup come out for free. Variants `_h`, `_hr`, `_fh`, `_fr` select the mechanism pair.

## Predictions recorded BEFORE any fit result (same discipline as Mon's ad/reservoir round)
1. v3 beats v2h_h on held-out **wait_time**: 0.700 -> 0.78-0.85 (the plateau table says the form is right to
   +-15%, and 004's +28 and 003's 7-sigma errors are both wait-estimate artefacts).
2. v3 **LORO overall 0.72-0.77** vs 0.6925. Fold 004 (0.586) gains the most.
3. **_hr vs _h on fold 004** is the clean test of the follow-up/returns story: if returns are what hold the
   sub-cap equilibrium apart from the capped runs, _hr beats _h on 004 by >= 0.02; if the plateau split is just
   patience/leaving, both gain equally and the mechanism stays unidentified (the honest answer, then, is that
   the data do not excite returns: no segment in runs 001-006 combines high discharges with low followup).
4. Transfer: Mon's two physics fixes transferred at 60-70% of the LORO gain (ad +0.037 -> +0.026 public,
   reservoir +0.057 -> +0.034). A LORO 0.6925 -> 0.75 would put the public score near 0.78-0.79 for the
   0.75 gb + 0.25 live mix, i.e. +0.03..+0.04 on 0.7486.

## A dead control, and the real root cause of fold 004
`det = out_n * (1 - g(P,'pl',1.0))` with `pl` absent from PARAMS is identically zero in **every** v2/v3 variant,
so the urgent pool U is empty on all six runs. The chair-admission split is `tw = ug*U + (1-ug)*R`, and with
U = 0 the ug factors cancel exactly (`aR = R*min(1, free/R)`): **the peak model's forecast does not depend on
urgent_priority at all** — one of six controls is inert. The data disagree: the held-out queue residual
correlates -0.26 with ug (the model is too low when ug is high), and run 004 (ug 0.29, the lowest in the data) is
the only long segment whose observed plateau sits below the overflow cap (270.8 vs the model's 304-322).
Fold 004's wait error is downstream of that: with the population 35-50 too high, any wait estimate built on the
population is too high too. `v3c_*` therefore fits `pl` (share who leave rather than deteriorate), `h_d`
(heaviness of a deteriorated patient) and `lU` (deteriorated patients leave too), which is what activates ug.
A no-refit sweep of pl x lU x h_d over the v2h_h dynamics only makes things worse (overall 0.735 -> 0.48-0.69,
004's plateau 304.6 -> 305-324), as expected: those dynamics were fitted with the branch dead, so only a joint
refit can judge it.

## Wait-form selection, leave-one-run-out on the wait parameters only (pools frozen at the v2h_h 6-run fit)
| form | LORO (wait only) | 001 | 002 | 003 | 004 | 005 | 006 |
|---|---|---|---|---|---|---|---|
| powerlaw (v2h) | **0.799** | .915 | .908 | .739 | .742 | .716 | .775 |
| pow / capacity | 0.780 | .907 | .800 | .725 | .640 | .871 | .739 |
| little (v3) | 0.757 | .891 | .814 | .693 | .543 | .818 | .783 |
| mass / D | 0.752 | .860 | .775 | .679 | .569 | .817 | .811 |
| little + offset | 0.752 | .891 | .815 | .679 | .526 | .817 | .781 |
| pow / D | 0.758 | .902 | .835 | .652 | .662 | .714 | .783 |
| little, 1 weight | 0.755 | .869 | .810 | .676 | .552 | .801 | .821 |
| pow / capacity | 0.706 | .802 | .695 | .716 | .563 | .770 | .691 |
In-sample the ranking reverses (little 0.833 vs powerlaw 0.810, run 004 0.899 vs 0.795), so Little's law with five
stage weights **overfits**. Caveat: this judge freezes the pools at a fit whose dynamics were co-tuned with the
power law, which favours it, most of all on 004 (it scores .742 here but only .558 in the real joint LORO). The
joint refit is the arbiter.

## Results
All judges local, 0 simulator steps. LORO = 6 folds, step-weighted, calibrated sigma; h200 = fit on the first 200
steps of all 6 runs, score t >= 200; **mix judge** = the LORO grey-box blended with the peak's own trees/GRU
(0.25 ExtraTrees + 0.75 GRU) over runs 001-005 (only those have tree/GRU OOF) with the blend weight swept - this
is the form that actually gets uploaded, so it is the number to compare.

| core | LORO | wait | queue | disch | h200 | best mix | w_gb |
|---|---|---|---|---|---|---|---|
| **v2h_h** (peak core, v15) | 0.6732 | .701 | .709 | .610 | 0.6188 | 0.6854 | 0.75 |
| v3_h (Little's-law wait) | 0.6883 | .725 | .734 | .606 | 0.6444 | 0.7055 | 0.85 |
| v3c_h (+ urgent_priority) | 0.6844 | .718 | .725 | .611 | - | 0.7023 | 0.80 |
| v3L_h (lean wait, -4 params) | 0.6834 | .712 | .739 | .600 | - | - | - |
| v4_h (+ dual work) | 0.6924 | .741 | .718 | .618 | 0.6480 | 0.7077 | 0.90 |
| **v4c_h** (dual work + ug) | **0.6962** | .755 | .707 | .626 | - | 0.7114 | 0.90 |
| v2h_h, subcap weights | 0.6567 | .717 | .637 | .617 | - | - | - |
| v3_h, subcap weights | 0.6564 | .731 | .628 | .610 | - | - | - |
| v3c_h, subcap weights | 0.6564 | .727 | .619 | .624 | - | - | - |
| **splice: wait+disch v4c, queue v3** | **0.7050** | .755 | .734 | .626 | - | **0.7192** | 0.95 |

Per fold, the splice's parts: v4c_h [.713 .687 .712 **.664** .775 **.593**] against the peak core's
[.740 .655 .715 .568 .725 .545] - the two folds that were failing (004, 006) gain +0.096 and +0.048.

**What worked**
1. **Little's-law wait estimate** (v3): +0.0151 LORO, +0.0256 h200, +0.020 on the mix judge; 5 of 6 folds.
2. **Separate assessment and treatment work per class** (v4): +0.004 more on LORO, +0.004 h200, +0.002 mix.
   On its own that is inside noise, but it is what makes (3) possible - it buys wait (+.016) and sells queue
   (-.016) against v3, which is also why the splice keeps v3's queue.
3. **Activating urgent_priority on top of the dual work** (v4c): +0.004 more LORO, and the two failing folds
   improve most. Note this only helps *with* (2): v3c (same change on the single-work core) was -0.004. With one
   work pool, a deteriorated patient that is heavy to assess is necessarily heavy to treat, which is wrong.
4. **Per-observable splice** of v4c (wait, discharges) and v3 (queue): the best of all 4x8 two-core splices, and
   the same pattern held when the pool was only v3/v4, so it is not a lucky mask. Mix judge 0.7192 vs the peak's
   0.6854 = **+0.0338**; the w_gb curve is broad and smooth (0.85 -> .711, 0.90 -> .718, 0.95 -> .719, 1.0 -> .714).
   **The candidate uses w_gb 0.90**, not the 0.95 optimum, to keep a live hedge and avoid tuning to the judge.

**What did not work**
- Down-weighting capped steps (-0.017 on v2h_h, -0.032 on v3_h). The two sub-cap folds improve exactly as
  designed (004 .568 -> .611, 006 .545 -> .596) but the 1400 capped steps are part of the score, not just the
  loss, and 001/005 lose more (.740 -> .703, .725 -> .642).
- Every alternative wait form other than Little's law, on the frozen-pool judge: pow/capacity 0.706,
  pow/throughput 0.758, mass/throughput 0.752, Little's law + offset 0.752, against the incumbent power law 0.799
  and Little's law 0.757. In-sample the ranking reverses, so the 5 stage weights overfit; across the 6 v3_h folds
  wa spans 0.002-0.879 and wtq 0.044-0.978 while kw, aw, wbd and q0 are stable.
- Pruning the unidentified stage weights (v3L_h: keep only the bed weight, fix the other four at 1.0) costs
  -0.005 LORO against v3_h, so the weights are absorbing something real even though no single fold pins them.
- Returning case mix as the second mechanism: `_hr` variants never separated from `_h`, and the sub-cap plateaus
  have fu 0.95 *and* fu 0.23. The brief says exactly two of fatigue / handover / returning case mix apply; on this
  data the identified pair is **handover + returning case mix is not distinguishable**, and what the fits actually
  reward is handover plus the deterioration path of (3). Fatigue (`_fh`, `_fr`) never won either.

**Prediction scorecard** (recorded before any result): (1) wait 0.78-0.85 -> got 0.755 at best, **miss**;
(2) LORO 0.72-0.77 -> got 0.6962 for the best single core, 0.7050 for the splice, **miss**; (3) _hr vs _h on fold
004 -> no separation, so the honest branch of that prediction, **hit**; (4) transfer at 60-70% of the local gain
-> pending the public score.

**Expected public score.** Mix judge +0.0338 over the peak's own 0.6854. At Monday's transfer rate (ad +0.037
LORO -> +0.026 public, reservoir +0.057 -> +0.034, both ~65%) that is **0.7486 -> 0.77 +- 0.015**. Against it:
hospital's one previous held-out-validated change (Sun's 6-run refit) went the wrong way publicly, and this
candidate's in-sample score over all 6 runs is slightly *below* the peak's (0.7523 vs 0.7597 for v3 alone at
w_gb 0.90) - which is the expected signature of less overfitting, but is not evidence.

## Candidates built (validated, NOT uploaded - uploads are the user's action)
- `candidates/v24h_hq_splice/hospital_queue` - **primary.** predict_blend wrapper over p0 (v4c core, wait +
  discharges) and p1 (v3 core, queue), each = 0.90 gb + 0.025 ExtraTrees + 0.075 GRU. The tree and GRU members
  are lifted byte-identical from the scored 0.7486 payload (`experiments/hq_pack.py` edits that payload rather
  than rebuilding: no saved gru_models joblib has the peak's exact 2-seed/4-run set, so `build_mix.py` asserts).
- `candidates/v24hb_hq_v3h_b90/hospital_queue` - **backup**, single core (v3 only), one structural change, mix
  judge 0.7055.
Both grey-box fits use runs 001-005, matching v15's training set (Sunday's 6-run refit lost 0.009 publicly).

## Tooling added
`experiments/hq_resid.py` (held-out residuals per run/segment, residual-vs-driver correlations),
`experiments/hq_mix.py` (mix/splice judge over saved LORO preds), `experiments/hq_lab.py` (hq_gb_eval plus
per-step fit weights), `experiments/hq_pack.py` (candidate builder that edits the scored payload),
`--runsel` added to `experiments/hq_gb_eval.py`. Cores: `hospital_queue_core_v3{,_h,_hr,_fh,_fr}`,
`_v3L_h`, `_v3c_{h,hr}`, `_v4{,_h,_hr}`, `_v4c_{h,hr}`.
