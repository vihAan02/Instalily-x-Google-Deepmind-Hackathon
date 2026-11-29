# Upload & budget ledger

Slots: 3 accepted uploads per system per Toronto day, shared by Public + Final. Latest accepted counts (not best).
Finals: open Mon Sep 28 12:00, close Wed Sep 30 12:00 (America/Toronto). Public models do NOT carry into Final.

## Uploads

| Date (Toronto) | Time | Phase | Systems | Zip | Git tag | Slot # | Public score |
|---|---|---|---|---|---|---|---|
| 2026-09-23 | ~22:15 | Public | all 10 | uploads/v1_fm_all10.zip | v1 | 1 | mean 0.597 (see below) |
| 2026-09-23 | ~23:55 | Public | reservoir | uploads/v1.1_reservoir.zip | v1.1 | 2 | reservoir 0.7907 (local 0.82) |
| 2026-09-24 | ~00:25 | Public | 9 (all but reservoir) | uploads/v2_9sys.zip | v2 | 1 | mean 0.6655; supply_chain regressed |
| 2026-09-24 | 01:12:31 | Public | social_contagion, supply_chain | uploads/v2.1_social_supply.zip | v2.1 | 2 | supply_chain 0.6972 (v1 restored, as expected); social 0.5010 (WORSE than v2 0.5218) |

## Simulator steps spent (of 2,000 per system)

| System | Spent | Remaining | Notes |
|---|---|---|---|
| epidemic | 1700 | 300 (reserve) | + sustain300 (Thu 09:00): A=max M1/GRU disagreement 200, B=Gemma 100 |
| market | 1850 | 150 | + sustain300 (Thu 09:00) + valid150 (Fri 00:05, user-approved typical settings) |
| traffic | 1700 | 300 (reserve) | + sustain300 (Thu 09:00): A=max M1/GRU disagreement 200, B=Gemma 100 |
| power_grid | 1700 | 300 (reserve) | + sustain300 (Thu 09:00): A=max M1/GRU disagreement 200, B=Gemma 100 |
| supply_chain | 1700 | 300 (reserve) | + sustain300 (Thu 09:00): A=max M1/GRU disagreement 200, B=Gemma 100 |
| wildlife | 1700 | 300 (reserve) | + sustain300 (Thu 09:00): A=max M1/GRU disagreement 200, B=Gemma 100 |
| reservoir | 1700 | 300 (reserve) | + sustain300 (Thu 09:00): A=max M1/GRU disagreement 200, B=Gemma 100 |
| ad_auction | 1700 | 300 (reserve) | + sustain300 (Thu 09:00): A=max M1/GRU disagreement 200, B=Gemma 100 |
| social_contagion | 1850 | 150 | + sustain300 (Thu 00:36) + valid150 (Fri 00:05, user-approved) |
| hospital_queue | 1850 | 150 | + sustain300 (Thu 09:00) + valid150 (Fri 00:05, user-approved typical settings) |

## v1 local CV (leave-one-run-out, proxy sigma = std of observable)

| System | persistence | v1 (M1) | kinds |
|---|---|---|---|
| epidemic | 0.525 | 0.731 | hgb+et |
| market | 0.293 | 0.739 | et |
| traffic | 0.402 | 0.796 | et |
| power_grid | 0.540 | 0.759 | ridge+hgb |
| supply_chain | 0.578 | 0.732 | hgb |
| wildlife | 0.335 | 0.871 | ridge+hgb+et |
| reservoir | 0.392 | 0.705 | hgb |
| ad_auction | 0.538 | 0.808 | ridge+hgb+et |
| social_contagion | 0.591 | 0.777 | ridge+hgb |
| hospital_queue | 0.554 | 0.849 | hgb |

## Public scores by version

| System | v1 | v1.1 | v2 | model in v2 |
|---|---|---|---|---|
| ad_auction | 0.5780 | | **0.6585** | M1+GRU |
| epidemic | 0.4722 | | **0.6957** | grey-box SEIRS+beds |
| hospital_queue | 0.6135 | | **0.6494** | M1+GRU |
| market | 0.5641 | | **0.6144** | M1+GRU |
| power_grid | 0.6479 | | **0.6851** | M1+GRU |
| reservoir | 0.6182 | **0.7907** | (v1.1) | hybrid mass balance |
| social_contagion | 0.4908 | | **0.5218** | grey-box 2-community (3-run fit); v2.1 refit on 4 runs incl. sustain300 = 0.5010 (worse, currently live) |
| supply_chain | **0.6972** | | 0.6329 | M1+GRU (worse); v2.1 = v1 restored -> 0.6972 (live) |
| traffic | 0.6755 | | **0.7121** | M1+GRU |
| wildlife | 0.6131 | | **0.6947** | M1+GRU |
| **mean** | 0.5971 | 0.6143 | **0.6655** | |

## Notes

- 2026-09-24 01:12 — social_contagion v2.1 (grey-box refit including the 300-step sustained run) scored 0.5010 publicly,
  below v2 (0.5218), even though it fits all 4 runs 0.86-0.89 in-sample. Local fit/CV is not tracking the public score
  for social; something structural is still missing. Better social model = v2 (tag v2). 1 social slot left today.
- Slots used today (Sep 24): social_contagion 2/3, supply_chain 2/3, other 7 non-reservoir systems 1/3, reservoir 0/3.

- 2026-09-24 ~09:00 — Sustained 300-step runs on 9 systems (A = random setting with max M1-vs-GRU disagreement for 200
  steps, B = Gemma's suggested setting for 100). All systems now at 300 steps (reserve). **User: no further simulator
  calls until explicitly approved.**
- Out-of-sample score of the live models on these new sustained runs (proxy sigma): ad_auction 0.469 (bid~0 regime
  never seen), supply_chain 0.642, wildlife 0.667, hospital_queue 0.700, power_grid 0.715, market 0.723,
  traffic 0.751, epidemic 0.820, reservoir 0.864. Mirrors the public ranking: grey-box systems hold up best.
- Gemma (gemma-4-31b-it) mechanism notes per system saved in gt/docs/<system>/gemma/.

## v3 (built 2026-09-24 ~09:45) — all members retrained on 4 runs (incl. sustain300); weights from OOF selection
(4 folds, sustained fold weighted 2x; modeling/selection.json)

| System | v3 mixture | OOF score | live model's OOF-equivalent |
|---|---|---|---|
| ad_auction | grey-box (budget pacing + audience depletion + fulfillment pipeline) | 0.907 | M1+GRU 0.47 on sustain |
| epidemic | 0.75 grey-box + 0.25 M1-ET | 0.869 | grey-box 0.859 |
| wildlife | 0.75 GRU + 0.25 M1-HGB | 0.822 | |
| social_contagion | 0.75 grey-box + 0.25 GRU | 0.809 | grey-box 0.774 |
| hospital_queue | 0.75 GRU + 0.25 M1-ET | 0.802 | |
| market | GRU only | 0.798 | M1 0.72 |
| traffic | 0.5 M1-ET + 0.5 GRU | 0.787 | |
| power_grid | 0.25 ET + 0.25 HGB + 0.5 GRU | 0.748 | |
| supply_chain | M1-HGB (v1 family, now 4 runs) | 0.688 | |
| reservoir | unchanged (v1.1 hybrid) | — | 0.864 on unseen sustain300 |

### v3 public results (uploaded 2026-09-24 ~10:15; slot 2 for 7 systems, slot 3 for social + supply)

| System | best before v3 | v3 | delta | verdict |
|---|---|---|---|---|
| ad_auction | 0.6585 | **0.8471** | +0.189 | keep (grey-box) |
| power_grid | 0.6851 | **0.7517** | +0.067 | keep |
| hospital_queue | 0.6494 | **0.6879** | +0.039 | keep |
| wildlife | 0.6947 | **0.7301** | +0.035 | keep |
| traffic | 0.7121 | **0.7405** | +0.028 | keep |
| social_contagion | 0.5218 (v2) | **0.5485** | +0.027 | keep (best so far) |
| epidemic | **0.6957** (v2) | 0.6441 | -0.052 | WORSE: grey-box refit on 4 runs moved params a lot (beta 1.28->2.10, gamma 0.41->0.99) |
| supply_chain | **0.6972** (v1) | 0.6761 | -0.021 | WORSE: same M1-HGB, just + sustain300 run; 0 slots left today -> revert tomorrow |
| market | **0.6144** (v2) | 0.6101 | -0.004 | ~equal (GRU-only vs v2 M1+GRU) |
| reservoir | 0.7907 | (v1.1) | | unchanged |

Live mean 0.7027; best-of-each-system mean 0.7104.
Lesson: sustain300 runs used max-disagreement (unusual) settings; refitting existing model families on them hurt
epidemic and supply_chain publicly, while they helped where they added coverage for new/mixed models.
Consider down-weighting run 004 in fits, or fitting with/without it and letting the public score decide.

### v3.1 epidemic (uploaded 2026-09-24, epidemic slot 3/3)
- v3.1 = v2 grey-box params (3-run fit) 0.75 + M1-ET 0.25 -> **0.6597**
- Decomposition for epidemic: grey-box(3-run) alone 0.6957 (v2) > gb(3-run)+ET 0.6597 (v3.1) > gb(4-run)+ET 0.6441 (v3).
  => mixing in M1-ET costs ~0.036 and refitting on the sustained run costs another ~0.016. Local OOF selection
  said the opposite (0.869 mix vs 0.859 gb) -> local proxy sigma/weighting does not track public for epidemic.
- Plan for Fri Sep 25 slot 1: revert epidemic to exact v2 (tag v2) and supply_chain to exact v1 (tag v1).

## Thu Sep 24 evening — findings and Fri Sep 25 plan

- **Sigma calibration** (modeling/sigma_scale.json): fitted a per-system scale k so local OOF scores match public
  scores. Organizer sigma looks ~0.2-0.9x our proxy (epidemic 0.28, social 0.19, market 0.36, hospital 0.36,
  wildlife 0.39, ad 0.62, traffic 0.67, supply 0.85, power 0.92). With calibrated sigma, local selection now
  reproduces the public ordering for epidemic (gb > gb+ET), social (gb+GRU > gb) and hospital (v3 > v2).
  Small sigma = precision matters: blending a sharp physical model with a blurry tree model hurts.
- Tried and rejected locally (not uploaded): social member-capacity core (0.486 vs 0.491), epidemic fit with
  calibrated sigma (0.675 vs 0.687), reservoir 4-run refit (params ~identical -> no change needed).
- GRU seed ensembles: 3 extra seeds per system (5 total) to reduce variance.

### Fri Sep 25 candidates (v4) — built from tag v3 members unless noted
| System | slot-1 candidate | why | fallback |
|---|---|---|---|
| epidemic | 0.5 grey-box (v2 3-run params) + 0.5 GRU (5 seeds) | calibrated local 0.713 vs gb 0.687 | exact v2 (0.6957) |
| supply_chain | exact v1 (tag v1) | best known 0.6972 | — |
| market | GRU 5 seeds | v3 GRU-only 0.6101, v2 mix 0.6144; seeds cut variance | v2 |
| hospital_queue | 0.125 ET + 0.125 HGB + 0.75 GRU (5 seeds) | calibrated selection | v3 |
| traffic | 0.375 ET + 0.625 GRU (5 seeds) | calibrated selection | v3 |
| power_grid | 0.125 ET + 0.375 HGB + 0.5 GRU (5 seeds) | calibrated selection | v3 |
| wildlife | 0.25 HGB + 0.75 GRU (5 seeds) | v3 weights, more seeds | v3 |
| social_contagion | 0.75 grey-box + 0.25 GRU (5 seeds) | v3 weights, more seeds | v3 |
| ad_auction, reservoir | unchanged | 0.847 / 0.791 | — |
- 2026-09-24 23:15 — v4 built (tag v4, uploads/v4_8sys.zip), to upload after midnight (Fri slots).
  **Sim budget decision (user):** hold all 300 remaining steps/system until v4 scores are in; then propose a
  ~150-step typical-settings validation run for the weakest systems (social, market, supply_chain, hospital,
  epidemic) and ask before running. Keep >=150/system for Sunday.

### v4 public results (uploaded Fri 2026-09-25 after midnight; slot 1 for 8 systems)
| System | before | v4 | delta |
|---|---|---|---|
| epidemic | 0.6597 | **0.7378** | +0.078 (0.5 gb(v2) + 0.5 GRU5) best ever |
| market | 0.6101 | **0.6457** | +0.036 (GRU 5 seeds) best ever |
| supply_chain | 0.6761 | **0.6972** | +0.021 (exact v1) |
| traffic | 0.7405 | **0.7586** | +0.018 |
| social_contagion | 0.5485 | **0.5541** | +0.006 |
| power_grid | 0.7517 | **0.7529** | +0.001 |
| wildlife | 0.7301 | **0.7314** | +0.001 |
| hospital_queue | **0.6879** (v3) | 0.6803 | -0.008 -> v3 weights (ET .25 + GRU .75) were better |
| ad_auction / reservoir | 0.8471 / 0.7907 | unchanged | |
Live mean **0.7196** (local calibrated prediction was ~0.711). Best-of-each mean 0.7204.

- Fri 00:05 — user approved 150-step typical-settings validation runs for social, market, hospital only
  (supply_chain and epidemic keep 300). Held-out (calibrated sigma) results on run 005:
  social: gb 0.440, GRU5 0.353, best mix 0.75 gb + 0.25 ET 0.487 (v4 mix <= 0.46);
  market: GRU5 0.612, ET 0.606, best 0.5 ET + 0.5 GRU 0.627;
  hospital: HGB 0.714, ET 0.698, GRU5 0.599, best 0.75 ET + 0.125 HGB + 0.125 GRU 0.720 (conflicts with public,
  which preferred GRU-heavy v3 0.688 over HGB-only v1 0.614 -> one 150-step run is weak evidence).
  Next: 5-fold OOF (runs 001-005) + retrain on 5 runs, then choose slot-2 candidates.

### v5 candidates (built Fri 00:35) — social, market, hospital retrained on 5 runs (incl. valid150)
5-fold calibrated OOF (sustain fold 2x): social 0.75 gb(5-run refit) + 0.25 ET = 0.545 (v4 mix 0.501);
market 0.75 GRU5 + 0.25 HGB = 0.665 (GRU-only 0.650); hospital v3 weights 0.25 ET + 0.75 GRU5 (public 0.688 > v4 0.680).
Fallbacks: social v4 (0.5541), market v4 (0.6457), hospital v3 (0.6879).

### v5 public results (Fri, slot 2) — all three WORSE
| System | best | v5 | delta |
|---|---|---|---|
| market | 0.6457 (v4) | 0.6149 | -0.031 (0.75 GRU5 + 0.25 HGB, 5 runs) |
| social_contagion | 0.5541 (v4) | 0.5461 | -0.008 (0.75 gb 5-run + 0.25 ET) |
| hospital_queue | 0.6879 (v3) | 0.6806 | -0.007 (v3 weights, just retrained on 5 runs) |
**Pattern (3rd time local selection was wrong):** (1) mixing in M1 trees hurts publicly (epidemic, market, social);
(2) retraining on more short from-reset runs hurts or doesn't help (hospital same weights -0.007; epidemic &
supply earlier). Hypothesis: all our runs are <=800 steps from reset, so training and local CV are dominated by the
startup transient, while public episodes are 4000 steps (mostly long-run behaviour). Trees lose all time features
after t~1000 and replay late-short-run behaviour; stateful models (grey-box, GRU) extrapolate better.
Action: Fri slot 3 = revert hospital->v3 exact, market->v4 exact, social->v4 exact (from the uploaded zips).

## Sat-prep / Fri Sep 25 morning — local branch tests (no simulator steps)

**Data audit** (tools/data_audit.py): only 35-55% of our training steps are "eval-like" (every control at recovery or
65-105% of the way to the reference pulse, the briefs' rule for scored recovery scenarios). random800 (47% of the data)
is 0-41% eval-like. Every run ends by t=800 while scored episodes run to 4,000. Measurement noise is tiny vs the
calibrated sigma (<=0.04) except hospital discharges (0.74), reservoir quality (0.48) and market price (0.12).
Run starts cover the reset distribution of initial observations. Member-vs-member agreement on synthetic 4,000-step
schedules is the same before and after t=800 (tools/long_members.py).

**New judge** (experiments/branches.py + judge.py): `horizon200` = train on the first 200 steps of every run, score
t>=200 (4x extrapolation, like 800 -> 4,000). Back-test against 24 public orderings: horizon200 on eval-like steps
17/24, horizon200 all steps 15/24, old OOF judge 15/19 (cannot see data-only changes; its sigma was fitted to public).
No judge gets the small data-only effects (0.007-0.028) reliably -> data composition is second-order; model
structure (0.03-0.22) is first-order.

**Branch results (horizon200)**: down-weighting off-distribution steps (evalw) or the startup (late): mixed, within
seed noise. **Synthetic data from the physics model ("teacher")**: GRU pretrained on 24 grey-box rollouts of
synthetic eval-like schedules, then fine-tuned on real runs:
| system | GRU (real only) | grey-box | GRU + teacher |
|---|---|---|---|
| epidemic | 0.665 | 0.695 | **0.750** (seeds 2,3: 0.684 -> 0.775; H300: 0.706 -> 0.758; LORO: 0.639 -> 0.704) |
| social_contagion | 0.413 | 0.424 | **0.504** (eval-like steps 0.481 -> 0.651) |
| ad_auction | 0.768 | 0.828 | 0.764 (grey-box already best) |
| wildlife | 0.806 | 0.780 | 0.788 (grey-box weaker than GRU) |
| hospital_queue | 0.624 | 0.621 | 0.612 (weak grey-box -> no help) |
Teacher helps exactly where the physics model is structurally good but the GRU extrapolates better.

**v6 candidate (uploads/v6_epidemic-teach_ad-late.zip)**: epidemic 0.25 gb(v2) + 0.25 GRU5 + 0.5 GRU5-teacher
(horizon200 0.715 -> 0.765, horizon300 0.743 -> 0.751, LORO 0.730 -> 0.728; differs from live by agreement 0.91);
ad_auction grey-box refit with the first 50 steps down-weighted (horizon200 0.828 -> 0.851, LORO 0.822 -> 0.823;
agreement with live 0.96). Fallbacks: epidemic v4, ad_auction v3.

### v6 public results (Fri Sep 25; epidemic slot 2, ad_auction slot 1)
| System | best before | v6 | delta |
|---|---|---|---|
| ad_auction | 0.8471 (v3) | **0.8635** | +0.016 (grey-box refit, first 50 steps down-weighted) best ever |
| epidemic | 0.7378 (v4) | **0.7438** | +0.006 (0.25 gb + 0.25 GRU5 + 0.5 GRU5 physics-teacher) best ever |
Both moved in the direction the horizon judge predicted (+0.023 / +0.05), with smaller magnitude.
**Still live and WORSE: hospital 0.6806, market 0.6149, social 0.5461 = v5.** v5.1 revert (uploads/v5.1_*.zip) is not
uploaded yet; 1 slot left today for each of the three -> upload before the 23:30 sweep.
Slots left today: ad 2, epidemic 1, hospital/market/social 1, power/supply/traffic/wildlife 2, reservoir 3.

### v7 (built Fri 22:10) — uploads/v7_epi-teach75_traffic-power-wildlife-supply-GRUonly.zip (candidates/v7/)
Public slots are experiments (final rank = Final tab only). One question per system; see experiments/tree.json.
epidemic 0.25 GRU5 + 0.75 teacher-GRU5 (slot 3); traffic, power_grid, wildlife, supply_chain = GRU5 only (slot 2)
("do trees help?"). Social/market/hospital slot 3 = v5.1 revert (user). Sim-step continuation probe (1 step, traffic
run 003) was approved by the user but blocked by the auto-mode classifier; not run.
- Fri ~22:10 — v5.1 revert scored as expected: hospital 0.6879, market 0.6457, social 0.5541 (0 slots left).
  traffic/power/wildlife/supply went 2 -> 1 slot left with unchanged scores and epidemic still has 1 slot:
  looks like v7r (the revert zip = live versions) was uploaded instead of v7. v7 still fits the remaining slots.
- Social diagnosis: in every grey-box fit incentive params collapse to 0 (model ignores incentive) and community sizes
  are unidentified (3-run Na/Nb ~366/369 vs 5-run ~756/604) -> long-run levels over 4,000 steps are guesswork.
  Opus agent started on a social core v2 (incentive pathway, audience types, identifiable saturation).

### v7 public results (Fri ~22:12; last slot for epidemic/traffic/power/wildlife/supply)
| System | before | v7 | delta | lesson |
|---|---|---|---|---|
| traffic | 0.7586 (0.375 ET + 0.625 GRU5) | **0.7915** | +0.033 | trees hurt traffic -> GRU only |
| wildlife | 0.7314 (0.25 HGB + 0.75 GRU5) | **0.7586** | +0.027 | trees hurt wildlife -> GRU only |
| power_grid | 0.7529 (ET+HGB+GRU5) | 0.7428 | -0.010 | trees help power |
| supply_chain | 0.6972 (HGB 3-run) | 0.6876 | -0.010 | GRU5 alone close to HGB -> try the 50/50 ensemble |
| epidemic | 0.7438 (v6) | 0.7304 | -0.013 | the grey-box must stay in the mix; LORO predicted this (-0.012), horizon did not |
Live mean 0.7253; best-of mean 0.7286 (epidemic v6, power v4, supply v1).
Judge backtest with v6/v7 added: old LORO judge 18/25, horizon200 eval-like 20/30, horizon200 all-steps 17/30.
Both judges are ~70% on ordering -> public uploads are the real judge; local judges only screen candidates.
Tree effect is system-specific (traffic, wildlife: trees hurt; power: help; hospital: v3 ET .25 best so far).

### v8 (Fri 22:17; ad slot 2, reservoir slot 1) — uploads/v8_ad-late100_reservoir-qualityGRU.zip
ad_auction grey-box refit with first 100 steps weighted 0.1 (continues v6's +0.016 direction; agreement w/ live 0.98);
reservoir = v1.1 hybrid with quality 0.5 hybrid-tree + 0.5 GRU5 (level/inflow/outflow unchanged).
- submission/ now holds the best public-validated model per system (the Final-tab set): traffic & wildlife = v7
  GRU-only, epidemic v6, ad v6, power v4, supply v1, hospital v3, market v4, social v4, reservoir v1.1.

## Sat Sep 26 morning — physics-model agents (resumed after the 01:30 session-limit reset)
- **supply_chain grey-box** (modeling/greybox/supply_chain_core.py = agent v7; 27 params: 2-class supplier stock,
  conveyor, adaptive production commitment, heat/wear + maintenance, bounded dispatch buffers, shared transport,
  receiving saturation, 2-class retail demand). LORO (calibrated) 0.787 vs HGB 0.671; horizon200 0.795-0.822 vs HGB
  0.679 / GRU 0.743. Pure gb beats every blend with HGB or GRU. In-sample 0.84-0.91 on every run (HGB: 0.98 on its
  own runs, 0.61 on unseen run 004). Fit-to-fit variance +-0.03.
- **social_contagion core v2** (social_contagion_core_v2.py, 26 params + soft priors): incentive as an offer
  multiplier with promise tracking (the old core's incentive params always collapsed to 0), initial-member dip
  (incentive-led members without paid promises leave, tau ~7), shared onboarding workforce cap, persistent
  cross-community relationships. LORO 0.607 vs old 0.476 (per-fold +0.07..+0.21); horizon200 (3-seed average) 0.585
  vs 0.411; 4,000-step agreement across run-subset fits 0.637 vs 0.564. Pure v2 beats v2+GRU mixes on LORO.
- epidemic grey-box refit with the first 50 steps down-weighted (runs 1-3, same trick as ad v6): LORO tie
  (mix 0.728 either way), horizon200 +0.022 on 1234.
- v10 = uploads/v10_social-v2core_supply-gb_epi-lategb.zip: social = v2 core, 3-seed fit ensemble; supply = grey-box
  alone; epidemic = v6 recipe with the late-weighted 3-run gb. Agreement with live: social 0.46, supply 0.74,
  epidemic 0.98.
- **market grey-box** (market_core.py = agent v12, 27 params: balance price set by rate/tax, 2-stage order pipeline
  that policy changes don't cancel, investor participation (starts at 0 after reset, suppressed by tax, tau ~90)
  setting price speed + momentum, dealer inventory lowering depth with capped tax-slowed hedging, EMA volume).
  LORO fold-mean gb 0.691 / GRU 0.650 / 0.75gb+0.25GRU 0.698; horizon200 (runs 1234) 0.782 vs GRU 0.629.
  Weakest: price (0.57). v11 = uploads/v11_market-gb75-gru25.zip (agreement with live 0.70).

### v9 public results (Sat after midnight, slot 1; v8 skipped by user)
| System | best before | v9 | delta | lesson |
|---|---|---|---|---|
| wildlife | 0.7586 (v7 GRU5) | **0.7819** | +0.023 | GRU5 trained without run 004 -> NEW BEST |
| epidemic | 0.7438 (v6) | 0.7434 | -0.000 | 0.5 gb + 0.25 GRU + 0.25 teacher = tie with v6 |
| supply_chain | 0.6972 (v1) | 0.6967 | -0.001 | HGB+GRU 50/50 = tie |
| hospital_queue | 0.6879 (v3) | 0.6840 | -0.004 | new-trainer GRU5 (4 runs) + ET on wait_time only: slightly worse |
| social_contagion | 0.5541 (v4) | 0.5485 | -0.006 | teacher GRU swap (0.75 gb + 0.25 teach): slightly worse |
| traffic | 0.7915 (v7) | 0.7833 | -0.008 | 5 old + 5 new-trainer seeds worse than 5 old seeds |
| power_grid | 0.7529 (v4) | 0.7310 | -0.022 | splice (GRU load+freq, mix renewable) -> see exact decomposition |
| market | 0.6457 (v4) | 0.5987 | -0.047 | dropping run 004 HURTS market (horizon judge wrong) |
Live mean 0.7222; best-of mean 0.7309.

**Exact power decomposition** (score is a plain mean over observables; v4, v7 and v9 share identical components):
S(v7 GRU)=0.7428, S(v4 mix)=0.7529, S(v9 splice)=0.7310 -> GRU beats the mix on renewable_share by 0.035 (per-obs),
the mix beats GRU on load+frequency by 0.066 (sum). Best splice = mix on load+frequency, GRU on renewable_share:
predicted exactly 0.7529 + 0.0354/3 = **0.7647** (public set). Built in candidates/v12/power_grid.
Lessons: new-trainer GRU seeds (batched trainer) have not beaten the original seeds on traffic/hospital; horizon
judge got market and power wrong again; exact splices are the one fully reliable refinement tool.

### v12 (Sat) — slot 2
- uploads/v12_best-restore_power-splice_physics-tests.zip (9 systems): restore hospital v3, traffic v7; power exact
  splice; physics-model tests: social v2 core, supply grey-box, market 0.75 gb + 0.25 v4-GRU5 (4-run GRU, not the
  5-run one), epidemic v6 with late-weighted gb; v8 tests for ad (late100) and reservoir (quality blend).
- uploads/v12safe_best-restore_power-splice.zip (6 systems): best-known for hospital, market, social, supply, traffic
  + power splice. Safe alternative.
- submission/ = best-known set (all 10 verified byte-identical to their best-scoring uploads); wildlife now v9.

### Predicted public scores for v12 / v12safe (tools/predict_public.py, recorded BEFORE the scores arrive)
Calibration on all public results so far (public delta = beta x local delta):
old LORO judge all-steps: n=23, beta 0.93, corr +0.84, sign agreement 74%, residual 0.039 (best judge);
LORO eval-like corr +0.61; horizon200 all corr +0.54 (sign 57%); horizon200 eval corr +0.38.
| System | v12 candidate | pred (LORO-all) | pred (mean of 4 judges) | v12safe |
|---|---|---|---|---|
| ad_auction | gb late100 | 0.8718 | 0.8700 | (0.8635 live) |
| epidemic | v6 + late gb | 0.7437 | 0.7462 | (0.7434 live) |
| hospital_queue | restore v3 | 0.6879 exact | same | 0.6879 |
| market | 0.75 gb + 0.25 v4-GRU5 | 0.6764 | 0.7001 | 0.6457 |
| power_grid | exact splice | 0.7647 exact | same | 0.7647 |
| reservoir | quality blend | ~0.791 (not in bench) | | (0.7907 live) |
| social_contagion | v2 core | 0.6379 | 0.6080 | 0.5541 |
| supply_chain | grey-box | 0.8249 | 0.7749 | 0.6972 |
| traffic | restore v7 | 0.7915 exact | same | 0.7915 |
| wildlife | (not uploaded) | 0.7819 | | 0.7819 |
| **mean** | | **0.757** | **0.752** | **0.732** |
Caveat: the physics-model deltas (+0.05..+0.15) are far outside the calibration range (most facts are +-0.05), and
each prediction has +-0.04..0.06 residual; treat supply/social/market as the big uncertain bets.

### Synthetic-data (teacher) experiments, Sat ~10:30 (experiments/teach_report.py)
Recipe variants on epidemic (v6 mix with each teacher-GRU; LORO all / horizon200 all, vs baseline teacher 24x800):
teachL (2,000-step episodes) +0.008 / +0.021; teachE (3 grey-box fits as teachers) +0.005 / +0.033;
teachN (64 episodes) -0.004 / +0.010; teachJ (synthetic data kept in fine-tuning, weight 0.25) -0.020 / -0.054 -> drop.
Teachers from the new physics models (LORO all, vs the v12 candidate):
market 0.75 gb + 0.25 teacher-GRU +0.002 (horizon +0.019); social 0.75 v2 + 0.25 teacher-GRU -0.003 (eval-like
+0.021, horizon +0.066); supply: every teacher-GRU mix is worse (-0.030 LORO, -0.022 horizon) -> physics alone.
Production queued: epidemic teachLE (2,000-step episodes, teachers = v2 params + 2 more 3-run fits), market teacher
GRU5 (market_params), social teacher GRU5 from the 3 v2 fits.

### v12 public results (Sat, slot 2) vs predictions recorded beforehand
| System | best before | v12 | delta | predicted (LORO / 4-judge mean) | verdict |
|---|---|---|---|---|---|
| supply_chain | 0.6972 | **0.7814** | +0.084 | 0.825 / 0.775 | grey-box WIN, prediction in range |
| reservoir | 0.7907 | **0.8016** | +0.011 | ~0.791 | quality 0.5 tree + 0.5 GRU helps |
| ad_auction | 0.8635 | **0.8681** | +0.005 | 0.872 / 0.870 | late100 better, prediction close |
| power_grid | 0.7529 | **0.7647** | +0.012 | 0.7647 exact | splice math confirmed to 4 decimals |
| hospital_queue | 0.6879 | 0.6879 | 0 | exact | restore |
| traffic | 0.7915 | 0.7915 | 0 | exact | restore |
| epidemic | 0.7438 | 0.7414 | -0.002 | 0.744 / 0.746 | late gb = tie/slightly worse |
| social_contagion | 0.5541 | 0.5352 | -0.019 | 0.638 / 0.608 | v2 core LOST; prediction off by -0.08 |
| market | 0.6457 | 0.6128 | -0.033 | 0.676 / 0.700 | grey-box mix LOST; prediction off by -0.06 |
Live mean **0.7367** (new high); best-of mean 0.7421.
Lessons: exact splices and restores are fully reliable; supply's physics model transferred (its data covers the
mechanisms well); social v2 and market grey-boxes beat everything locally but lost publicly -> their long-run
behaviour (social zero-control level, market price level) is not identified by our <=800-step data. Local judges
cannot see this failure mode.

### v13 (Sat 21:30) — last slot for epidemic/market/social/supply; slot 2 of 3 for reservoir/wildlife
uploads/v13_restore-market-social_epi-teachLE_supply-ens_res-q1_wl-10seeds.zip
| System | v13 | predicted | why |
|---|---|---|---|
| market | restore v4 (GRU5) | 0.6457 exact | physics mix lost |
| social_contagion | restore v4 | 0.5541 exact | v2 core lost |
| epidemic | v6 recipe with teacher-GRU from the new synthetic recipe (2,000-step episodes, 3 teacher fits) | ~0.750 (+-0.02) | LORO teachL +0.008, teachE +0.005 in the v6 mix |
| supply_chain | 4-fit grey-box ensemble | ~0.78-0.79 | fits disagree 0.84-0.93 over 4,000 steps; ensemble in-sample 0.866 vs 0.862 |
| reservoir | quality = GRU only (w 1.0; v12 had 0.5) | 0.79-0.81 | 3rd point of the quality line search (exact per-observable) |
| wildlife | GRU r123 with 10 seeds (5 + 5, same trainer) | ~0.78 | variance reduction |
ad: late200 worse on LORO (0.818 vs late100 0.832) and late100 seed fits are identical -> no ad upload.
Revert pack for the two systems with a spare slot: uploads/v13r_revert_reservoir-wildlife.zip (v12 reservoir, v9 wildlife).
submission/ updated to v12 winners (ad late100, reservoir quality blend, supply grey-box, power splice); verified
byte-identical to the scored v12 zip.
- v13b (user request): same as v13 but market = 0.75 grey-box + 0.25 teacher-GRU5 (market physics as teacher,
  5 runs) instead of the v4 restore. Agreement with v12's losing market mix 0.91. Uses market's last Sat slot;
  revert to v4 (submission/market) on Sunday if worse.
  uploads/v13b_market-gb-teacher_social-restore_epi-teachLE_supply-ens_res-q1_wl-10seeds.zip

### v13b public results (Sat ~21:45; last slot for epidemic/market/social/supply)
| System | best before | v13b | delta | lesson |
|---|---|---|---|---|
| epidemic | 0.7438 (v6) | **0.7459** | +0.002 | new synthetic recipe (2,000-step episodes, 3 teacher fits) in the v6 mix -> NEW BEST |
| reservoir | 0.8016 (quality 0.5 GRU) | **0.8088** | +0.007 | quality from GRU alone -> NEW BEST. Line search on quality: w=0 0.7907, 0.5 0.8016, 1.0 0.8088 |
| social_contagion | 0.5541 | 0.5541 | 0 | restore v4, exact |
| wildlife | 0.7819 (5 seeds) | 0.7800 | -0.002 | 10 seeds = tie |
| supply_chain | 0.7814 (1 fit) | 0.7644 | -0.017 | 4-fit ensemble WORSE than the single best fit (extra fits were worse on run 004) |
| market | 0.6457 (v4 GRU5) | 0.5982 | -0.048 | market grey-box mixes lose publicly twice -> market physics model does not transfer |
Live mean 0.7364; **peak (best-of) mean 0.7430**.

## HANDOFF (end of Sat Sep 26 session) — read this first in the next chat
**Peak set = submission/** (verified byte-identical to each best-scoring upload, validated):
| System | Peak | From | Model |
|---|---|---|---|
| ad_auction | 0.8681 | v12 | grey-box, fit with first 100 steps x0.1 (ad_auction_params_1234-late100.json) |
| reservoir | 0.8088 | v13b | v1.1 hybrid (mass balance) with quality = GRU5 only (build_resmix.py '{"quality":1.0}') |
| traffic | 0.7915 | v7 | GRU5 only (old trainer) |
| wildlife | 0.7819 | v9 | GRU5 trained on runs 1-3 (gru_r123) |
| supply_chain | 0.7814 | v12 | new grey-box supply_chain_core.py, single fit (supply_chain_params.json) |
| power_grid | 0.7647 | v12 | splice: v4 mix (ET+HGB+GRU) on load+frequency, GRU5 on renewable_share |
| epidemic | 0.7459 | v13b | 0.25 gb(v2 params) + 0.25 GRU5 + 0.5 teacher-GRU5 (teachLE: 2,000-step episodes, 3 teacher fits) |
| hospital_queue | 0.6879 | v3 | 0.25 ET + 0.75 GRU (4 runs, 2 seeds) |
| market | 0.6457 | v4 | GRU5 (4 runs) |
| social_contagion | 0.5541 | v4 | 0.75 old grey-box (4-run params) + 0.25 GRU5 |
Peak mean 0.7430. Zips: uploads/v14_peak-restore_market-supply-wildlife.zip (restores the 3 systems below peak;
upload after midnight Sat->Sun, market/supply have 0 Sat slots) and uploads/v14_all10_peak_set.zip (full peak set =
the Final-tab package for Mon 12:00). DO NOT upload v13r (it would revert reservoir to 0.8016).
**Most reliable tools:** exact per-observable splices (score = plain mean over observables; confirmed to 4 decimals on
power); restores; tools/predict_public.py (LORO judge corr 0.84 with public on mixes, but physics-model deltas for
social/market mispredicted by 0.06-0.08). **What transferred:** supply grey-box (+0.084), ad late-weighting,
reservoir quality GRU, epidemic teacher recipe. **What didn't:** social v2 core, market grey-box (local +0.03..+0.13,
public -0.02..-0.05), fit ensembles when extra fits are worse, dropping run 004 for market, trees in traffic/wildlife.
**Next ideas:** reservoir: GRU on outflow/level splice tests; social/market: splice tests of the physics models per
observable (market volume gb was locally best), 50/50 averages of old+new models; hospital: physics agent was paused
by the Claude session limit before writing code (resume or restart); simulator steps (150-300/system left) need the
user to run gateway commands themselves (auto-mode classifier blocks them) — the social agent listed the most
informative continuation experiments (zero controls after t=800) in this log's Sat entries.

### v14 public results (Sun Sep 27 after midnight, slot 1 for all 10 — the full peak set was uploaded)
Every system scored exactly its peak (deterministic models, identical files): ad 0.8681, epidemic 0.7459,
hospital 0.6879, market 0.6457, power 0.7647, reservoir 0.8088, social 0.5541, supply 0.7814, traffic 0.7915,
wildlife 0.7819. **Live mean 0.7430 = all-time peak.** Slots left Sun: 2 per system.
Goal set by the user for Sun night: every system at 0.75-0.80 (gaps: social -0.20, market -0.10, hospital -0.06).

### Sun Sep 27 evening — diagnosis and v15 slot-2 candidates (candidates/v15s2/)
**Social diagnosis:** with all controls at zero the live model (v4) settles at 115/103 adopters, the v2 core at 73/63;
run 002's zero-control tail points to ~93/75. That ~40-adopter (~4 sigma) disagreement covers every recovery stretch
of every scored episode -> likely why every social model has scored 0.49-0.55. The models also disagree within 50
steps of continuing runs 003/004 (e.g. run 003 +50: live 68, v2 117). **User approved (Sun ~20:10)** spending the
last social 150 + hospital 150 + market 150 steps on continuations past the runs' ends: research/sun_cont.py
(`--probe` = 1 social step first; user runs it, the auto-mode classifier blocks gateway calls from Claude).
New tools: tools/score_cont.py (score folders on continuation steps only), GT_EXTEND=1 makes load_runs append
continuations to their base runs (proxy sigma unaffected), modeling/templates/predict_blend.py (average complete
forecasters with per-observable weights).
| System | slot-2 candidate | local evidence |
|---|---|---|
| hospital_queue | 0.75 grey-box v2h_h (handover only; paused agent's draft, 5-run fit) + 0.25 live v3 | LORO gb 0.694 / mix 0.695 vs live-analog 0.658; horizon200 mix 0.644 vs live-analog 0.632; agreement with live 0.72 |
| wildlife | live GRU on prey, grey-box (wildlife_core, 4-run fit) on both predators | LORO per-obs predators gb 0.747/0.718 vs GRU 0.689/0.686; agreement 0.91 |
| epidemic | 0.2 gb + 0.2 GRU5 + 0.2 teacher-GRU5 (v6) + 0.4 teachLE-GRU5 (live) | LORO equal 5-member mean 0.7265 vs v6 recipe 0.7205; agreement 0.975 |
| social_contagion | 50/50 blend of live v4 and v12 v2 core (zero-control level ~94/83) | hedge between two models that bracket the data; agreement 0.56 |
| market | live GRU5 on price+depth, grey-box v12 params on volume | LORO volume gb 0.850 vs GRU 0.811; agreement 0.95 |
Slot 3 tonight = restore the peak for any system that comes back worse.

### v15 public results (Sun ~20:40, slot 2; uploads/v15_hosp-gb75_wl-predgb_epi-teachmix_mk-volgb.zip)
| System | best before | v15 | delta | lesson |
|---|---|---|---|---|
| hospital_queue | 0.6879 (v3) | **0.7486** | +0.061 | grey-box v2h_h (handover only) 0.75 + live 0.25 -> NEW BEST; physics transferred |
| epidemic | 0.7459 (v13b) | 0.7448 | -0.001 | adding the v6 teacher-GRU = tie/slightly worse |
| market | 0.6457 (v4) | 0.6364 | -0.009 | exact splice: grey-box VOLUME is worse publicly by ~0.028 (per-obs) |
| wildlife | 0.7819 (v9) | 0.7299 | -0.052 | exact splice: grey-box PREDATORS worse by ~0.10 each (per-obs); LORO said +0.03-0.06 |
Hospital peak 0.7486 -> submission/hospital_queue (byte-identical to the v15 zip). Peak mean 0.7491.
Next: uploads/v15b_restore-epi-mk-wl_social-blend50.zip (slot 3 for epidemic/market/wildlife = exact v14 restores;
social slot 2 = blend50 test). Hospital keeps its last Sun slot (pure grey-box test goes Mon slot 1).


### Social fresh run 006_single150 (Sun ~20:35, user ran research/sun_fresh.py; social budget now 0)
Old run_ids now return 404 on /step (continuations impossible; the probe spent nothing). Replacement = fresh run from
reset with the max-disagreement design: seeding alone (7.65) 30, zero 30, bridge alone (0.51) 30, zero 60.
Truth: a 30 -> peak 179 at t~45 (keeps rising ~15 steps after seeding stops = onboarding backlog), then slow decay
to 110 at t=150; b 29 -> 80 by t~50 then FLAT at 78-79 for 100 steps (zero, bridge-alone, zero); bridge alone with
zero seeding has no visible effect. Out-of-sample scores on run 006 (calibrated sigma):
live v4 0.559 (a .568 b .550) | v4 grey-box part alone 0.498 (peak 160, b drifts up to 102) | v4 GRU part alone 0.234
(barely reacts to seeding) | v2 core 0.371 (a peak 142, b flat 63) | 50/50 blend 0.523 (a .432, b .613).
=> blend50 (v15b social) likely scores below live; live is the right base; b's long-run level ~78 is between models.

### Sun ~20:45 — robustness sweep of the peak set, ad_auction NaN bug, Final-tab package
- Edge tests (all-min / all-max / mid for 4,000 steps, toggling min<->max every step, int-typed inputs, 1- and 10-step
  episodes, min/max/int initials; numeric warnings treated as errors): 9/10 clean. hospital wait_time reaches 356 on
  every-step toggling = inside the observed range (run 003 max 350), clipped, fine.
- **ad_auction bug:** with bid exactly 0 (its lower bound) and budget_cap < ~10, the soft-min spend cap goes negative,
  participation = spend/(desired+1e-6) explodes, and the audience state overflows to inf/NaN within ~10 steps. It stays
  NaN for the rest of the episode, so predict falls back to the constant centre (win 0.32, spend 20.2, conv 3.14).
  Training data never had bid = 0 (min 0.012), and the reference actions (1.5/20, 5/100) don't touch it, so public
  episodes probably rarely hit it, but schedules may go anywhere inside the bounds.
- Fix: `spend = max(smin(desired, budget), 0)` in ad_auction_core.py (also in modeling/greybox/). Identical on every
  stored run (max diff 1e-6); differs only on episodes containing bid == 0 segments (39/40 validator-style episodes,
  which have 10% exact-bound segments). Edge tests clean. uploads/v16_ad-bid0-nan-guard.zip (ad only).
  Expected public: exactly 0.8681 if no public episode hits bid == 0, higher if some do. Either way it's safe for Final.
- uploads/v16_FINAL_all10_peak_set.zip = submission/ as of now (all 10 verified byte-identical to their peak uploads:
  9 from v14, hospital from v15; validated). Monday-12:00 safety net; rebuild Monday morning with tonight's winners
  (ad fix, social blend50 if it wins).
Social refits with run 006 (old core, fitnp build --calsig; in-sample 0.61-0.62 = the old structure cannot reproduce
006's shape): v16 candidates, scored on run 006 (NOT out-of-sample: each saw 006): live 0.559 | 0.75 gb(6-run) +
0.25 v4 GRU 0.579 | 0.75 gb(runs 1-4+6) + 0.25 GRU 0.585 | splice live-a + blend50-b 0.591. Refit lowers the
zero-control long-run level (run 002 continued: live 115/103 -> 101/88). History warns: social refits on more runs lost
publicly twice (v2.1, v5) -> test on Monday, not in Sunday's last slot.

### v15c public results (Sun ~21:00; slot 3 for epidemic/market/wildlife, slot 2 for social)
Restores exact: epidemic 0.7459, market 0.6457, wildlife 0.7819. **social_contagion 0.5541 -> 0.5983 (+0.044), NEW BEST**
= live v4 structure (0.75 old grey-box + 0.25 v4 GRU5) with the grey-box refit on runs 1-4 + 006 (excl. 005).
The fresh max-disagreement run (006: seeding alone / bridge alone / zero) is the first social data that moved the public
score -> targeted runs in never-measured single-control regimes are worth more than more runs of known regimes.
submission/social_contagion = v15c social (byte-identical). Peak mean **0.7535**. Slots left Sun: social 1, hospital 1,
ad/power/reservoir/supply/traffic 2, epidemic/market/wildlife 0.


### Sun ~21:05 — max-disagreement fresh runs (user ran research/run_designs.py; 150 steps each)
Designs from tools/design_search.py (random eval-like schedules from reset, pick min agreement of two competing models):
market 006_maxdis150 (interest rate alone x2; budget now 0), hospital 006_maxdis150 (elective alone / diagnostic alone;
budget 0), epidemic 005_maxdis150 (mask alone x2; 150 left), wildlife 005_maxdis150 (corridor alone / low habitat; 150 left).
Scores on the new runs (unseen by every model), calibrated sigma:
- market: live GRU5 0.580 (price 0.21) | GRU10 same recipe 0.586 | grey-box alone 0.761 (price 0.645). Truth: rate
  alone drops price 104 -> 78 and it does NOT recover in 40 recovery steps (after rate+tax pulses it did) -> tax likely
  suppresses the trend-following investors; the GRU never saw rate without tax.
- hospital: live (0.75 gb + 0.25 v3) 0.617 | gb alone 0.545 | old v3 0.393 -> keep the mix; drop the gb-only test.
- epidemic: gb alone 0.758 | live mix 0.513 | v15 teacher mix 0.500 | GRU5 0.412 | teachLE 0.472.
- wildlife: v15 predator splice 0.714 | live 0.672 | gb alone 0.642 -- but that splice LOST 0.052 publicly tonight.
=> designed runs over-reward physics models (short, from reset, chosen where models differ): do NOT use them to pick
models. What transferred for social was using the new run as TRAINING data inside the live structure.
Refits (same structure as live, new run added to training; run 005 kept out as a holdout where it exists):
- market GRU10, v4 recipe, runs 1-4 + 006: on holdout run 005 **0.820 vs live 0.619** (price 0.703 vs 0.292; GRU10
  without the new run 0.654). run 005's first segment is nearly rate-only. -> uploads/v17m_market-gru10-with-run006.zip
  (Monday slot 1; market has 0 Sun slots).
- hospital gb v2h_h refit on 6 runs (in 0.75 gb + 0.25 v3): run 006 0.634 vs 0.617 (in-sample), run 005 tie; agreement
  with live 0.91 -> uploads/v17h_hospital-gb-refit-run006.zip (Sun slot 3).
- running: epidemic gb refit runs 1-3+005, wildlife GRU r1235 (batched trainer).
- epidemic gb refit on runs 1-3 + 005 (fitnp, proxy sigma like v2): params stay close to v2 (beta 1.28->1.35, gamma
  0.41->0.45; the Thu 4-run refit had jumped to 2.10/0.99 and lost) -> the mask-alone run is consistent with v2 physics.
  Live structure with only the gb params swapped: agreement 0.99, run 004 0.834 -> 0.839 (candidates/v17_epi_gb1235).
  Retraining both GRU members with run 005 (v4 recipe GRU5 + teachLE recipe; gru_teach.py --norm pins the live bundle's
  center/scale so the seeds can replace members).
- wildlife GRU r1235 (batched trainer, runs 1-3 + 005): holdout run 004 0.541 vs live 0.540 (tie); agreement 0.90-0.93
  -> low-priority Monday test (candidates/v17_wl_r1235).
- epidemic full refresh (candidates/v17_epi_all5): live structure 0.25 gb + 0.25 GRU5 + 0.5 teachLE with gb = runs 1-3+005
  fit, GRU5 (v4 recipe) and teachLE (same teachers, fine-tuned on runs 1-5) retrained with run 005. Agreement with live
  0.93; run 004 0.839 vs 0.834; run 005 (now in-sample) 0.922 vs 0.513. No clean holdout left for epidemic.
- **Monday slot-1 package:** uploads/v18_MON-slot1_market-gru10-run006_epi-refresh-run005.zip (market + epidemic).

### v16s / v17h public results (Sun ~21:40, last Sun slot for social and hospital)
| System | best | tonight | delta | lesson |
|---|---|---|---|---|
| social_contagion | 0.5983 (v15c) | 0.5922 | -0.006 | GRU part retrained with run 006 = worse (holdout run 005 had said 0.402 vs 0.411) |
| hospital_queue | 0.7486 (v15) | 0.7400 | -0.009 | gb refit with run 006 = worse (run 005 had said 0.742 vs 0.747) |
Lesson: a new run as training data is not automatically good (social gb +0.044, social GRU -0.006, hospital gb -0.009);
the holdout-run direction was right all three times -> trust candidates only with a clean holdout gain (market: +0.20).
Sunday standing ends with social 0.5922 / hospital 0.7400; peaks unchanged (submission/, mean 0.7535).
**Monday slot-1 package** (replaces the earlier 2-system zip): uploads/v18_MON-slot1_market-epi-tests_social-hosp-restore.zip
= market GRU10 with run 006 (test), epidemic refresh with run 005 (test, no clean holdout), social + hospital exact restores.

### Social deep-dive (Sun ~21:30-22:00): what goes wrong, what ad_auction teaches
**Why ad transfers (0.868):** every hidden state relaxes to a control-set level with a finite time constant (audience
recovers to 1, pipeline drains, rival pressure is an EMA), it starts from the fixed reference state, and it was fitted
with the startup down-weighted. Nothing drifts over 4,000 steps.
**What the social data say (runs 001-006):** (1) 25-35% initial dip in ~20 steps; (2) seeding fills an onboarding queue
that keeps delivering ~15 steps after seeding stops; (3) saturation ~240/150 at full pulse (shared workforce);
(4) an incentive cut crashes members recruited under it within ~20 steps even at max seeding (run 005: 197 -> 90);
(5) stopping seeding with incentive kept = slow decay (tau ~50-80); (6) zero controls -> ~90/77; (7) bridge alone = nothing.
**Live model (old core + GRU) diagnosis:** in-sample 0.74 on zero-control steps but ~0.60 on any seeding/bridge regime;
holdout run 005 0.411 with +18/+11 bias (misses the incentive-cut crash). Its GRU never saw seeding alone.
6-fold LORO of the grey-box parts (calibrated sigma): old core 0.472 | v2 core 0.550 | new v3 "ad-style" core 0.424
(v3 = organic members relaxing to a fitted level + seeded/promised members; cannot fit run 006's fast ramp; parked).
**Fix = v2 core + ad's no-drift rule:** v2's cross-community relationship memory fitted at rel_tau ~970 steps (nearly
permanent -> piles up over 4,000-step episodes). Holding rel_tau = 150: LORO 0.555 (free 0.550), run 005 0.661 (free
0.585), run 002 0.700 (0.645); 3 fit seeds give 005 = 0.661/0.660/0.632 (stable). Zero-control level 89/81 (data ~90/77;
v12 v2 had 73/63, live ~100/89); returns to it within ~1,000 steps after pulses. Blending with the live model hurts
(005: blend 0.486). **Candidate v18_soc_v2rt150** = v2 core alone, rel_tau 150, fitted on runs 1-4 + 006:
holdout run 005 **0.661 vs live 0.411**; run 006 0.769 vs 0.585 (in-sample for both).
Monday slot-1 package now uploads/v18b_MON-slot1_market-epi-social-tests_hosp-restore.zip
(market GRU10+006, epidemic refresh, social v2rt150 = tests; hospital = exact restore). Social restore if it loses = slot 3.

### Social structure search, Sun night -> Mon ~01:30 (local only, 0 simulator steps)
**Upload candidate: uploads/v19c_social-v8-nocr-ens6.zip** (social only; candidates/v19c_soc_v8_nocr_ens6), or the
combined Monday slot-1 zip **uploads/v18c_MON-slot1_market-epi-tests_social-v19c_hosp-restore.zip** = v18b with its social
test swapped for v19c (epidemic/market/hospital byte-identical to v18b). Both validated (social 24 s / 40 x 4,000).
v19c = new v8 grey-box core, mean of 6 fits: population pools fixed Na=350 Nb=270, only broken-promise leavers become
"disappointed", credibility OFF (active history = relationships + incentive expectations, "2 of 3").
**6-fold LORO 0.616 vs 0.555 for v18 (v2rt150)**; folds 001-006: .646 .702 .579 .567 .723 .480 vs v18
.664 .700 .539 .378 .661 .386 (better on 5/6; **run-005 holdout .723 vs .661**, the check that was right 3/3 on Sunday).
Long run (8 eval-like 4,000-step schedules): level 115/87 (v18 112/84, live 110/82), pure drift 0.1 (same 1,000-step
block x4), max 219/151, finite. Agreement with v18 0.671. Target 0.8 NOT reached: best LORO 0.62, best in-sample 0.74.
Runner-up kept in candidates/v19b_soc_v8_cr150_ens6 (credibility recovery fixed 150 steps: LORO 0.610, 005 .698).
Tools: experiments/soc4.py (parallel multi-start fit + 6-fold LORO, per-fold warm starts, --late/--runeq, saves every
start), soc_start_ens.py (top-k start ensembles), soc_blend_loro.py, soc_cma.py (CMA-ES on the metric), soc_pairs.py
(pairwise run compatibility), soc_compare.py (real predict.py on runs + 4,000-step schedules + pure-drift test),
build_soc.py (candidate folder from core + params), soc_sweep.sh.
**Diagnosis:** v2 is structure-limited, not optimizer-limited: joint in-sample 0.707 (11 LS starts), 0.717 (11 CMA-ES
runs from random points), while single runs fit 0.85-0.91. Pair matrix: run 003 conflicts with every other run (fits only
0.757 alone); 004+006 are compatible (0.887 jointly). Data facts: ~2.6%/step initial decline in every run whatever the
controls; Erlang-like 3-stage onboarding onset (run 006); backlog delivers 7-12 steps after seeding stops; after an
incentive crash, recruitment per unit of seeding stays 0.3-0.5x for ~100 steps while zero-control regrowth is unchanged.
| core | change | in-sample | LORO (best start) |
|---|---|---|---|
| v2 rt150 (v18) | - | 0.707 | 0.555 |
| v4 / v5 | + credibility, expectations, free rel_tau / + 3-stage onboarding pipeline | 0.710 / 0.714 | - |
| v6 | + shared workforce: onboarding and member support served pro rata, unsupported members churn (cs) | 0.742 | 0.545 |
| v7 | + bridge introductions (unused by fits) | 0.713 | 0.558 |
| v8 | + only a share dfrac of ordinary churners enters the disappointed pool | 0.743 | 0.568 |
| v8, Na=350 Nb=270 fixed | pools from the zero-control logistic (K~100/76) | 0.715 | 0.586 |
| v8, N fixed, dfrac=0 | 4-start ensemble 0.611 but credibility memory ~1,000 steps -> drift -1.5/2,000 steps | 0.715 | 0.602 |
| v8, N fixed, dfrac=0, cr_tau=150 | 6-start ensemble 0.610, drift 0.1 -> v19b (runner-up) | 0.723 | 0.580 |
| **v8, N fixed, dfrac=0, credibility off** | **6-start ensemble 0.616, drift 0.1 -> v19c** | 0.726 | 0.623 |
| v8 cr150 + startup x0.1 (late30) | ad_auction trick does NOT transfer (the dip pins churn) | 0.717 | 0.525 |
| v8 cr150 + runs weighted equally (runeq) | worse | - | 0.567 |
| v10 (credibility on outreach only), N 300/350/450 | best 005 holdout (.727) but fold 004 collapses (.16-.21): a stall under sustained max seeding | 0.728-0.736 | 0.51-0.55 |
v6 ablations (in-sample / LORO): no relationships 0.689/0.529 (most important history), no expectations 0.725/0.553,
no credibility 0.741/0.545, f0=0 0.738/0.522, 1-stage pipeline 0.734/0.546. Blends with v18 lower LORO (0.600).
Lessons: physically fixed pool sizes and averaging over poorly identified parameters (support-squeeze cs 0-0.5 fits
equally well) are what generalize; the best-training-objective start can be pathological out of sample (v10 fold 004).
Neighborhood check of the v19c recipe (6-start ensembles, LORO): pools 300/230 0.609, **350/270 0.616 (v19c)**, 400/310 0.582
(fold 004 .435); expectations off 0.565 (fold 004 .379) -> expectations is an active mechanism; v19c stays the candidate.

### v18c public results (Mon ~10:15, slot 1 for epidemic/hospital/market/social; uploads/v18c_MON-slot1_market-epi-tests_social-v19c_hosp-restore.zip)
| System | best before | v18c | delta | lesson |
|---|---|---|---|---|
| social_contagion | 0.5983 (v15c) | **0.6189** | **+0.021** | v19c (v8 core, fixed pools, credibility off, 6-fit ensemble) -> NEW BEST; LORO said 0.616 vs v18 0.555, run-005 holdout .723 |
| epidemic | 0.7459 (v13b) | **0.7485** | +0.003 | refresh with run 005 (gb 1235 + both GRUs retrained) -> NEW BEST |
| hospital_queue | 0.7486 (v15) | 0.7486 | 0 | exact restore |
| market | 0.6457 (v4) | 0.6116 | -0.034 | GRU10 with run 006 LOST although holdout run 005 said 0.820 vs 0.619 -> the holdout check failed for market |
Social holdout direction right again (4/4 for social+hospital); market is the counter-example: a designed run's regime
(rate alone) dominated the holdout gain but not the public mix. submission/social_contagion and submission/epidemic
replaced by the v18c versions (byte-identical to the scored upload). **Peak mean 0.7558** (live today 0.7524 until the
market restore scores).
**Next uploads:** now (public): uploads/v20_market-restore-v4.zip (market slot 2; byte-identical to v4/v14 market).
From 12:00 (Final tab): **uploads/v20_FINAL_all10_peak_set.zip** = submission/ (all 10 validated; 6 untouched systems
byte-identical to v16_FINAL; social/epidemic/hospital = v18c; market = v4). Slots after both: market 0, social/epi/hosp 1,
others 2 -> one public social test left today.

### Social round 2 (Mon ~11:00, local only) — nothing beats v19c; keep it, don't spend the social slot on these
Noise level: the v19c recipe rerun with 11 starts gives top-k ensembles 0.602-0.610 (v19c's 6-start set: 0.616) ->
recipe LORO ~0.61 +- 0.01, matching public 0.6189.
| variant (all: pools 350/270, dfrac 0, credibility off) | ens6 LORO | folds 001-006 |
|---|---|---|
| v19c (v8) | 0.616 | .646 .702 .579 .567 .723 .480 |
| v11: separate incentive response for outreach vs word of mouth (warm / cold) | 0.592 / 0.562 | 006 drops to .38-.42 |
| v9: promised members' base churn x(1+cpx), fit cpx 0.19 | 0.614 | .637 .689 .521 .607 .728 .501 (004/006 up, 003 down) |
| blends of v19c / v9 / v19b | 0.615-0.617 | within noise |
Weak folds 004/006 (fresh-start sustained seeding) under-predict a by 15-19; bigger pools do not fix it (N400 fold 004
.435). Probably needs data the budget no longer allows (social steps = 0).
| v12: local outreach = seeding * (1-bridge)^bk, fit bk 2.1 | 0.585 | in-sample 0.742 (006 .848!) but held-out 005 .578, 006 still .481 -> not identified without 006 |
Best blend (v19c/v12/v9 = .25/.25/.5) 0.618 = noise. **Social stays v19c (public 0.6189).** Hint for any future social
data: a strongly nonlinear bridge penalty on local recruitment (bk ~2) explains run 006 in-sample.

### Market, Mon ~10:40-11:40 — seed luck, anchored fine-tune, gated candidate (local only, 0 simulator steps)
**Seed luck is as big as every effect we tested.** v3 (0.6101) = v4 seeds 0-1 exactly; v4 (0.6457) = seeds 0-4, same
recipe and data -> 3 extra seeds = +0.036 publicly. GRU5 (seeds 0-4) vs GRU5 (seeds 5-9) agree only 0.73 on price over
4,000-step eval-like schedules. So v18c's -0.034 (GRU10+006) mixes the data effect with a full seed re-draw.
Seed pool: 42 v4-recipe seeds (runs 1-4, v4 center/scale; modeling/gru_models/extra/market_v4_s*.joblib). On unseen runs
005/006 (calibrated sigma) random k-seed means: k=1 .580, 2 .591, 5 .607, 10 .610, 20 .615, 30 .616 (saturates ~20);
v4's own 5 = .600, GRU42 = .616. GRU42 vs v4: no systematic shift, agreement .75-.86 per regime.
**Bank of the 10 scored market uploads** (experiments/mk_bank.py, same 24 eval-like episodes): every upload that moved away
from v4 lost 0.03-0.05, in both directions (v3 higher price after rate pulses; v9/v12/v13b/v18c 5-10 lower in rate-only
regimes, plus seed-noise-level changes 0.6-0.7 agreement everywhere else).
**Where v4 fails:** rate on with tax ~0 (runs 005/006, from reset): truth falls ~0.42/step (104 -> 79 in 60 steps), v4 ~0.15
(and first rises to 107); after rate-only the truth stays low (no recovery in 40 steps; flat under tax after a crash).
Tax slows the fall (004 rate+tax from reset 0.07/step, 003 half tax 0.22/step). v4's in-sample fits of runs 1-4 are
near-perfect (0.94-0.95). Zero-control long-run price: GRUs ~95 (supported by runs 001/003), market gb ~91.
**Anchored fine-tune** (modeling/gru_ft.py): start from each v4 seed, 300 epochs lr 1e-3, real runs incl. 005/006 (x3 weight)
+ lam x smooth-L1 to the seed's OWN original forecasts on 8 synthetic 1,200-step eval-like schedules with every rate-only
step removed (keeps v4 behaviour everywhere else). Holdouts (5-seed mean, calibrated):
| set | runs | 005 | 006 | runs 1-4 | agreement with v4 (price): both / zero<-both / tax |
|---|---|---|---|---|---|
| v4 | 1-4 | .619 (price .29) | .580 (.21) | .940-.950 | 1 |
| ft6 lam 1 | 1-4+006 | **.758* (.68)** | .882 | .936-.945 | .91 / .94 / .84 |
| ft5 lam 1 | 1-4+005 | .875 | **.751* (.66)** | .935-.943 | .90 / .94 / .84 |
| ft6n lam 0 | 1-4+006 | .756* | .899 | .933-.945 | .74 / .80 / .75 |
| ft6L3 / ft5L3 lam 3 | | .746* / .818 | .847 / .724* | .934-.945 | .93 / .96 / .85 |
| ft56 lam 1 | 1-6 | .862 | .891 | .930-.939 | .89 / .93 / .82 |
(* = held out.) Each rate-only run predicts the other (ft6 tracks 005's fall to 78.6 vs true 79.0 at t=60; v4 94.4).
The anchor keeps the holdout gain and halves the drift elsewhere.
**Candidate v21 (uploads/v21_market-gate-ft56.zip, candidates/v21_mk_gate_ft56):** v4 GRU5 exactly until the first rate-only
step (rate > 20% of max while tax < 20% of max), then the same 5 seeds after the anchored fine-tune on runs 1-6 (ft56).
Byte-identical to v4 on runs 001/002/004 and on every episode without a rate-only step (all recovery-spacing-style
episodes); differs in rate-only (-5.4 price) and after it (-3.2), and in tax segments that follow a rate-only one.
Validated (11 s / 40 x 4,000). This is a clean public test of "do 005/006's rate-only dynamics hold in the scored
episodes?" without the seed re-draw that confounded v18c. Expected if they hold: +0.01..+0.03; if not, -0.01..-0.03.
Backup test: uploads/v21b_market-gru42.zip (42 v4-recipe seeds, runs 1-4) = "was v4 lucky?"; sign unclear.
Also built (not packaged): candidates/v21_mk_ft56 (no gate, lam 1), v21_mk_ft56L3 (no gate, lam 3).
Plan (market has 0 slots left Mon): Tue slot 1 = v21 gate. Win -> keep it for the Final (Tue slot 3 / Wed). Loss ->
v4 stays; the rate-only transfer fails, so try v21b or nothing.

### Social round 3 (Mon ~11:45): ideas borrowed from the systems that work
- power_grid's per-observable splice (exact: public = mean of per-observable scores): **v19d = adopters_a from v19c,
  adopters_b from the v9 ensemble** (promised members' base churn x1.15-1.19). LORO 0.629 vs v19c 0.616; v9's b beats
  v19c's b on 5/6 folds (+.011 +.003 -.054 +.078 +.086 +.031). Best of 7x7 splices, so some selection bias; the b gain
  is broad. Built with modeling/templates/predict_blend.py (two complete sub-forecasters + blend.json); validated 88 s /
  40 x 4,000; agreement with v19c 0.88 (a identical); no drift. **uploads/v19d_social-splice-a-v19c_b-v9.zip** = next
  social test (expected public ~ +0.005..+0.013 if the b gain transfers; restore = v19c = submission/social_contagion).
- hospital's FIFO waiting bins with patience: core v13 (consideration stage -> 16 FIFO bins, oldest served first,
  patience tau_p). Warm start: in-sample 0.721, LORO ens6 0.603 (fit: onb 1.0, tau_p 9.5, consideration ~5.5 steps) ->
  no gain over v19c; cold start crashed (NaN in one start). Per-observable blend grid: the hard splice v19d is optimal
  (a = 100% v19c, b = 100% v9). Weakest now: adopters_a on held-out 004/006 (0.44 each).

### v21 public result (Mon ~11:50, market slot 2; uploads/v21_market-gate-ft56.zip) — user uploaded it instead of the restore
| System | best | v21 | delta | lesson |
|---|---|---|---|---|
| market | 0.6457 (v4) | 0.6318 | -0.014 | gated anchored fine-tune LOST |
v21 = v4 exactly on every episode without a rate-only step, so the whole -0.014 comes from steps after the first rate-only
step (~30% of steps with the synthetic generator -> ~-0.12 on price per affected step). **The rate-only dynamics of the
from-reset runs 005/006 (fast ~0.4/step fall, no recovery) do not hold in the scored episodes**; v4's slower response is
closer there. Likely history dependence: in scored episodes rate-only segments come after recovery/tax/pulse segments
(e.g. after tax the fall is probably slow, like 004's pulse from reset), while 005/006 start rate-only from reset.
This also splits v18c's -0.034 roughly into ~-0.014 rate-only knowledge + ~-0.02 seed re-draw. Market uploads that moved
away from v4: 0/11 wins. Runs 005/006 are now known-misleading for market training AND judging.
Public market today = 0.6318 until a restore. submission/market = v4 (unchanged; byte-identical to uploads/v20_market-restore-v4.zip).
Tue market probes (built, validated, NOT uploaded): uploads/v21b_market-gru42.zip (42 v4-recipe seeds; tests "was v4's seed
draw lucky?") and uploads/v22b_market-gru3-seeds234.zip (v4's seeds 2-4 only; v3 = seeds 0-1 lost 0.036, so maybe 0-1 are
the weak ones). Post-rate-only price vs v4 across scored models: v3 +3.1 (0.6101), v4 0 (0.6457), v21 -3.2 (0.6318) -> v4
sits near the best level on that axis; gru42 is +0.0 there, gru3 -2.1. Both are low-confidence probes (~50/50 or worse).
Revert plan (user, Mon ~11:55): public market = uploads/v20_market-restore-v4.zip (market's last Mon slot); Final tab
Mon = uploads/v20b_FINAL_9sys_no-market.zip; **market MUST go to the Final tab Tue** (v4 = v20 restore zip) - a missing
system scores 0.
- Community-a pool alone (b fixed 270), v19c recipe, ens6 LORO: Na 400 0.588 (in-sample 0.748, best of the family:
  004 .763, 005 .807, 006 .792), Na 450 0.555; v9 with Na 450 0.541 -> Na 350 stays. In-sample gains keep failing
  to generalize; public followed LORO for v19c (0.616 -> 0.619).
- LORO re-scored on eval-like steps only (controls at 0 or 70-100% of the pulse, like scored episodes): same ranking.
  v18 0.541 | v19c 0.614 (a .604, b .625) | v9 0.610 (b .654) | v19b 0.612 | v13 0.603 | v11 0.600 | Na400 0.589 |
  v12 0.585 -> v19d splice ~0.629 on either measure. v19d remains the social test.
- epidemic's teacher-GRU recipe with v19c as teacher (per fold: pretrained on 24 x 1,500-step rollouts of that fold's own
  top-3 v19c fits, fine-tuned on the other 5 runs, 3 seeds; experiments/soc_teach_eval.py): GRU alone LORO 0.491; mix
  with v19c at GRU weight 0.25 / 0.5 / 0.75 -> 0.596 / 0.564 / 0.530 (v19c alone 0.616). Helps 001/002 (+.04-.05 at 0.25),
  hurts 003-006 -> no. (Full-data seeds exist: modeling/gru_models/social_contagion_tv19c_fall_s*.joblib, unused.)
**Round summary:** borrowed ideas tried = per-observable splice (power: WIN locally, v19d), FIFO + patience (hospital:
no), teacher-GRU (epidemic: no), startup down-weighting (ad: no), pool/mechanism selection (hospital: done in v19c).
Best local social = v19d 0.629; next information comes from its public score.

### Mon ~13:00-16:15 — ad_auction + reservoir optimization (two sub-agents, local only, 0 simulator steps)
Predictions recorded BEFORE any public score. Details: docs/ad_auction/opt_mon.md, docs/reservoir/opt_mon.md.
**reservoir -> uploads/v23r_res-physRD.zip** (candidates/v23r_res_physRD; validated 9 s / 40 x 4,000; quality GRU5 byte-identical
to the peak). The peak's outflow "fouling" is really a level-dependent release cap (~4.6 + 0.39*sqrt(level), same in runs
001-003); the peak drains level to 0 in long pulses (clip 186) while the truth settles ~260-320. Also: spill at 941 (observed
mean in all 4 runs), inflow falls ~0.054 per 100 level, slow inflow term (depth vs release history not identified -> physRD
averages both). LORO per obs level/inflow/outflow/quality: peak-like .860/.899/.881/.685 = 0.831 | physRD .959/.946/.961/.685
= **0.888** (4/4 folds up). Agreement with peak 0.934, long runs finite, no drift. Judge 0.862-0.875; agent's estimate ~0.85
(0.83-0.87). If it wins: slot 2 = uploads/v23r_res-capLiC.zip (same core without the slow term, LORO 0.877). Lose -> keep 0.8088.
No-gain: GRU on level/outflow (.72/.74), more quality seeds, GRU with physics inputs, fouling state, startup down-weighting.
Optional sim design (150 steps, worth <= +0.005): experiments/designs/reservoir.json.
**ad_auction -> uploads/v23a_ad-seg3ens-b75.zip** (candidates/v23a_ad_seg3ens_b75; validated 15 s / 40 x 4,000) = 0.75 x new
core experiments/ad_core_seg3.py (nested audience segments along targeting breadth, per-segment fatigue + commitment/cooldown
pools, "unprepared" audience primed by won exposure ~35 steps; rival mechanism now active; mean of 2 fits from different basins)
+ 0.25 x the peak (with NaN guard). LORO 0.8695 vs peak 0.8323 (4/4 folds: .900/.903/.812/.958 vs .850/.849/.784/.927; per obs
win/spend/conv .898/.861/.849 vs .886/.809/.803); h200 0.8885 (eval-like steps .906 vs .877); jittered refits agree 0.996,
cold start same gain. Agreement with peak 0.915. Judge ~0.892; agent's estimate 0.88 +- 0.03. Main risk: bid-alone pulses with
budget 20 (cap binds): new win 0.34 vs peak 0.45, no run covers it. Slot 2: A >= 0.871 -> uploads/v23a_ad-seg3ens.zip (pure,
judge 0.891); A < 0.868 -> uploads/v23a_ad-guard.zip (= v16 file-for-file, exact 0.8681 + NaN guard). late100 is the local
optimum of startup weightings (ramps/exp/75/150 all worse).
**NaN guard is missing from submission/ad_auction and both Final zips (v20_FINAL, v20b_FINAL)** -> the Final ad entry must be
rebuilt from a guarded folder (v23a winner or v23a_ad-guard).
Optional sim design (150 steps, bid-alone regime, agreement 0.74): experiments/designs/ad_auction.json.

### v23 public results (Mon ~16:30; ad slot 2, reservoir slot 2; uploads/v23a_ad-seg3ens-b75.zip + uploads/v23r_res-physRD.zip)
| System | best before | v23 | delta | predicted (recorded before) | lesson |
|---|---|---|---|---|---|
| ad_auction | 0.8681 (v12) | **0.8939** | **+0.026** | judge 0.892, agent 0.88 +- 0.03 | seg3 core (segments + priming + rival) 0.75 + peak 0.25 -> NEW BEST; LORO +0.037 -> public +0.026 |
| reservoir | 0.8088 (v13b) | **0.8423** | **+0.034** | judge 0.862-0.875, agent ~0.85 | level-dependent release cap etc. -> NEW BEST; LORO +0.057 -> public +0.034 |
Both physics fixes transferred at ~60-70% of the local LORO gain (mechanisms seen directly in the data).
Slots left Mon: ad 1, reservoir 1. Final tab still holds v20b (old ad without the NaN guard, old reservoir).
Promoted by the user (Mon ~16:45): submission/ad_auction = v23a_ad_seg3ens_b75, submission/reservoir = v23r_res_physRD
(byte-identical to the scored zips; previous versions moved to candidates/_prev_sub_ad_v12 and _prev_sub_res_v13b).
**Final-tab package: uploads/v24_FINAL_all10_peak_set.zip** = submission/ (all 10 incl. market v4; social v19c). Identical to
v20_FINAL except ad_auction and reservoir; all 10 validated from the zip (40 x 4,000). Peak mean 0.7558 -> **0.7617**.

### v19d public result (Mon evening, social slot 2; uploads/v19d_social-splice-a-v19c_b-v9.zip) + Tue Final package
| System | best before | v19d | delta | predicted (recorded before) | lesson |
|---|---|---|---|---|---|
| social_contagion | 0.6189 (v19c) | **0.6383** | **+0.019** | ~0.627 (0.619-0.632); LORO 0.629 vs 0.616 | per-observable splice (a = v19c, b = v9 ensemble) -> NEW BEST; transferred > 100% of the LORO gain |
Also Mon evening: market restore uploaded (public 0.6457 = v4 again). Public Tue before uploads: ad 0.8939, epi 0.7485,
hosp 0.7486, market 0.6457, power 0.7647, reservoir 0.8423, social 0.6383, supply 0.7814, traffic 0.7915, wildlife 0.7819
= **0.7636 (all-time peak)**. submission/social_contagion = v19d (byte-identical to the scored zip); commit also records
the Mon 16:45 ad/reservoir promotion (byte-identical to v23a_ad-seg3ens-b75 / v23r_res-physRD).
**Final-tab package: uploads/v25_FINAL_all10_peak_set.zip** = submission/ = v24 with social v19d (only social differs;
all 10 validated 40 x 4,000). Upload to the Final tab first thing Tue (Final had no market).

### Social round 4 (Tue Sep 29, local only, 0 simulator steps) — the objective was wrong, not just the structure
**Framing change.** LORO scores our research runs, which are 150-800 steps and mostly transient. The scored
episodes are 4,000 steps built by `eval_like`, and measuring 40 x 4,000 of them gives a very different mixture:

| regime (controls above 20% of bound) | scored episodes | our 6 runs | importance weight |
|---|---|---|---|
| none (the all-zero reference recovery) | 48.9% | 28.0% | 1.75 |
| seeding alone | 8.9% | 1.5% | 5.93 |
| incentive alone | 10.1% | 5.0% | 2.02 |
| bridge alone | 7.4% | 6.2% | 1.20 |
| all three | 16.0% | 30.4% | 0.53 |
| bridge+seeding | 3.3% | 16.2% | 0.20 |

56% of scored steps are >= 50 steps after the last control change and 49% sit at the all-zero recovery action,
so **the equilibrium map is most of the public score** while a plain least-squares fit optimises the joint-pulse
transients. Two directly measured fixed points exist: run 004 holds 241.4/147.1 for 100 steps at (9, 2, 0.3),
and run 006 holds adopters_b at 78.43 +- 0.40 for 90 steps at (0, 0, 0) with adopters_a decaying to 98.8 (tau 49).
**The live model scores 0.545 on those two points** (zero-control -2.8/+5.4, pulse -10.5/+14.9, and b creeps from
152 at t=200 to 162 by t=1000) - that is the cap on its public score, not its transient fit.

New tools: `soc4.py --eq W` (steady-state pseudo-runs, one per measured fixed point, each carrying the weight of
one average run x W; a spec read off a held-out run is dropped so LORO stays honest), `soc4.py --iw` (importance
weighting to EVAL_MIX above), `soc4.py --ssw age,w`, `soc_eqcheck.py` (fixed points + 3,000-step drift vs the
measured facts, one EQ SCORE), `soc_iwloro.py` (LORO, IW-LORO, zero-control and pulse subsets), `soc_vary.py`
(which single parameter, varied per run, would reconcile the runs), `soc_search.py` / `soc_blend_fwd.py`
(exhaustive / greedy per-observable blend search), `build_soc_splice.py` (candidate folder from two ensembles).

**Diagnosis of the structure limit.** v8 fits each run ALONE at 0.858/0.855/0.861/0.938/0.875/0.949 (mean 0.889)
but jointly at 0.726. `soc_vary.py` re-optimised every parameter per run with the rest frozen: the best single
parameter buys +0.015 of that 0.16 gap (ex_tau, cs, wom_a, rec ~ +0.010-0.015 each). So no knob reconciles the
runs - it needs structure, and the per-run fits differ in many parameters at once (different basins).

| core / fit | in-sample | LORO | IW-LORO | EQ | note |
|---|---|---|---|---|---|
| v19c = v8 sN ens6 (live a-side) | 0.726 | 0.616 | 0.636 | 0.545 | baseline |
| v9 ens6 (live b-side) | - | 0.614 | 0.626 | 0.525 | v19d splice = 0.629 LORO, public 0.6383 |
| **v14** = v8 + the brief's three audiences (relationship-led / incentive-led / deliberative, each with its own pool, onboarding speed and churn), pools free | **0.789** | 0.547 | - | - | best joint in-sample ever for social (prev 0.743); Na ran to 1654 -> overfit |
| v14, pools fixed 350/270, sdslow 1 | 0.756 | 0.586 | - | - | |
| v14, + iaR 0, rR 0.15 (v14_sNs) | 0.744 | **0.637** | 0.644 | - | fold 006 .719 vs v19c .480; zero-control subset 0.725 vs 0.634 |
| v15 = v8 + saturating outreach reach = s/(1+s/shalf), free bridge trade-off | 0.738 | 0.568 | **0.650** | - | best fold 003 (.619) and best IW-LORO of the unanchored cores |
| v16 = v9 + separate lapsed (fast) and disappointed (slow) pools | 0.712 | 0.589 | 0.625 | - | no gain; the brief already implies ordinary leavers return at once |
| v8, pools scanned Na 350-380 x Nb 235-270 | 0.72-0.73 | 0.583-0.614 | - | - | no pool beats 350/270 on LORO |
| v8 + steady-state weighting (--ssw 40,3) | 0.719 | 0.587 | - | - | no |
| **v8 + equilibrium anchors (--eq 1), 6-fit ensemble** | 0.725 | **0.633** | **0.645** | **0.666** | beats the live splice on all three judges as a single model |

v14's free fit is informative even though it overfits: it wants a DIFFERENT audience mix per community
("audiences mix differently" in the brief) and incentive-led members churning ~4x faster than relationship-led
(independent support for v9's cpx). Each new mechanism wins a different fold - v15 fold 003, v8-pools fold 004,
v14 fold 006 - and an exhaustive per-observable blend search over 8 candidates reaches only 0.638 LORO, so
blending the unanchored cores is not the answer.

**The equilibria and the transients genuinely conflict under this structure.** Re-fitting 15 of v8's parameters
to hit both measured fixed points exactly is possible (99.0/78.4 and 241.4/147.1 reached to 0.1) but drops the
run fit from 0.726 to 0.54, and no (Na, Nb) removes the tension. So `--eq` buys equilibrium accuracy at a price
in transient accuracy, and the right trade-off is set by the step mixture above, not by LORO.

### Market round 4 (Tue, local only, 0 simulator steps) — diagnosis, 3 new cores, and why 0.75 is out of reach
Full write-up: **docs/market/opt_tue.md**. New tooling: experiments/mk_lab.py (ad_auction's fit recipe + `s14` judge =
fit runs 001-004 only, so 005/006 are structural holdouts), mk_core_long.py (long-run sanity), mk_anchor.py (v4's own
forecasts as anchor pseudo-data), mk_splice.py (per-observable blends into v4), mk_bank_runs.py (the 11 scored uploads
scored on our runs). New cores: modeling/greybox/market_core_p1/p2/p3.py.
- **The gap is all price.** Price noise is measurement noise (lag-1 autocorr of diffs -0.479, std 0.32 = 0.12 sigma),
  so a perfect model scores ~0.91 on price. v4 scores price 0.90 in-sample but **0.29 / 0.21** on the fresh-reset runs
  005/006; public 0.6457 decomposes as roughly price 0.35, volume 0.82, depth 0.77 (the v15 volume-only splice, -0.0093
  public = -0.028 on volume, pins volume near 0.8). Price carries ~0.55 of recoverable score, volume+depth ~0.1 each.
- **All 11 scored uploads share one large error.** Pairwise on 24 x 4,000-step episodes they agree 0.756 (0.32 sigma
  apart) while averaging 0.613 publicly (0.63 sigma from truth): the truth is twice as far from the family as the
  family is wide. Across-bank spread: price 1.09 sigma, depth 0.26, volume 0.09.
- **No local statistic ranks market models like the board.** Spearman vs public (n=10): all six runs +0.53, eval-like
  steps +0.59, runs 005+006 **-0.09**, 005+006 price **-0.11**. Calibration `public = 0.303*eval + 0.348`, residual sd
  0.0176. **A locally perfect model (eval = 1.0) predicts public 0.65; 0.75 would need eval = 1.33.** The 0.75-0.80
  target is not reachable for market from the data we have - the scored episodes charge us for behaviour our <=800-step
  runs do not contain.
- **Three new cores** built from mechanisms read off the data (order pipeline lag of 10-20 steps; finite replenishing
  working cash - first pulse after a reset moves price 24-27, later pulses 4-6; the tax leaking cash out of the opening
  burst, which is why 004's 200-step pulse moves price only -14; an adaptive fundamental that the tax stops repricing,
  which is why 006 never recovers). s14 holdout price: v12 core 0.622, p2 0.478, p3 0.471, v4 0.251. p1 diverged
  (gm > 1 self-amplifies the trend term; price -> -100 on 006) - fixed by bounding gm <= 0.9 in p2/p3.
- **The trade-off is structural, and it points at v4.** Blending p3's price into v4 raises the 005/006 holdout
  monotonically (price 0.251 -> 0.471) and lowers the eval-like statistic monotonically (0.889 -> 0.869). Eval-like is
  the statistic that tracks the board; 005/006 is the one that does not. Every blend weight predicts a worse public
  score, so nothing here should be uploaded. Anchoring the grey-box to v4's long-run levels (weight 0.15) made the fit
  worse on the real runs *and* kept the low rate-only asymptote - the structure cannot hold both.
- **Only candidate that dominates v4 on every measurable axis: uploads/v21b_market-gru42.zip** (42 v4-recipe seeds) -
  all6 0.896 vs 0.892, eval-like 0.891 vs 0.889, 005+006 0.616 vs 0.600, in-sample 0.945 vs 0.944. Pure seed-variance
  reduction (k=5 0.607 -> k=20 0.615 -> k=30 0.616 on unseen runs), not a bet on an unidentified mechanism. Expected
  +0.00..+0.02, downside ~-0.01. **submission/market stays v4 unless the user wants that probe.**
- **What would unlock price:** a >=300-step sustained rate-only hold (pins the asymptote that separates v4's 71 from
  every grey-box's 27-59, ~15% of scored steps at 1-5 sigma of price error) and a rate-only segment entered after a
  taxed pulse (separates reset-state from depleted-state response - the confound that made v21 lose). Market has 0
  steps, so this needs a step grant from another system or nothing.

### Tue Sep 29 ~15:00-19:20 — hospital_queue mechanism round (local only, 0 simulator steps; hospital's budget is 0)
Full detail: `docs/hospital_queue/opt_tue.md`. Peak before = **0.7486** (v15 = 0.75 gb `v2h_h` 5-run fit + 0.25 live
[0.25 ET + 0.75 GRU5]). Judges: LORO (6 folds now that 006 exists), h200, and a **mix judge** = LORO grey-box
blended with the peak's own trees/GRU over runs 001-005 with the blend weight swept (the form that gets uploaded).
**First: the old hospital LORO number 0.6925 was a 5-fold judge whose folds each trained on one run less.** The
matched 6-fold baseline for the peak core is **0.6732** — every comparison below uses that.

| core | LORO | wait/queue/disch | h200 | best mix | w_gb |
|---|---|---|---|---|---|
| v2h_h (peak core) | 0.6732 | .701 .709 .610 | 0.6188 | 0.6854 | 0.75 |
| v3_h Little's-law wait | 0.6883 | .725 .734 .606 | 0.6444 | 0.7055 | 0.85 |
| v3L_h lean wait (-4 params) | 0.6834 | .712 .739 .600 | — | — | — |
| v4_h + dual work | 0.6924 | .741 .718 .618 | 0.6480 | 0.7077 | 0.90 |
| v4c_h + urgent_priority | 0.6962 | .755 .707 .626 | — | 0.7114 | 0.90 |
| **splice wait+disch v4c / queue v3** | **0.7050** | .755 .734 .626 | — | **0.7192** | 0.95 |

**Three findings.** (1) **`urgent_priority` was dead code in the peak model**: `det = out_n*(1 - g(P,'pl',1.0))`
with `pl` absent from PARAMS is identically 0, so the urgent pool is empty on all six runs, and the chair split
`tw = ug*U + (1-ug)*R` cancels exactly — one of six controls had no effect on the forecast. (2) **The local judge's
discharge term is noise-floored**: observation noise (2nd differences at constant action) is ~0.9-2.9 against a
calibrated sigma of 1.70, so a perfect model scores only 0.55-0.74 there; the grey-box was already at 0.636, so all
local headroom is wait (ceiling ~0.99) and queue (~0.98). This is also why local LORO 0.67 reads below public
0.7486. (3) **The reported wait is Little's law, not a power law of the count**: over the 10 long constant segments
wait = queue / gross-discharges to within 15%, and decisively, at the same queue (~326) the wait is 94 at staffing
5.8 / dg 0.59 but **121 at staffing 10.7 / dg 0.80** — more staff, longer wait, because the diagnostic split cuts
throughput. Run 006 runs the brief's own controlled experiment at staffing 20: dg 0.40 drains the queue -2.33/step,
dg 0.69 fills it +1.00/step, dg 0.40 drains -3.13/step.
**Mechanism verdict:** handover is directly visible (throughput ramps 7.0 -> 11.9 over ~50 steps after staffing is
restored, constant action). Returning case mix stays **unidentified** (`_hr` never separated from `_h`; the two
sub-cap plateaus have fu 0.95 *and* fu 0.23, so an earlier followup-driven story in this round's notes was wrong —
the sub-cap plateaus are set by low `dg`). Fatigue never won. What the fits reward is handover + the deterioration
path, and only once assessment and treatment work are separate (v3c, the same change on the single-work core, was
**-0.004**: with one work pool a patient who is heavy to assess is necessarily heavy to treat).
**Also negative:** down-weighting the 1400 capped steps in the loss (-0.017 on v2h_h, -0.032 on v3_h) — the two
sub-cap folds improve exactly as designed (004 .568 -> .611, 006 .545 -> .596) but capped steps are part of the
*score*, not just the loss. Every non-Little's-law wait form lost on the frozen-pool judge, including the
physically motivated capacity denominator (0.706 vs 0.799 for the incumbent).

**Candidates (built, validated 40 x 4,000, NOT uploaded — uploads are the user's action):**
- **uploads/v24h_hospital-splice-v4c-wait_v3-queue.zip** (`candidates/v24h_hq_splice`) = predict_blend over
  p0 (v4c core -> wait_time, discharges) and p1 (v3 core -> queue), each 0.90 gb + 0.025 ET + 0.075 GRU. w_gb 0.90
  deliberately, not the 0.95 optimum. Validated 48 s / 40 x 4,000. Agreement with the live peak 0.82 / 0.84.
  Best of all 4x8 two-core splices, and the same mask won when the pool was only v3/v4.
- **uploads/v24hb_hospital-v3h-b90.zip** (`candidates/v24hb_hq_v3h_b90`) = backup, single core (v3 only, one
  structural change), mix judge 0.7055, validated 21 s.
Both grey-box fits use runs 001-005, matching v15 (Sunday's 6-run refit lost 0.009 publicly). The trees and GRU are
lifted byte-identical from the scored 0.7486 payload — `experiments/hq_pack.py` edits that payload, because no
saved gru_models joblib has the peak's 2-seed/4-run set and `build_mix.py` asserts on `trained_on`.
**Prediction recorded before any public score:** mix judge +0.0338 over the peak; at Monday's transfer rate (~65%)
that is **0.7486 -> 0.77 +- 0.015**. Against it: hospital's only previous held-out-validated change went the wrong
way publicly, and the candidate's in-sample score over all 6 runs (0.7608) barely exceeds the peak's (0.7597).
Recommended Tue order: hospital slot 1 = v24h splice; if it wins, keep it for the Final; if it loses by more than
0.005, slot 2 = v24hb (tests whether the splice or the core is at fault); restore = `submission/hospital_queue`.
**Still open for hospital:** run 004 and 006 remain the worst folds (queue .543/.475 even in v4c) because 1400 of
1850 steps sit at the overflow cap and only ~450 constrain the population dynamics — that is an identifiability
limit, not a missing mechanism, and with 0 simulator steps left it cannot be resolved from this data.
Tooling added: `experiments/hq_resid.py`, `hq_mix.py`, `hq_lab.py` (per-step fit weights), `hq_pack.py`,
`--runsel` on `hq_gb_eval.py`; cores `hospital_queue_core_v3*`, `_v4*`.

**Fix = fit the metric.** Two changes to the objective, no new mechanism needed for either:
- `--iw`: importance-weight every step by p_eval(regime) / p_train(regime) (capped at 6, normalised to mean 1).
- `--eq W --eq_hold`: two pseudo-runs that START at a measured fixed point and must HOLD it for 400 of 700 steps
  (`EQ_HOLD`). The first `EQ_SPECS` form travelled to the fixed point from a reset over 1,400-2,200 steps; it
  anchored just as well but cost far more transient accuracy (v8 LORO 0.573 vs 0.635 for the hold form at the same
  weight) and tripled the fit time, so the hold form is the one to use.

New judges (LORO alone is the wrong ranking): `soc_eqcheck.py` -> EQ SCORE over the two measured fixed points,
`soc_iwloro.py` -> IW-LORO, and `soc_pubest.py` / `soc_mix_est.py` -> one metric-aligned estimate,
`est = 0.685 * IW-LORO(age < 100) + 0.315 * (0.508 * zeroFP + 0.492 * pulseFP)`, from the measured step mixture
(31.5% of scored steps are >= 100 steps into a hold; 50.8% of those are at the all-zero action). Calibration
point: the live v19d scores est 0.625 and actually scored 0.6383 publicly, so est reads ~0.013 low.

| candidate | LORO | IW-LORO | EQ | est | zero FP err | pulse FP err |
|---|---|---|---|---|---|---|
| v19c ens6 / v9 ens6 (= live v19d) | 0.616 / 0.614 | 0.636 | 0.545 | 0.625 | -2.8/+5.4 | -10.5/+14.9 |
| v8 --eq 1 (travel form) ens6 | 0.633 | 0.645 | 0.666 | 0.658 | | |
| v8 --iw ens6 | 0.628 | 0.657 | 0.490 | 0.610 | -6.9/+5.8 | -18.0/+9.5 |
| v8 --iw --eq 1 (travel) ens3 | 0.600 | 0.640 | 0.755 | 0.679 | -1.9/+1.6 | -5.9/+3.8 |
| **v8 --iw --eq 3 --eq_hold ens4** (candidates/v28_soc_iweqh) | 0.632 | 0.655 | 0.890 | 0.729 | -0.7/+0.8 | -1.8/+1.0 |
| v8 --iw --eq 6 --eq_hold ens4 | 0.621 | - | - | 0.734 | | |
| v9 --iw --eq 3 --eq_hold ens6 | 0.581 | - | - | 0.704 | | |
| **v14 --iw --eq 3 --eq_hold ens6** (candidates/v29_soc_seg_iweqh) | **0.644** | **0.664** | **0.933** | **0.749** | -0.3/+0.4 | -1.1/+0.8 |
| v14 same, best single start | 0.658 | - | - | - | | |

v29 = the three-audience core fitted to the metric: **LORO 0.644 (best social LORO ever; live 0.629), IW-LORO
0.664, zero-control subset 0.704 vs 0.634, EQ 0.933 vs 0.545, est 0.749 vs 0.625.** Validated 158 s / 40 x 4,000.
Its fixed points are 98.7/78.8 (truth 99.0/78.4) and 240.3/147.9 (truth 241.4/147.1) with no drift to t=3,000;
the reference pulse (9, 2, 0.6) now sits at 235/153 instead of the live model's 234/174. A hedge blend with the
live model is monotonically worse on est at every weight (0.614 at w=0 -> 0.729 at w=1), so no 0.75/0.25 mix.
Biggest remaining risk: the deep term uses two settings to stand for all deep steps, and the model's b is now
~20 lower than the live model wherever bridge_outreach is high, a regime with no measured equilibrium. Fold 003
(the bridge+seeding-heavy run) is the one fold where v29 is worse than the live model.

**Anchor-weight scan (v14 core, `--iw --eq W --eq_hold`, judged by LORO / est):**

| W | best-start LORO | ens LORO | est | note |
|---|---|---|---|---|
| 1 | **0.668** (best social LORO measured) | 0.634 (ens6) | 0.721 | maximises LORO, under-anchors the equilibria |
| 3 | 0.658 | **0.644** (ens6) | 0.749 | -> candidates/v29_soc_seg_iweqh |
| 6 | 0.623 | 0.644 (ens4) / 0.635 (ens8) | 0.756 (ens8) | best est, LORO back to ~live |
| 3, 12 starts warm from the best W=3 fit | - | 0.564 | - | warm-starting every start from one basin collapses the ensemble; jitter from the generic warm start is what makes the ensemble work |

**Final pair (both validated from candidates/, 40 x 4,000):**
- `candidates/v29_soc_seg_iweqh` - 6 fits at W=3. LORO **0.644**, IW-LORO 0.664, EQ 0.933, est 0.749, 158 s.
- `candidates/v30_soc_seg_iweqh_mix` - 14 fits (6 at W=3 + 8 at W=6), i.e. averaged over the anchor weight as
  well as over the starts. LORO 0.640, EQ **0.949** (fixed points 99.0/78.8 and 240.5/147.7, no drift), est 0.7535.

Both beat the live v19d on every judge (LORO 0.629, EQ 0.545, est 0.625 -> public 0.6383). Still unfixed: the
recovery-spacing penalty for a short gap is too weak in both (run 002's second pulse peaks at 138.3 after 15 zero
steps; v29/v30 give ~155, the live model 148.5), and fold 003 (the bridge+seeding-heavy run) is the one fold where
the new models are worse than the live one - the high-bridge equilibrium has no measurement.

### v29 public result (Tue Sep 29 20:46; uploads/v29_social-seg-iweqh.zip)
| System | best before | v29 | delta | predicted (recorded before) | lesson |
|---|---|---|---|---|---|
| social_contagion | 0.6383 (v19d) | **0.6715** | **+0.033** | 0.72-0.78 from est 0.749; LORO 0.644 vs 0.629 | v14 three-audience core fitted with regime importance weighting + hold-form steady-state anchors -> NEW BEST, the largest single social gain of the event |

**Judge calibration on this one result** (local delta -> public delta +0.0332):

| judge | live v19d | v29 | delta | transfer ratio |
|---|---|---|---|---|
| **IW-LORO** | 0.6359 | 0.6641 | +0.0282 | **1.18 (best calibrated)** |
| LORO | 0.6292 | 0.6437 | +0.0145 | 2.29 (under-states gains) |
| est (soc_pubest) | 0.625 | 0.7487 | +0.1237 | 0.27 (over-states 4x) |
| EQ score | 0.545 | 0.933 | +0.388 | 0.09 |

So **IW-LORO is the judge to optimise from here**, with EQ kept as a constraint rather than an objective: the
equilibrium fix was worth a lot, but `est`'s 31.5% weight on the two measured fixed points over-credits it (the
deep steps of the scored episodes span many settings, only two of which are measured). By IW-LORO, v30
(candidates/v30_soc_seg_iweqh_mix, 14-fit mix, IW-LORO 0.6641) is indistinguishable from v29 and is NOT worth a
slot; beating 0.6715 needs IW-LORO above 0.664.
Actions after v29 scored: `uploads/v31_FINAL_all10_social-v29.zip` = current `submission/` for 9 systems with
social swapped to `candidates/v29_soc_seg_iweqh` (all 10 validated from the extracted zip). The Final tab still
holds v19d social (0.6383), so it is 0.033 behind until v31 goes up; rebuild v31 if hospital or market is promoted
later today. `submission/social_contagion` still holds v19d and needs the v29 promotion (note the folder layout
changes: v19d has `a_v19c/` + `b_v9/`, v29 has `both/`).

### v30 public result (uploads/v30_social-seg-iweqh-mix.zip, Wed slot 1)
| System | best | v30 | delta | predicted | lesson |
|---|---|---|---|---|---|
| social_contagion | 0.6715 (v29) | 0.6694 | -0.002 | "indistinguishable from v29" (IW-LORO 0.6641 for both) | confirmed |

Two things settled by this pair:
1. **IW-LORO is calibrated and the others are not.** v29 and v30 have the same IW-LORO (0.6641) and scored within
   0.002 of each other, while their LORO differed by 0.004 and their `est` by 0.005 in v30's favour.
2. **EQ is a constraint, not an objective.** v30 has the better equilibria (EQ 0.949 vs 0.933; fixed points
   99.0/78.8 and 240.5/147.7 vs 98.7/78.8 and 240.3/147.9) and scored 0.002 LOWER. Anchoring was worth +0.033 as a
   correction of a large error (live EQ 0.545), but past ~0.93 there is nothing left to win there.
Social best stays **v29 = 0.6715**; `uploads/v31_FINAL_all10_social-v29.zip` is the Final package (validated).

### Wed: is anchor weight 1 better than v29's weight 3? No (local only)
The 8-start `--eq 1` run's top-2 ensemble had IW-LORO 0.6842 vs v29's 0.6641, which at the measured transfer ratio
would have been ~0.695. Re-running the same recipe with **16 starts** (`v14_iweqh1L`) settles it: IW-LORO by
ensemble size 2/3/4/5/6/8/10 = 0.669 / 0.665 / 0.662 / 0.659 / 0.651 / 0.656 / 0.656 - a monotone decline, so the
0.6842 was a lucky pair of starts, not the recipe. v29's weight-3 recipe instead PEAKS at ens6 (0.6641 with
0.6554 at ens2, 0.6521 at ens3), which is the healthier signature. Honest gap: weight 1 ~= weight 3, within noise.
**Rule for picking a social ensemble: require IW-LORO to be flat or rising in the ensemble size**; a value that
only appears at the smallest size is start luck.
Same 16-start check at weight 2 (`v14_iweqh2L`): IW-LORO 0.668 / 0.658 / 0.654 / 0.646 / 0.653 / 0.645 / 0.641 at
ensemble sizes 2/3/4/5/6/8/10 - again a decline. Across every recipe tried, **v29's weight-3 run is the only one
whose IW-LORO RISES with ensemble size** (ens2 0.6554 -> ens6 0.6641), which is why it is the one to trust.
Anchor weight is at a plateau: 1, 2, 3 and 6 all land at IW-LORO 0.65-0.67 once start luck is removed.

**candidates/v32_soc_splice** (validated 157 s / 40 x 4,000) = the only local gain left that survives the
ensemble-size check, found by `soc_iwblend.py` restricted to equilibrium-anchored models:
adopters_a = v14 `--iw --eq 1 --eq_hold` 16-start top-4 (IWa 0.6500 vs v29 0.6426);
adopters_b = 1x v14 eq3 ens6 + 2x v8 eq3 ens6 + 1x v14 eq1 ens4 (IWb 0.6920 vs v29 0.6857).
IW-LORO **0.6710** vs v29 0.6641 -> at the measured transfer ratio ~**0.680** (range 0.665-0.690). It is a searched
splice (9 models, greedy per observable), so part of the +0.007 is selection; social splices have transferred well
before (v19d was picked from 7x7 and transferred >100%), but this is a small, optional bet, not a clear win.
**v17 (segments + saturating outreach, `--iw --eq 1/2 --eq_hold`, 12 starts) is a dead end.** In-sample 0.754 (vs
v14's 0.763) but IW-LORO 0.6677 at ens2 -> 0.648 at ens6/ens8, the start-luck signature again, and it makes the
fold it was built for WORSE: fold 003 IW 0.50-0.53 vs v29's 0.575. Saturating outreach (v15's `shalf`) and the
three-audience split are competing explanations of the same curvature, not complementary ones.
**Search closed:** with the ensemble-size check applied, nothing beats v29 as a single recipe, and the only
surviving local gain is the v32 splice (+0.007 IW-LORO, part selection).

### Market round 5 (Tue, local only) — cleaned targets, disclosed-spec episodes, synthesised teacher data
Budget re-checked free: epidemic 150, traffic/power/supply/reservoir/ad 300, wildlife 150, **market/social/hospital 0**
(per-system, no transfer), so no new market trajectories are possible. Full write-up: docs/market/opt_tue.md section 7.
New: experiments/mk_clean.py (denoised targets -> data/market/clean/), mk_episodes.py (the disclosed 40 x 4000 design),
mk_teach.py (synthesised teacher data + teacher-GRU); mk_lab honours GT_MARKET_CLEAN=1; mk_anchor now uses the
disclosed episode distribution.
- **docs/market/context.json (free, previously unused) is the real find:** forecasts are scored against the *noiseless*
  observables; resets sample only price [90,110], volume [80,120], depth [80,120] with hidden state a deterministic
  function of them and no random prehistory; each phase is 40 episodes x 4000 steps, ten of each scored category.
- **Cleaning** (Whittaker-Henderson per constant-control segment, penalty set so residual RMS = measured noise std
  0.323/0.014/0.214): first-difference autocorr flips -0.07..-0.45 -> +0.70..+0.99, every score rises by a near-constant
  amount (v4 in-sample 0.944 -> 0.966), fits improve slightly (v12 s14 holdout 0.732 -> 0.735). **Judge correlation with
  the board unchanged** (+0.588): the noise was a shared tax, not the ranking problem.
- **Teacher-GRU** (grey-box rollouts over the disclosed distribution, pretrain then fine-tune on the cleaned runs,
  trained on runs 001-004 only, v4's normalisation): t14 all6 0.918 / eval 0.916 / in-sample 0.968 / 005+006 0.633
  (price 0.330) vs v4 0.907 / 0.904 / 0.966 / 0.600 (0.251) — **the first market model to beat v4 on every local axis.**
  Pinning the teacher's rate coefficient (pr=23, forcing its sustained rate-only price to 70.7 vs v4's 71.1) costs
  nothing locally and moves the student's rate-only offset from -7.6 to -5.7 (t14b).
- **Still not uploadable, and now we know exactly why.** Gating the price splice to leave rate-only steps at v4 erases
  the whole gain (all6 0.893 -> 0.892, eval 0.890 -> 0.889); ungated it carries v21's signature (-5.75 in the rate
  regime -> ~-0.014 by the v21/v12 slope). **Every local signal that says "market can be improved" is a rate-only
  signal, and the board has twice said our runs' rate-only dynamics do not transfer.** t14b also inherits the
  grey-box's weak depth destruction (sustained-rate depth 97.5 vs v4 86.5) where run 004 says v4 is right.
- submission/market stays v4. The only market change still worth a slot is uploads/v21b_market-gru42.zip (seed-variance
  reduction, dominates v4 on every axis without touching the rate-only axis).

### v31 uploaded (Wed ~09:50) — all 10 systems, every score as predicted
`uploads/v31_FINAL_all10_social-v29.zip` = submission/ (9 systems) + social v29. Verified byte-identical before
upload (sha256 per file): ad = v23a zip, reservoir = v23r zip, market = v20 restore zip, social = v29 zip, and the
other six = the v25 peak-set package. Result on the board, exactly the predicted values:

| System | before v31 | after v31 | delta |
|---|---|---|---|
| ad_auction | 0.8939 | 0.8939 | - |
| epidemic | 0.7485 | 0.7485 | - |
| hospital_queue | 0.7486 | 0.7486 | - |
| market | 0.6426 (v21b GRU42) | **0.6457** (v4 restored) | **+0.0031** |
| power_grid | 0.7647 | 0.7647 | - |
| reservoir | 0.8423 | 0.8423 | - |
| social_contagion | 0.6694 (v30) | **0.6715** (v29) | **+0.0021** |
| supply_chain | 0.7814 | 0.7814 | - |
| traffic | 0.7915 | 0.7915 | - |
| wildlife | 0.7819 | 0.7819 | - |
| **mean** | 0.7618 | **0.7670** | **+0.0052** |

**v21b (42 v4-recipe seeds) LOST: 0.6426 vs v4's 0.6457.** That is market upload 12 of 12 that moved away from v4
and lost - the seed-pool average is not better than v4's own five seeds. Market is settled: v4, nothing else.
Slots left after v31: 2/3 on nine systems, 1/3 on market.
