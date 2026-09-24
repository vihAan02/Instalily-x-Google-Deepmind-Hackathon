# Ground Truth: Instalily × Google DeepMind Toronto 26

This is an individual research-and-forecasting hackathon, running **Sep 22–30, 2026** (America/Toronto).

This repo holds our research data, modeling code, submitted forecasters and the plan we are working to.

- `toronto26-participant-kit/`: the organizers' kit, unchanged: rules, briefs, FAQ, starter client and baseline.
- `gt/`: our work: tools, experiment data, models, submissions and the upload ledger ([gt/LOG.md](gt/LOG.md)).

---

## 1. The task

There are **ten black-box simulators**: epidemic, market, traffic, power_grid, supply_chain, wildlife, reservoir, ad_auction, social_contagion and hospital_queue. For each one we only see named controls and noisy observables. The equations and parameters are hidden. Each system also has **three candidate hidden mechanisms, and exactly two are switched on**.

| | |
|---|---|
| **Research budget** | 2,000 simulator steps per system for the whole week, with no refills. Reset, brief, documents and budget calls are free. |
| **What we submit** | One `predict(initial, interventions, context)` per system, written in pure numpy/scipy/sklearn/joblib. |
| **How it is scored** | 40 hidden episodes × **4,000 steps** per system. We get the noisy initial observation and the full control schedule, and nothing after that. |
| **Metric** | Each observable at each tick scores `1 / (1 + abs(error) / σ)` against the **noiseless** truth. This is averaged over ticks, observables and episodes. |
| **Episode types** | Sustained operation, action order, recovery history and composition, weighted 25% each. |
| **Overall score** | The mean over all 10 systems. A missing or crashed system counts as 0. |
| **Runtime limits** | Python 3.12, 2 CPUs, 3 GiB RAM, **1,200 s for all 40 × 4,000 steps**, no network. |

### Facts that shape our strategy
- **The simulators are deterministic.** Only the measurements are noisy, and scoring compares against the noise-free values.
- **Every episode starts from the same hidden reset state.** Only the observable starting values vary, so the startup behavior is learnable.
- **The physics is identical everywhere.** Development, public and final scoring all use the same system, so a public score is a real validation signal that costs zero simulator steps.
- **Scored runs (4,000 steps) are longer than our whole budget (2,000).** We can never watch late-time behavior directly. We need models whose *structure* extrapolates, not curve fits.
- **The metric is bounded and error-tolerant**, a bit like mean absolute error with a cap. Getting the settled level for each control setting and the main time constants right earns most of the points.

---

## 2. Deadlines and upload rules

| When (Toronto) | What |
|---|---|
| Tue Sep 22 | Development opened |
| Wed Sep 23, 09:00 | Public leaderboard opened |
| **Daily 23:30** | Public standings sweep (the latest accepted public upload that day counts) |
| **Daily 00:00** | Upload slots reset: **3 accepted uploads per system per day, shared between Public and Final** |
| **Mon Sep 28, 12:00** | **Final uploads open.** Public models do *not* carry over; they must be re-uploaded in the Final tab |
| **Wed Sep 30, 12:00** | **All uploads close.** Final scores stay hidden until then |

Upload rules:
- **The latest upload counts, not the best.** If a new model scores worse, we re-upload the previous one.
- **A crash still uses its slot.** Every model goes through `gt/tools/validate.py` before upload.
- **An upload is all-or-nothing.** If any included system has no slots left, nothing is accepted.
- **Nothing goes into the Final tab until the same model has scored well in Public.** Final scores stay hidden until close.

---

## 3. Weekly plan

| Day | Focus | Status |
|---|---|---|
| **Wed Sep 23** | Setup: Python 3.12 environment pinned to the scoring versions, validator, packager, ledger. Free data for all 10 systems. First round of experiments (probe, pulse-and-rest, 800-step random run; 1,400 steps each). **v1** generic model uploaded for all 10 → **0.597**. **v1.1** reservoir physical model → reservoir 0.618 → **0.791**. | ✅ done |
| **Thu Sep 24** | Stateful models. **v2**: physical epidemic model, physical social_contagion model, and v1 averaged with the new neural model for 7 systems → mean **0.666**. v2.1: supply_chain reverted to v1 (0.697), social refit (0.501, worse). Next: long steady-setting runs on the remaining systems, physical models for hospital_queue and wildlife, and reverting social to v2. | 🔄 in progress |
| **Fri Sep 25** | Triage by public-score headroom. Identify which 2 of the 3 hidden mechanisms each system uses, with targeted experiments (Gemma helps design them). Physical models for market, ad_auction, supply_chain and power_grid. | planned |
| **Sat Sep 26** | Specialize: finish physical models for every system below the median, combine physical models with the neural model where both are good, and roll back anything that scores worse. | planned |
| **Sun Sep 27** | Spend the 300-step reserves on failure-mode and validation runs, then do the last refits. Robustness checks: timing, non-numeric values, edge schedules. **Freeze one final candidate per system**, tagged in git. | planned |
| **Mon Sep 28** | Morning: last public improvements. **From 12:00, upload the best publicly-validated model for all 10 systems to Final** as a safety net. | planned |
| **Tue Sep 29** | Last improvement cycle: public upload → wait for the score → only if better, upload the same model to Final. Code freeze in the evening. | planned |
| **Wed Sep 30** | By ~10:00, re-upload to Final only what Tuesday's public scores confirmed. Check that all 10 final receipts say "accepted". **No changes after 11:00.** | planned |

---

## 4. How we model

We use three model families. For each system we pick whichever one, or combination, scores best **on the public leaderboard**.

| Model | Idea | Strength | Weakness |
|---|---|---|---|
| **M1: fading-memory regression** (`gt/modeling/fm.py`) | Features are exponential averages of each control over many time scales (2–400 steps), plus time-since-reset decays and the initial observation. Tree and linear models map those features to observables. Predictions are never fed back in. | Cannot diverge over 4,000 steps, and very fast. | Cannot integrate stocks (levels, inventories, queues) or produce oscillations. |
| **M2: neural state model** (`gt/modeling/gru.py`) | A GRU trained on whole runs from reset, with a loss matched to the metric. Its weights are exported to numpy for submission. | Keeps an internal state, so it captures memory and saturation. | Only 3–4 training runs per system, so it can overfit or extrapolate poorly (it made supply_chain worse). |
| **M3: physical ("grey-box") models** (`gt/modeling/greybox/`) | We write each system's physics from the brief (compartments, queues, water balances, caps, delays). Parameters are fitted by vectorized least squares on whole-run simulations. | Extrapolates correctly to 4,000 steps. This produced our biggest gains: reservoir +0.17, epidemic +0.22. | Takes time to build per system, and a wrong structure fails badly (the first wildlife attempt). |

### Public scores and next steps per system

| System | Live model | Public | What we plan to do next to improve it |
|---|---|---|---|
| **reservoir** | Physical: exact seasonal inflow (sine wave, period 67.7 steps) + learned screen-fouling efficiency + water balance with evaporation and a spill cap at ~947 | **0.791** | Add a low-level operating limit (we've never seen the level below 256). Model quality with depth layers (withdrawal depth, aeration mixing). Add delayed return flow from irrigated land. |
| **traffic** | v1 + neural | 0.712 | Flows are spiky, so predict a smoothed mean. Build a physical model: ramp metering admits demand (zero flow at the recovery action), toll shifts the vehicle mix, buffers with spillback, speeds from congestion. Test which 2 of 3 mechanisms apply (route learning, crew fatigue, spillback fronts). |
| **supply_chain** | v1 | 0.697 | The neural model hurt here, so go physical instead: supplier stock capped at ~363, about 3 steps of transport delay, retail drawdown of ~17–28 per step, orders limited to available stock. Test the 2-of-3 mechanisms (congestion/rework, heat/wear, adaptive commitments). |
| **epidemic** | Physical: infection spread with waning immunity + referral delay + waiting list + bed cap at ~155 | 0.696 | Add the 3 age groups (school closure changes child contacts). Test the history mechanisms (behavior, developing immunity, postponed gatherings). Try averaging with the neural model. |
| **wildlife** | v1 + neural | 0.695 | New physical model: predators decay to a self-limited floor of ~2 regardless of prey, and prey overshoot and settle because of food limits. Include harvest split between regions and corridor migration with travel time. |
| **power_grid** | v1 + neural | 0.685 | Load and frequency oscillate with a ~55-step period (thermostat loads cycling), and renewable share jumps instantly with the interconnector setting. Add oscillating modes, or a physical thermostat-population plus governor model. |
| **ad_auction** | v1 + neural | 0.659 | Physical funnel: audience pools → exposure fatigue → purchases in progress competing for limited fulfillment → customers returning to the pool after conversion; win rate as a function of bid and breadth. |
| **hospital_queue** | v1 + neural | 0.649 | Physical queue model: queue capped at ~330, wait time with long memory, discharges limited by staff work. Test the 2-of-3 mechanisms (fatigue, handover, returning case mix). |
| **market** | v1 + neural | 0.614 | Volume collapses immediately under the recovery action; depth responds within ~15 steps; price drifts slowly. Needs long steady-setting data plus a dealer-inventory and settlement physical model. |
| **social_contagion** | Physical, refit on 4 runs (v2.1) | 0.501 (v2: 0.522) | **The local fit doesn't predict the public score here**, so something structural is missing. Revert to v2. Investigate the long-run memories (credibility, incentive expectations, cross-community ties). Try averaging with the neural model. |
| **Overall mean** | | **≈0.664** | |

---

## 5. How we collect and update data (and why)

Every simulator step is scarce: 2,000 per system, while each scored episode is 4,000 steps long. So each experiment has to earn its cost.

1. **Always run from a reset.** Scored episodes all start from the same hidden reset state, so every run we buy also teaches the startup behavior. The observable starting values are random, and ~30 free resets per system show us their spread.
2. **Mirror the scored episode types.**
   - **Probe:** hold the recovery action, apply a pulse, then recover. This shows startup drift, response size and time constants.
   - **Recovery spacing:** repeated pulses at 70–100% of the pulse action (as the rules specify), with rests of 15, 60 and 150 steps. This covers the "recovery history" episodes.
   - **Random multi-level holds:** hold lengths from 5 to 300 steps (on a log scale), mixing single-control and all-control changes. This covers the "order" and "composition" episodes.
   - **Sustained holds:** long steady settings (added after the social_contagion lesson, below). This covers the "sustained operation" episodes.
3. **Fit whole trajectories, not one-step predictions.** Measurements are noisy, and scoring uses the noise-free values. Fitting whole simulated runs is robust to that noise, and it is exactly how the forecaster is used.
4. **Use the public leaderboard as the real test set.** Local cross-validation (train on some runs, test on a held-out run) uses our own guess for σ, so it's only good for comparing models. The public score is what decides. Each upload changes one model per system, so the effect is easy to attribute. If a score drops, we revert, because the latest upload counts.
5. **Let the models point to the next experiment.** Where v1, the neural model and the physical model disagree most is where the next steps are most informative.
6. **Keep a reserve.** 300 steps per system are held back until Sunday for fixing failures and final validation.

### Lessons so far
- Integrating structure (water balance, compartments) closed the local-vs-public gap. Reservoir scored 0.82 locally vs 0.79 publicly once modeled physically.
- **Our runs had no long steady settings.** A 300-step sustained social_contagion run showed adoption leveling off near **240**, while every model predicted ~195. Long steady holds are now part of the design for every system.
- Local cross-validation can mislead. Refitting social with the sustained run improved every local number but lowered the public score, so every change gets confirmed publicly.

### Budget status

| System | Spent | Left (incl. 300 reserve) |
|---|---|---|
| social_contagion | 1,700 | 300 |
| all other 9 | 1,400 | 600 |

---

## 6. Repo map

```
gt/
  LOG.md                   upload ledger, public scores per version, steps spent per system
  research/                runner.py (budget-guarded, logs every step), designs.py, fetch_free.py, client.py
  data/<system>/           runs/*.json (every purchased step), resets.json, plots/
  docs/<system>/           brief, documents, scoring context (all fetched for free)
  modeling/                fm.py/fmcore.py (M1), gru.py/grucore.py (M2), greybox/ (M3 cores + fitter), templates/
  tools/                   validate.py, package.py, score.py, plot_runs.py, plot_cv.py, long_plot.py, specs.py
  submission/<system>/     the current forecaster folder for each system
  uploads/                 every ZIP we uploaded (tags v0, v1, v1.1, v2, v2.1 in git)
```

Credentials are never stored in this repo. They live in `~/.config/groundtruth/env` and are loaded at runtime.
