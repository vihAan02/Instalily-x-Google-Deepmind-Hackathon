<div align="center">

<img src="assets/hero.svg" width="100%" alt="Ground Truth banner: forecasting ten hidden simulators 4,000 steps ahead. Top 12, invited to present as a finalist. The mean public score rose from 0.597 to 0.767. Below, three of the ten systems (epidemic daily cases, wildlife prey, power-grid load): my final models' open-loop forecasts draw themselves under 800 steps of recorded readings." />

<br />

**[The challenge](#the-challenge)** · **[How it works](#how-it-works)** · **[Results](#results)** · **[What I learned](#what-i-learned)** · **[Reproduce](#reproducing-the-results)** · **[Repo map](#repository-structure)**

</div>

<br />

Ten black-box simulators, a hard budget of 2,000 paid steps each, and one job: write a forecaster that predicts every observable for **4,000 steps** from nothing but the starting values and the control schedule. No feedback, no peeking, no network.

Three model families, chosen per system by what the public leaderboard confirmed, and one release loop:

- **Fading-memory regression**: control histories at many time scales fed to tree and linear models. Fast, and it cannot diverge.
- **Neural state models**: GRUs trained on whole runs from reset, exported to pure numpy, plus *teacher* GRUs pre-trained on long synthetic episodes from my physics models.
- **Grey-box physics**: hand-written compartments, queues, water balances and audience funnels with fitted parameters. This is where the largest gains came from.
- **A strict release loop**: every candidate validated on 40 × 4,000 steps locally, a prediction recorded *before* its score arrived, and nothing promoted to the final set until it had won publicly.

The mean public score went from **0.597 to 0.767** (+0.170), **every one of the ten systems improved**, and I finished in the **Top 12**, invited to present as a finalist.

## Key results

| | |
|---|---|
| **Systems** | 10 simulated domains, 2 to 4 observables each |
| **Research budget** | 2,000 simulator steps per system; **18,200 of 20,000** spent |
| **Forecast task** | 40 hidden episodes × 4,000 steps per system, open-loop |
| **Mean public score** | **0.597 → 0.767** |
| **Absolute improvement** | **+0.170** |
| **Relative improvement** | **+28.5%** |
| **Best system** | Ad auction, **0.894** (from 0.578) |
| **Largest gain** | Ad auction **+0.316**, epidemic **+0.276**, reservoir **+0.224** |
| **Placement** | **Top 12**, invited to present as a finalist |
| **Releases** | 31 model versions, 56 packaged uploads, all logged in [`gt/LOG.md`](gt/LOG.md) |

Every score here is a public-leaderboard number copied from [`gt/LOG.md`](gt/LOG.md). The models are deterministic, so a re-upload of an identical file reproduces its score to four decimals, which I used repeatedly as a check.

## The challenge

Each simulator is a hidden dynamical system. I see named controls $u_t$ and noisy observables $y_t$; the equations, parameters and internal state $x_t$ are not given:

```math
x_{t+1} = f(x_t, u_t), \qquad y_t = g(x_t) + \varepsilon_t
```

Each system also has three candidate hidden mechanisms (fatigue, memory, spillback and so on), and exactly two of them are switched on.

<details>
<summary><b>The ten systems: controls and observables</b></summary>

<br />

| System | Controls (inputs) | Observables (outputs) |
|---|---|---|
| Epidemic | school closure, mask mandate, vaccination rate | daily cases, hospital load |
| Market | interest rate, transaction tax | price, volume, depth |
| Traffic | signal timing, lane closure, toll, ramp metering, freight priority, clearance effort | flow A, flow B, speed A, speed B |
| Power grid | price signal, reserve dispatch, charging allowance, interconnector | load, frequency, renewable share |
| Supply chain | order quantity, lead-time buy, product mix, production effort, receiving effort, maintenance | shipments, supplier inventory, retail inventory |
| Wildlife | hunting quota, habitat protection, corridor access | prey and predators, north and south |
| Reservoir | release rate, irrigation allocation, withdrawal depth, aeration | level, inflow, outflow, quality |
| Ad auction | bid, budget cap, targeting breadth | win rate, spend, conversions |
| Social contagion | seeding, incentive, bridge outreach | adopters A, adopters B |
| Hospital queue | staffing, elective scheduling, diagnostic allocation, urgent priority, overtime, follow-up capacity | wait time, queue, discharges |

</details>

**What makes it hard**

- **The horizon is longer than the budget.** Scored episodes run 4,000 steps; my whole budget per system was 2,000. Late-time behavior can never be watched directly, so a model's *structure* has to extrapolate.
- **Open-loop.** The forecaster gets the noisy first observation and the full schedule, then nothing. Errors compound.
- **Hidden memory.** Fatigue, waning immunity, relationship memory and queue backlogs make the response depend on the whole control history.
- **Strict runtime.** Pure numpy/scipy/sklearn/joblib, Python 3.12, 2 CPUs, 3 GiB, and **1,200 s for all 40 × 4,000 steps**.

**Scoring.** Each observable at each tick scores against the *noiseless* truth, then everything is averaged over ticks, observables, episodes and finally the ten systems:

```math
s = \frac{1}{1 + |\hat{y} - y| / \sigma}
```

Episodes are split evenly between sustained operation, action order, recovery history and composition.

## How it works

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#000000", "primaryColor": "#0d1117", "primaryTextColor": "#f2f5f8", "primaryBorderColor": "#7cc4ff", "lineColor": "#7cc4ff", "clusterBkg": "#000000", "clusterBorder": "#2d333b", "titleColor": "#a3adb8", "edgeLabelBackground": "#000000"}}}%%
flowchart LR
  subgraph W[" "]
  direction LR
  subgraph E["1 · Experiments"]
    direction TB
    A["Free resets, briefs<br/>and scoring context"] --> B["Designed runs<br/>probe · pulse-rest<br/>random holds · sustained"]
    B --> C["Max-disagreement runs<br/>where models disagree"]
  end
  subgraph M["2 · Model ladder"]
    direction TB
    D["M1 fading-memory<br/>trees + ridge"] --> F["M2 GRU<br/>+ teacher GRUs"]
    F --> G["M3 grey-box physics<br/>whole-trajectory fits"]
    G --> H["Splices, mixes,<br/>ensembles"]
  end
  subgraph R["3 · Release loop"]
    direction TB
    I["Local judges<br/>LORO · IW-LORO · EQ"] --> J["validate.py<br/>40 × 4,000 · timing"]
    J --> K["Prediction<br/>on record"]
    K --> L["Public upload<br/>won → peak set<br/>lost → restore"]
  end
  E --> M --> R --> P(["Final tab"])
  end
  style W fill:#000000,stroke:#000000
  classDef final fill:#7cc4ff,stroke:#7cc4ff,color:#000000,font-weight:600
  class P final
```

1. **Spend steps like they are scarce.** Every run starts from reset (all scored episodes share one hidden reset state, so each run also teaches the startup). Designs mirror the scored episode types: probe, recovery spacing, random multi-level holds and long sustained holds. Later runs were placed where my model families disagreed most ([`gt/tools/design_search.py`](gt/tools/design_search.py)).
2. **Fit whole trajectories, never one-step predictions.** Measurements are noisy and the score uses the noise-free truth, so fitting simulated runs end to end is robust to the noise and matches how the forecaster is used.
3. **Climb the model ladder per system.** Start with the model that cannot diverge, add memory with a GRU, then replace it with physics wherever the brief and the data pin down a mechanism.
4. **Combine exactly.** The score is a plain mean over observables, so a per-observable *splice* (one model for `load`, another for `renewable_share`) has a predictable effect. This held to four decimals on power grid.
5. **Treat the public board as the test set.** One change per system per upload, a prediction written down first, and an immediate restore if the score dropped (the latest upload counts, not the best).

### Three model families

| Model | Idea | Strength | Weakness |
|---|---|---|---|
| **M1: fading-memory regression** ([`fm.py`](gt/modeling/fm.py)) | Exponential averages of every control over 2 to 400 steps, time-since-reset decays and the first observation, mapped to observables by ridge, HGB and extra-trees | Cannot diverge over 4,000 steps; very fast | Cannot integrate stocks or produce oscillations |
| **M2: neural state model** ([`gru.py`](gt/modeling/gru.py), [`gru_teach.py`](gt/modeling/gru_teach.py)) | GRU trained on whole runs from reset with a metric-matched loss, weights exported to numpy; teacher variants pre-train on synthetic 2,000-step episodes from the grey-box | Keeps internal state, so it captures memory and saturation | Only 4 to 6 training runs per system; seed variance of about 0.03 publicly |
| **M3: grey-box physics** ([`greybox/`](gt/modeling/greybox)) | Each system's physics written from the brief and the data, parameters fitted by vectorized least squares on whole-run simulations | Extrapolates correctly to 4,000 steps | Slow to build, and a wrong structure fails badly |

### What each final forecaster is made of

| System | Public score | Final model |
|---|---|---|
| Ad auction | **0.8939** | 0.75 × grey-box with nested audience segments, per-segment fatigue, priming and a rival bidder + 0.25 × late-weighted grey-box |
| Reservoir | **0.8423** | Mass balance with seasonal inflow, spill cap and a level-dependent release cap; GRU for water quality |
| Traffic | **0.7915** | GRU, 5 seeds |
| Wildlife | **0.7819** | GRU, 5 seeds, trained on runs 1 to 3 |
| Supply chain | **0.7814** | Grey-box stock-and-flow core: capped supplier stock, transport delay, order limits |
| Power grid | **0.7647** | Per-observable splice: trees + GRU mix on load and frequency, GRU on renewable share |
| Hospital queue | **0.7486** | 0.75 × grey-box queue with a handover mechanism + 0.25 × trees/GRU mix |
| Epidemic | **0.7485** | 0.25 × SEIRS grey-box with referral delay and bed cap + 0.25 × GRU + 0.5 × teacher GRU |
| Social contagion | **0.6715** | Three-audience grey-box fitted with regime importance weights and steady-state anchors, 6-fit ensemble |
| Market | **0.6457** | GRU, 5 seeds |

## Results

<img src="assets/score_by_system.svg" width="100%" alt="Dumbbell chart of public score per system from the first upload to the final model. Ad auction 0.578 to 0.894, reservoir 0.618 to 0.842, traffic 0.676 to 0.792, wildlife 0.613 to 0.782, supply chain 0.697 to 0.781, power grid 0.648 to 0.765, hospital queue 0.614 to 0.749, epidemic 0.472 to 0.749, social contagion 0.491 to 0.672, market 0.564 to 0.646." />

All ten systems moved up. The three biggest gains were all physics: the ad-auction funnel (**+0.316**), the epidemic compartment model (**+0.276**) and the reservoir mass balance (**+0.224**). The two weakest systems, social contagion and market, are also the two where I learned the most about *why* a local score can lie (see [What I learned](#what-i-learned)).

<img src="assets/score_progression.svg" width="100%" alt="Line chart of the mean public score after each new peak: v1 0.597, v1.1 0.614, v2 0.666, v3 0.703, v4 0.720, v14 0.743, v15 0.749, v18c 0.756, v23 0.762, v19d 0.764, v31 0.767." />

The first two days delivered most of the gain (0.597 → 0.720) by moving systems onto the right model family. The second half of the week was slower, targeted work: one mechanism at a time, each predicted before it was uploaded.

<details>
<summary><b>Every peak, upload by upload</b></summary>

<br />

| Version | Day | System(s) | Before → after | Change |
|---|---|---|---|---|
| v1 | Wed | all 10 | → 0.597 mean | Fading-memory regression everywhere |
| v1.1 | Wed | Reservoir | 0.618 → **0.791** | Hybrid mass balance |
| v2 | Thu | Epidemic | 0.472 → **0.696** | SEIRS grey-box with waning immunity, referral delay, bed cap |
| v3 | Thu | Ad auction | 0.659 → **0.847** | Audience-funnel grey-box |
| v3 | Thu | Power grid | 0.685 → **0.752** | Trees + GRU mix, calibrated selection |
| v4 | Fri | Epidemic | 0.696 → **0.738** | 0.5 grey-box + 0.5 GRU |
| v4 | Fri | Market | 0.610 → **0.646** | GRU, 5 seeds (never beaten afterwards) |
| v6 | Fri | Ad auction | 0.847 → **0.864** | Refit with the startup down-weighted |
| v6 | Fri | Epidemic | 0.738 → **0.744** | Adds a teacher GRU pre-trained on grey-box episodes |
| v7 | Fri | Traffic | 0.759 → **0.792** | GRU only; trees were hurting |
| v7 | Fri | Wildlife | 0.731 → **0.759** | GRU only; trees were hurting |
| v9 | Sat | Wildlife | 0.759 → **0.782** | GRU trained without the max-disagreement run |
| v12 | Sat | Supply chain | 0.697 → **0.781** | New grey-box core (+0.084) |
| v12 | Sat | Power grid | 0.753 → **0.765** | Exact per-observable splice, predicted to four decimals |
| v12 | Sat | Ad auction | 0.864 → **0.868** | Late-weighted fit (first 100 steps × 0.1) |
| v12–v13b | Sat | Reservoir | 0.791 → **0.809** | GRU for water quality |
| v13b | Sat | Epidemic | 0.744 → **0.746** | Teacher GRU on synthetic 2,000-step episodes |
| v15 | Sun | Hospital queue | 0.688 → **0.749** | Grey-box with handover mechanism (+0.061) |
| v15c | Sun | Social contagion | 0.554 → **0.598** | Grey-box refit including a fresh max-disagreement run |
| v18c | Mon | Social contagion | 0.598 → **0.619** | Fixed audience pools, 6-fit ensemble |
| v23 | Mon | Ad auction | 0.868 → **0.894** | Nested segments, priming, rival bidder |
| v23 | Mon | Reservoir | 0.809 → **0.842** | Level-dependent release cap |
| v19d | Mon | Social contagion | 0.619 → **0.638** | Per-observable splice of two ensembles |
| v29 | Tue | Social contagion | 0.638 → **0.672** | Importance-weighted fit + steady-state anchors (+0.033) |
| v31 | Wed | all 10 | → **0.767** mean | Final package, every score exactly as predicted |

</details>

### Simulator budget

| System | Steps spent | Left at close |
|---|---|---|
| Market, social contagion, hospital queue | 2,000 each | 0 |
| Epidemic, wildlife | 1,850 each | 150 |
| Traffic, power grid, supply chain, reservoir, ad auction | 1,700 each | 300 |
| **Total** | **18,200 of 20,000** | |

## What I learned

> **The local judge matters as much as the model.** Most of the week's lost uploads came from trusting a local number that did not track the board. The wins came from finding the judge that did.

**Physics that is visible in the data transfers; physics that is guessed does not.** The reservoir release cap and the ad-auction segments were both read straight off the runs, and both kept **60 to 70% of their local gain** publicly (+0.034 and +0.026). A grey-box predator model for wildlife looked +0.03 to +0.06 better locally and lost **0.052** publicly. A market grey-box gained +0.03 to +0.13 locally and lost 0.02 to 0.05 publicly.

**Match the objective to the scored mixture.** For social contagion I measured 40 × 4,000 scored-like schedules: **49%** of scored steps sit at the all-zero recovery action and **56%** are 50 or more steps after the last control change, while my research runs were mostly transients. The live model was off by up to 15 adopters at the two directly measured fixed points. Re-weighting the fit to the scored regime mix and anchoring it to those fixed points gave the largest single social gain of the event (**+0.033**).

**Calibrate the judge before optimizing it.** Measured on the same upload:

| Local judge | Local Δ | Public Δ | Transfer ratio |
|---|---|---|---|
| **IW-LORO** (importance-weighted leave-one-run-out) | +0.028 | +0.033 | **1.18** |
| LORO | +0.015 | +0.033 | 2.29 |
| Metric-aligned estimate | +0.124 | +0.033 | 0.27 |
| Equilibrium score | +0.388 | +0.033 | 0.09 |

Two later social candidates with identical IW-LORO scored within 0.002 of each other, which confirmed it.

**Know when a system is capped.** Market's missing score is almost all price. Back-testing every local judge against the 11 scored market uploads, the best one correlates +0.59 with the board and its calibration `public = 0.303 × local + 0.348` says a *locally perfect* model would score about **0.65**. Market uploads that moved away from the 5-seed GRU lost **12 times out of 12**, including a model that beat it on every local axis. I stopped spending slots there.

**Seeds are a real effect.** Retraining the same GRU recipe with different seeds moved the market score by about 0.03, so any retrain confounds the change being tested. I isolated changes with exact splices, anchored fine-tunes and restores instead.

<details>
<summary><b>Built or explored, but not shipped</b></summary>

<br />

- Market: grey-box cores with dealer inventory and settlement, a gated fine-tune, a 42-seed GRU pool, denoised targets and a teacher GRU trained on the disclosed episode distribution. All lost or were predicted to lose.
- Social contagion: 17 grey-box cores (pipelines, shared workforce, bridge introductions, credibility, saturating outreach), CMA-ES fitting and an exhaustive per-observable splice search.
- Hospital queue: a mechanism round with more than 40 core variants (fatigue, handover, returning case mix).
- A public-score predictor built from calibrated local judges ([`gt/tools/predict_public.py`](gt/tools/predict_public.py)), with every prediction recorded before the score arrived.

</details>

## Reproducing the results

```bash
git clone https://github.com/vihAan02/Instalily-x-Google-Deepmind-Hackathon.git
cd Instalily-x-Google-Deepmind-Hackathon/gt
python3.12 -m venv .venv && source .venv/bin/activate
pip install numpy scipy scikit-learn joblib torch
```

| What | Command | Needs |
|---|---|---|
| Validate all 10 final forecasters (40 × 4,000 steps, timing, determinism) | `python tools/validate.py -n 40 -t 4000` | numpy, scipy, sklearn, joblib |
| Validate one system | `python tools/validate.py reservoir -n 40 -t 4000` | same |
| Score a forecaster on my recorded runs | `python tools/eval_sub.py reservoir` | same |
| Build an upload ZIP | `python tools/package.py -o uploads/my.zip` | same |
| Cross-validate a GRU | `python modeling/gru.py cv traffic` | torch |

**What cannot be reproduced from this repository:** public-leaderboard scores (the hidden episodes stay with the organizers) and new simulator runs (they need gateway credentials, which are never stored here).

## Repository structure

```
.
├── README.md
├── assets/                    README figures (make_figures.py)
├── toronto26-participant-kit/ organizers' kit, unchanged
└── gt/
    ├── LOG.md                 every upload, prediction and score
    ├── submission/<system>/   final forecaster per system
    ├── candidates/<version>/  experiments, promoted only on a win
    ├── uploads/               every ZIP uploaded, v0 to v31
    ├── modeling/              M1, M2 (GRU), M3 (greybox/), mixes
    ├── experiments/           per-system research rounds
    ├── research/              budget-guarded runner, run designs
    ├── tools/                 validate, package, score, predict
    ├── data/<system>/         every purchased step, resets, plots
    └── docs/<system>/         briefs, scoring context, write-ups
```

## Hackathon

Ground Truth ran from September 22 to 30, 2026 in Toronto, hosted by Instalily with Google DeepMind. I finished in the **Top 12** of the final leaderboard and was invited to present my approach as a finalist.

<br />

<sub>Built for the Instalily × Google DeepMind "Ground Truth" hackathon, Toronto, September 22 to 30, 2026. Not affiliated with or endorsed by Instalily or Google DeepMind.</sub>
