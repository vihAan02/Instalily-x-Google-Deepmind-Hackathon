# market, Tue: where the score actually is, and why 0.75 is not reachable from here

0 simulator steps left for market (data/market/ledger.json), so everything below is local: runs 001-006,
the 11 publicly scored market uploads, and the calibrated sigma (proxy x 0.359 -> price 2.74, volume 1.81, depth 8.68).

## 1. The whole gap is price, and it is not a noise floor

Lag-1 autocorrelation of first differences inside constant-control segments: price -0.479, depth -0.355,
volume +0.330. Price noise is therefore **measurement** noise (-0.5 = pure), std 0.32 = 0.12 sigma, not process
noise, so the underlying path is deterministic and a perfect model would score ~0.91 on price.

v4 (the public best, 0.6457) per observable, calibrated sigma:

| run | mean | price | volume | depth |
|---|---|---|---|---|
| 001-004 (its training runs) | 0.94-0.95 | 0.90-0.91 | 0.96-0.98 | 0.95-0.96 |
| 005 (fresh reset, rate-only) | 0.619 | **0.292** | 0.800 | 0.765 |
| 006 (fresh reset, rate-only) | 0.580 | **0.210** | 0.852 | 0.678 |

The public 0.6457 is consistent with price ~0.35, volume ~0.82, depth ~0.77 (the v15 volume-only splice, which moved
the public score by -0.0093 = -0.028 on volume alone, pins volume near 0.8 rather than near 0.95). **Price carries
~0.55 of recoverable score; volume and depth carry ~0.1 each.**

On 005/006 v4 makes the same mistake twice: it *rises* ~+5 in the first 10 steps while the truth falls, then falls at
half the true rate. The error is created in the first 10 steps of an unseen initial condition and never recovers.

## 2. Every scored model shares one large error

Pairwise scoring of the 11 uploads against each other on 24 x 4,000-step eval-like episodes (experiments/mk_bank.py):
mean agreement 0.756 (= 0.32 sigma apart) while their mean public score is 0.613 (= 0.63 sigma from truth). The truth
sits about twice as far from the whole bank as the bank's members sit from each other, i.e. **there is a common bias
no reshuffling inside the family can remove**. Across-bank spread per observable: price 1.09 sigma, depth 0.26,
volume 0.09 (volume is settled; price is where the models disagree *and* where they are all wrong).

## 3. No local statistic ranks market models the way the board does

experiments/mk_bank_runs.py extracts each scored upload and scores it on our six runs:

| statistic | spearman vs public (n=10) |
|---|---|
| all six runs | +0.53 |
| eval-like steps only | +0.59 |
| runs 005+006 | **-0.09** |
| 005+006, price only | **-0.11** |

The statistic that looks most like generalisation (score on the two fresh-reset runs) is uninformative: v21 leads it
at 0.876 and placed 4th publicly; v4 is near the bottom at 0.600 and placed 1st. Calibrating the best statistic,
`public = 0.303*eval + 0.348`, residual sd 0.0176, R2 0.49.

**That calibration is the answer to the 0.75 target.** A locally *perfect* model (eval = 1.0) maps to a predicted
public 0.65. Reaching 0.75 would need eval = 1.33, which does not exist. The saturation is the same fact as section 2:
our runs do not contain what the scored episodes charge us for.

## 4. Three new cores, and what they cost

Harness: experiments/mk_lab.py (ad_auction's recipe: bounded LSQ on the unit cube, multi-start, cauchy loss),
judges `loro` and `s14` (fit runs 001-004 only, so 005/006 are structural holdouts for the model *and* for v4).
Long-run check: experiments/mk_core_long.py. Anchor data: experiments/mk_anchor.py (v4's own forecasts on 4
constant-control and 4 eval-like 800-step schedules).

Mechanisms taken from the data, not from the brief alone:
* price keeps moving 10-20 steps after a policy changes (002 at t=115 and t=180) -> two-stage order pipeline;
* the first pulse after a reset moves price 24-27 units, later pulses in the same run 4-6 -> a finite, slowly
  replenishing working-cash stock gates execution;
* 004 applies the pulse at t=0, taxing the opening burst, and its 200-step pulse moves price only -14 while 002's
  identical pulse 30 steps later moves it -12.6 in 35 steps -> the tax leaks cash out of the burst;
* after a rate-only pulse price does not recover (006 flat 78-80, then falling again), after a taxed pulse it
  recovers at +0.08..+0.25/step -> trades reprice the fundamental unless the tax blocks repricing (p2/p3), and/or
  tax-gated trend followers damp reversion.

| core | s14 in-sample 001-004 | s14 holdout 005+006 | holdout price | sustained rate-only price at t=800 |
|---|---|---|---|---|
| v4 (GRU5) | 0.94-0.95 | 0.600 | 0.251 | 71.1 (publicly validated: v21 moved it down, lost 0.014) |
| market_core (v12) | 0.77-0.89 | 0.732 | 0.622 | 58.7 |
| market_core_p1 (capacity, fixed fundamental) | 0.73-0.86 | 0.558 | 0.236 | diverges (gm > 1 makes the trend term self-amplify; price -> -100 on 006) |
| market_core_p2 (adaptive fundamental, gm <= 0.9) | 0.78-0.84 | 0.656 | 0.478 | 30.8 |
| market_core_p3 (p2 + bounded permanent rate shift) | 0.78-0.83 | 0.653 | 0.471 | 27.6 |
| p3 with the v4 anchor at weight 0.15 | 0.73-0.83 | 0.630 | 0.435 | - |

Two findings worth keeping:
* **The trade-off is structural.** Blending p3's price into v4 (experiments/mk_splice.py) raises the structural
  holdout monotonically (price 0.251 -> 0.471 at w=1) and lowers the eval-like statistic monotonically
  (0.889 -> 0.869). Since eval-like is the statistic that correlates with the board and 005/006 is the one that does
  not, every blend weight predicts a *worse* public score. No weight dominates v4.
* **Anchoring to v4 does not rescue a grey-box here** (unlike the GRU fine-tune in gru_ft.py): at weight 0.15 the fit
  gets worse on the real runs *and* keeps a low rate-only asymptote, because the core cannot satisfy 005/006's fast
  fall and v4's level at the same time with this structure.

## 5. The one candidate that dominates v4 on every measurable axis

Not a mechanism change - pure seed-variance reduction, already built and validated:

| model | all 6 runs | eval-like | 005+006 | in-sample | predicted public |
|---|---|---|---|---|---|
| v4 (5 seeds) | 0.892 | 0.889 | 0.600 | 0.944 | 0.6457 (actual) |
| **gru42** (uploads/v21b_market-gru42.zip, 42 v4-recipe seeds) | 0.896 | 0.891 | 0.616 | 0.945 | 0.6457 + 0.00..+0.02 |
| gru3_s234 (uploads/v22b_market-gru3-seeds234.zip) | 0.893 | 0.891 | 0.604 | 0.944 | ~0.6457 |

Consistent with the earlier seed study (random k-seed means on unseen runs: k=5 0.607, k=20 0.615, k=30 0.616,
saturating ~20). Seed averaging is the only market effect in the whole log that is a variance reduction rather than a
bet on an unidentified mechanism, and v4's own 5-seed draw scores 0.600 against the 42-seed 0.616.

## 6. What would actually unlock price

Simulator steps in the regimes that decide it, which market no longer has:
* a **long sustained rate-only hold** (>= 300 steps) to pin the asymptote that separates v4 (71) from every grey-box
  (27-59). This single number is worth more than any refit: it is ~15% of scored steps at 1-5 sigma of price error.
* a **rate-only segment entered mid-episode** after a taxed pulse, to separate "reset-state" from "depleted-state"
  response - the confound that made v21 lose.
