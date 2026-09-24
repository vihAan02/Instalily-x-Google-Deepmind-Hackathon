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
| epidemic | 1400 | 600 | probe 240, recovery_spacing 360, random800 800 |
| market | 1400 | 600 | probe 240, recovery_spacing 360, random800 800 |
| traffic | 1400 | 600 | probe 240, recovery_spacing 360, random800 800 |
| power_grid | 1400 | 600 | probe 240, recovery_spacing 360, random800 800 |
| supply_chain | 1400 | 600 | probe 240, recovery_spacing 360, random800 800 |
| wildlife | 1400 | 600 | probe 240, recovery_spacing 360, random800 800 |
| reservoir | 1400 | 600 | probe 240, recovery_spacing 360, random800 800 |
| ad_auction | 1400 | 600 | probe 240, recovery_spacing 360, random800 800 |
| social_contagion | 1700 | 300 | + sustain300 (Thu 00:36): A saturates ~240, models said ~195 |
| hospital_queue | 1400 | 600 | probe 240, recovery_spacing 360, random800 800 |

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
