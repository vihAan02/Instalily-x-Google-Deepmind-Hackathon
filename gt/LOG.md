# Upload & budget ledger

Slots: 3 accepted uploads per system per Toronto day, shared by Public + Final. Latest accepted counts (not best).
Finals: open Mon Sep 28 12:00, close Wed Sep 30 12:00 (America/Toronto). Public models do NOT carry into Final.

## Uploads

| Date (Toronto) | Time | Phase | Systems | Zip | Git tag | Slot # | Public score |
|---|---|---|---|---|---|---|---|
| 2026-09-23 | ~22:15 | Public | all 10 | uploads/v1_fm_all10.zip | v1 | 1 | mean 0.597 (see below) |
| 2026-09-23 | ~23:55 | Public | reservoir | uploads/v1.1_reservoir.zip | v1.1 | 2 | reservoir 0.7907 (local 0.82) |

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
| social_contagion | 1400 | 600 | probe 240, recovery_spacing 360, random800 800 |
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

| System | v1 | v1.1 |
|---|---|---|
| ad_auction | 0.5780 |
| epidemic | 0.4722 |
| hospital_queue | 0.6135 |
| market | 0.5641 |
| power_grid | 0.6479 |
| reservoir | 0.6182 | **0.7907** |
| social_contagion | 0.4908 |
| supply_chain | 0.6972 |
| traffic | 0.6755 |
| wildlife | 0.6131 |
| **mean** | **0.5971** | **0.6143** |
