"""hospital_queue grey-box v3L variant: v3_h (handover only) with a LEAN wait estimate.

Across the 6 LORO folds of v3_h the stage weights wu/wa/wbk/wtq are unidentified (wa ranges 0.002-0.879,
wtq 0.044-0.978) while kw 1.56-2.27, aw 0.039-0.055, wbd 0.51-0.74 and q0 1.97-3.55 are stable; and on the
frozen-pool judge the one-weight form scored 0.755 against 0.757 for all five. So v3L keeps only the bed weight
and fixes the other four at 1.0 - four fewer parameters for the same fit.
"""
from hospital_queue_core_v3 import KB, LAM, init_state, step, PARAMS as _ALL  # noqa: F401

PARAMS = {k: v for k, v in _ALL.items()
          if k not in ('lU', 'pl', 'h_d', 'wu', 'wa', 'wbk', 'wtq',
                       'r_frac', 'r_tau', 'h_r', 'fu_eff', 'f_eff', 'f_gain', 'tau_f')}
