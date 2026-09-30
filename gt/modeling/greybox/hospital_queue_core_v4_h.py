"""hospital_queue grey-box v4 variant: handover only, deterioration path off (see hospital_queue_core_v4)."""
from hospital_queue_core_v4 import KB, LAM, init_state, step, PARAMS as _ALL  # noqa: F401

PARAMS = {k: v for k, v in _ALL.items() if k not in ('pl', 'h_d', 'g_d', 'lU', 'r_frac','r_tau','h_r','g_r','fu_eff','f_eff','f_gain','tau_f')}
