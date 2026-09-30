"""hospital_queue grey-box v3 variant: handover only (see hospital_queue_core_v3)."""
from hospital_queue_core_v3 import KB, LAM, init_state, step, PARAMS as _ALL  # noqa: F401

PARAMS = {k: v for k, v in _ALL.items() if k not in ('lU', 'pl', 'h_d', 'r_frac','r_tau','h_r','fu_eff','f_eff','f_gain','tau_f')}
