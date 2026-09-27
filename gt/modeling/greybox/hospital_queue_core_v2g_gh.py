"""hospital_queue grey-box v2g variant: fatigue on overtime gain + handover (see hospital_queue_core_v2g)."""
from hospital_queue_core_v2g import KB, LAM, init_state, step, PARAMS as _ALL  # noqa: F401

PARAMS = {k: v for k, v in _ALL.items() if k not in ('r_frac','r_tau','h_r','fu_eff','f_eff')}
