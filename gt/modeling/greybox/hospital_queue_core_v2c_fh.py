"""hospital_queue grey-box v2c variant: fatigue + handover (see hospital_queue_core_v2c)."""
from hospital_queue_core_v2c import KB, init_state, step, PARAMS as _ALL  # noqa: F401

PARAMS = {k: v for k, v in _ALL.items() if k not in ('r_frac','r_tau','h_r','fu_eff')}
