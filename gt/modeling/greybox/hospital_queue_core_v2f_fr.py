"""hospital_queue grey-box v2f variant: fatigue + returns (see hospital_queue_core_v2f)."""
from hospital_queue_core_v2f import KB, init_state, step, PARAMS as _ALL  # noqa: F401

PARAMS = {k: v for k, v in _ALL.items() if k not in ('o_eff','tau_o','f_gain')}
