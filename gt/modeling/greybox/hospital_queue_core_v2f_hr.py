"""hospital_queue grey-box v2f variant: handover + returns (see hospital_queue_core_v2f)."""
from hospital_queue_core_v2f import KB, init_state, step, PARAMS as _ALL  # noqa: F401

PARAMS = {k: v for k, v in _ALL.items() if k not in ('f_eff','f_gain','tau_f')}
