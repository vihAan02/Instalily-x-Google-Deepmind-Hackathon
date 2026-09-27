"""hospital_queue grey-box v2e variant: handover + returns (see hospital_queue_core_v2e)."""
from hospital_queue_core_v2e import KB, init_state, step, PARAMS as _ALL  # noqa: F401

PARAMS = {k: v for k, v in _ALL.items() if k not in ('f_eff','tau_f')}
