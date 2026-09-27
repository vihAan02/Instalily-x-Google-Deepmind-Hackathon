"""hospital_queue grey-box v2g variant: handover + returns (see hospital_queue_core_v2g)."""
from hospital_queue_core_v2g import KB, LAM, init_state, step, PARAMS as _ALL  # noqa: F401

PARAMS = {k: v for k, v in _ALL.items() if k not in ('f_eff','f_gain','tau_f')}
