"""hospital_queue grey-box v4c variant: handover + returning case mix, deterioration path ACTIVE (pl/h_d/g_d/lU fitted, so
urgent_priority finally has an effect). See hospital_queue_core_v4 and hospital_queue_core_v3c_h."""
from hospital_queue_core_v4 import KB, LAM, init_state, step, PARAMS as _ALL  # noqa: F401

PARAMS = {k: v for k, v in _ALL.items() if k not in ('f_eff','f_gain','tau_f')}
