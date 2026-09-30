"""hospital_queue grey-box v3 variant: fatigue + returning case mix (see hospital_queue_core_v3)."""
from hospital_queue_core_v3 import KB, LAM, init_state, step, PARAMS as _ALL  # noqa: F401

PARAMS = {k: v for k, v in _ALL.items() if k not in ('lU', 'pl', 'h_d', 'o_eff','tau_o')}
