"""hospital_queue grey-box v3c variant: handover only, with the DETERIORATION PATH ACTIVE.

In v2h (the peak model) and in v3, 'pl' is absent from PARAMS, so `det = out_n * (1 - pl)` is identically zero:
the urgent pool U stays empty for every run, and because the chair-admission split is
`tw = ug*U + (1-ug)*R` with U = 0, the **urgent_priority control has exactly no effect** — the peak model
ignores one of its six controls. v3c fits pl (share of out-of-patience patients who leave rather than
deteriorate), h_d (heaviness of a deteriorated patient) and lU (deteriorated patients also leave), which
activates ug: at high ug heavy deteriorated patients are admitted first and clog the chairs/beds (the held-out
queue residual correlates -0.26 with ug, i.e. the model is too low when ug is high), at low ug they wait and
leak away (run 004, ug 0.29, is the only long segment whose observed plateau is below the overflow cap:
271.6 vs the model's 304-322).
"""
from hospital_queue_core_v3 import KB, LAM, init_state, step, PARAMS as _ALL  # noqa: F401

PARAMS = {k: v for k, v in _ALL.items() if k not in ('r_frac','r_tau','h_r','fu_eff','f_eff','f_gain','tau_f')}
