# E13 drift detection (EXP-113-final, final)

Data: anonymized e-commerce transactions released by Vesta for the IEEE-CIS competition. Monitored days 128-182, injected drifts start on day 155. Delay in days (inf = missed by the last day); false alarms per observed day (no extrapolation).

Parity (seed models vs stored EXP-009 validation scores): seed 0 0.0e+00, seed 1 0.0e+00, seed 2 0.0e+00, seed 3 0.0e+00, seed 4 0.0e+00

| scenario | detector | median delay (days) | missed seeds | false alarms per day |
|---|---|---|---|---|
| none | feature_psi | - | - | 1.000 |
| none | feature_ks | - | - | 1.000 |
| none | score_psi | - | - | 0.000 |
| none | disagreement | - | - | 0.000 |
| none | adwin_L0 | - | - | 0.215 |
| none | adwin_L7 | - | - | 0.200 |
| none | adwin_L30 | - | - | 0.058 |
| none | adwin_L60 | - | - | 0.000 |
| none | page_hinkley_L0 | - | - | 0.018 |
| none | page_hinkley_L7 | - | - | 0.018 |
| none | page_hinkley_L30 | - | - | 0.004 |
| none | page_hinkley_L60 | - | - | 0.000 |
| amount_shift | feature_psi | 0.0 | 0 | 1.000 |
| amount_shift | feature_ks | 0.0 | 0 | 1.000 |
| amount_shift | score_psi | inf | 5 | 0.000 |
| amount_shift | disagreement | inf | 5 | 0.000 |
| amount_shift | adwin_L0 | 6.0 | 0 | 0.119 |
| amount_shift | adwin_L7 | 13.0 | 0 | 0.119 |
| amount_shift | adwin_L30 | 6.0 | 0 | 0.000 |
| amount_shift | adwin_L60 | inf | 5 | 0.000 |
| amount_shift | page_hinkley_L0 | 15.0 | 0 | 0.007 |
| amount_shift | page_hinkley_L7 | 22.0 | 0 | 0.007 |
| amount_shift | page_hinkley_L30 | inf | 4 | 0.000 |
| amount_shift | page_hinkley_L60 | inf | 5 | 0.000 |
| new_email_domain | feature_psi | 0.0 | 0 | 1.000 |
| new_email_domain | feature_ks | 0.0 | 0 | 1.000 |
| new_email_domain | score_psi | inf | 5 | 0.000 |
| new_email_domain | disagreement | inf | 5 | 0.000 |
| new_email_domain | adwin_L0 | 6.0 | 0 | 0.119 |
| new_email_domain | adwin_L7 | 13.0 | 0 | 0.119 |
| new_email_domain | adwin_L30 | 6.0 | 0 | 0.000 |
| new_email_domain | adwin_L60 | inf | 5 | 0.000 |
| new_email_domain | page_hinkley_L0 | 9.0 | 0 | 0.007 |
| new_email_domain | page_hinkley_L7 | 16.0 | 0 | 0.007 |
| new_email_domain | page_hinkley_L30 | inf | 4 | 0.000 |
| new_email_domain | page_hinkley_L60 | inf | 5 | 0.000 |
| velocity_mimicry | feature_psi | 0.0 | 0 | 1.000 |
| velocity_mimicry | feature_ks | 0.0 | 0 | 1.000 |
| velocity_mimicry | score_psi | inf | 5 | 0.000 |
| velocity_mimicry | disagreement | inf | 5 | 0.000 |
| velocity_mimicry | adwin_L0 | 6.0 | 0 | 0.119 |
| velocity_mimicry | adwin_L7 | 13.0 | 0 | 0.119 |
| velocity_mimicry | adwin_L30 | 6.0 | 0 | 0.000 |
| velocity_mimicry | adwin_L60 | inf | 5 | 0.000 |
| velocity_mimicry | page_hinkley_L0 | 15.0 | 1 | 0.007 |
| velocity_mimicry | page_hinkley_L7 | 22.0 | 1 | 0.007 |
| velocity_mimicry | page_hinkley_L30 | inf | 4 | 0.000 |
| velocity_mimicry | page_hinkley_L60 | inf | 5 | 0.000 |

## H4 (feature PSI vs ADWIN, L = 30)

PSI earlier on 3 of 3 drifts; false alarms per day on the no-injection scenario: PSI 1.000, ADWIN 0.058. **H4 supported: False** (descriptive evidence, no p-value; D260).

- amount_shift: PSI 0.0, ADWIN 6.0
- new_email_domain: PSI 0.0, ADWIN 6.0
- velocity_mimicry: PSI 0.0, ADWIN 6.0

## Five-view MVAF disagreement, no injection (descriptive)

Reference: crossfit_2 views (fitted on days 1-90), days 91-120. Alarm days: none; false alarms per observed day 0.000. The reference and monitored views are different model sets (D265).
