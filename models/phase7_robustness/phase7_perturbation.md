# AEGIS-IDS Phase 7 — Controlled Feature Perturbation

**Model:** Frozen Phase 3 HistGradientBoostingClassifier
**Evaluation:** Validation split only
**Training performed:** No
**Test split accessed:** No

## Methodology

One feature changed per scenario. Four nonnegative numerical features receive relative perturbations. Destination Port is separately set to fixed alternative values. These are synthetic sensitivity tests, not realistic traffic transformations.

## Results

| Scenario | Accuracy | Macro F1 | Weighted F1 | Flip rate |
|---|---:|---:|---:|---:|
| clean | 0.994107 | 0.846026 | 0.994335 | — |
| min_seg_size_forward_minus_5pct | 0.994107 | 0.846026 | 0.994335 | 0.000000 |
| min_seg_size_forward_plus_5pct | 0.994107 | 0.846026 | 0.994335 | 0.000000 |
| min_seg_size_forward_minus_10pct | 0.993845 | 0.854418 | 0.994020 | 0.002205 |
| min_seg_size_forward_plus_10pct | 0.994003 | 0.844679 | 0.994237 | 0.000165 |
| Init_Win_bytes_forward_minus_5pct | 0.994171 | 0.819796 | 0.994289 | 0.001237 |
| Init_Win_bytes_forward_plus_5pct | 0.995087 | 0.828311 | 0.995486 | 0.002984 |
| Init_Win_bytes_forward_minus_10pct | 0.993847 | 0.822610 | 0.993987 | 0.001865 |
| Init_Win_bytes_forward_plus_10pct | 0.991404 | 0.784885 | 0.992334 | 0.007029 |
| Bwd_Packet_Length_Min_minus_5pct | 0.994107 | 0.846026 | 0.994335 | 0.000000 |
| Bwd_Packet_Length_Min_plus_5pct | 0.990001 | 0.848435 | 0.989970 | 0.004838 |
| Bwd_Packet_Length_Min_minus_10pct | 0.994107 | 0.846026 | 0.994335 | 0.000000 |
| Bwd_Packet_Length_Min_plus_10pct | 0.990001 | 0.848435 | 0.989970 | 0.004838 |
| Fwd_IAT_Min_minus_5pct | 0.994088 | 0.848463 | 0.994310 | 0.000238 |
| Fwd_IAT_Min_plus_5pct | 0.994112 | 0.848815 | 0.994344 | 0.000175 |
| Fwd_IAT_Min_minus_10pct | 0.994069 | 0.842356 | 0.994281 | 0.000283 |
| Fwd_IAT_Min_plus_10pct | 0.994142 | 0.841536 | 0.994355 | 0.000335 |
| destination_port_set_80 | 0.941847 | 0.445495 | 0.955469 | 0.059064 |
| destination_port_set_443 | 0.843755 | 0.303622 | 0.788636 | 0.156855 |
| destination_port_set_8080 | 0.794042 | 0.476487 | 0.840848 | 0.205077 |

## Limitations

- Independent feature changes can create implausible feature combinations.
- Fixed port substitutions are sensitivity probes, not attack simulations.
- Results do not establish real-world generalization.
- No model training or test-set evaluation was performed.
