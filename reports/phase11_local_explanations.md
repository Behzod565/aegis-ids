# AEGIS-IDS Phase 11 — Local Feature Ablation

## Experimental configuration

- Model: HistGradientBoostingClassifier
- Evaluation split: validation only
- Test split accessed: No
- Model retrained: No
- Features: 77
- Classes: 15
- Examples: 130
- Maximum examples per class: 10
- Reference: training-fitted preprocessing means
- Perturbation: one feature replaced at a time
- Measured quantity: change in original predicted-class probability

## Results

- Correct predictions in sample: 119/130
- Sample accuracy: 0.915385

## Method interpretation

A positive probability change means replacing a feature with its reference value reduced the original predicted-class probability. A negative change means the replacement increased that probability.

These values measure local prediction sensitivity. They are not causal effects, SHAP values, or additive feature contributions.

## Limitations

- Feature replacement can create unrealistic feature combinations.
- Correlated features can distort individual ablation effects.
- A training mean may not represent a realistic observation.
- Explanations depend on the chosen reference values.
- Results apply only to the sampled validation observations.
- No test records were accessed.

## Output files

- `models/phase11_local_explanations/local_explanations.json`
- `models/phase11_local_explanations/local_explanations.csv`
- `reports/phase11_local_explanations.md`
