# AEGIS-IDS
**Intelligent Network Threat Detection and Analysis Platform**

AEGIS-IDS is a defensive, research-oriented platform for studying network intrusion detection using supervised learning, anomaly detection, explainable AI, uncertainty estimation, and distribution-shift analysis.

> **Project status:** Research phases 3–16 completed. The platform includes a frozen multiclass classifier, evaluation pipeline, robustness and calibration analyses, explainability experiments, limited external-sample evaluation, feature-semantics auditing, and inference API.

## Research direction

**An Explainable Hybrid Machine Learning Framework for Network Intrusion Detection Under Distribution Shift**

The research investigates multiclass intrusion detection, feature dependence, robustness, explainability, probability calibration, and generalization beyond CIC-IDS2017.

## Implemented capabilities

- CIC-IDS2017 preprocessing, auditing, and group-aware data splitting
- Supervised multiclass classification and baseline comparisons
- Isolation Forest anomaly-detection experiment
- Feature importance, association, and sensitivity analysis
- Synthetic robustness and missing-feature experiments
- Local prediction-sensitivity and classification-error analysis
- Probability calibration and class-conditional reliability analysis
- FastAPI inference API with input validation
- React/TypeScript frontend
- Automated backend tests and reproducible research reports

## Planned research

- Further independent external-dataset evaluation
- Temporal generalization analysis
- Validated hybrid-model comparison
- Operational drift monitoring
- Further explanation and reliability research

## Safety and scope

The platform is intended for defensive analysis of public datasets, synthetic examples, and explicitly authorized network data. It does not perform exploitation, unauthorized scanning, credential attacks, or attack automation.

## Repository structure

```text
aegis-ids/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── models/
│   │   ├── schemas/
│   │   └── services/
│   └── tests/
├── frontend/
│   └── src/
│       ├── charts/
│       ├── components/
│       ├── hooks/
│       ├── layouts/
│       ├── pages/
│       ├── services/
│       ├── types/
│       └── utils/
├── ml/
│   ├── anomaly/
│   ├── calibration/
│   ├── drift/
│   ├── evaluation/
│   ├── explainability/
│   ├── hybrid/
│   ├── preprocessing/
│   └── supervised/
├── models/
├── reports/
├── research/
├── scripts/
├── data/
│   ├── raw/
│   └── processed/
├── requirements.txt
└── README.md
```

## Initial setup

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The initial health endpoint will be available at `http://127.0.0.1:8000/health`, and interactive API documentation at `http://127.0.0.1:8000/docs`.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

## Dataset plan

Start with [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html). Potential later evaluation datasets include [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) and [CSE-CIC-IDS2018](https://www.unb.ca/cic/datasets/ids-2018.html).

Raw datasets and processed dataset files are excluded from Git. The frozen Phase 3 inference model is currently version-controlled so the API can load it; its checksum is recorded in `models/phase3_hist_gradient/model.sha256`. Record dataset provenance, preprocessing choices, split strategy, and experiment configuration.

## Research integrity

- Fit preprocessing only on training data.
- Investigate duplicates and correlated records.
- Do not rely only on random row-level splits.
- Report precision, recall, F1, PR-AUC, false-positive rate, and false-negative rate where appropriate.
- Keep a held-out evaluation set.
- Never invent results, citations, or claims of novelty.
- Distinguish hypotheses from measured findings.

## Current milestone

**Completed:** Research phases 3–16. See `reports/phase14_research_synthesis.md` for the earlier consolidated synthesis, `reports/phase15_external_generalization_report.md` for the limited external evaluation, and the Phase 16 reports for feature-semantics and mapping audits.

**Phase 15:** One sample from CSE-CIC-IDS2018 was evaluated. This is preliminary evidence only; it does not establish generalization to the full dataset or other environments. Observed attack recall was very low, so these results must not be presented as operational detection performance.

**Phase 16:** Feature-name and alias alignment were audited. Matching names or CSV positions do not establish identical feature formulas or extraction semantics. Exact CICFlowMeter versions and several extraction details remain unverified. No causal explanation for the external performance result is established.

## Dataset provenance and attribution

### CIC-IDS2017

The primary research dataset is CIC-IDS2017, developed by the
Canadian Institute for Cybersecurity (CIC).

Official dataset page:
https://www.unb.ca/cic/datasets/ids-2017.html

The project uses labeled network-flow CSV files for defensive
intrusion-detection research.

Required academic attribution:

Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani,
"Toward Generating a New Intrusion Detection Dataset and Intrusion
Traffic Characterization", 4th International Conference on
Information Systems Security and Privacy (ICISSP), 2018.

The downloaded dataset metadata identifies its license as
`other`. The supplied license text requests academic citation
but does not establish a clearly defined permissive redistribution
license. Therefore:

- Raw and processed dataset files are excluded from Git.
- Dataset redistribution is not assumed to be permitted.
- Original dataset attribution is retained.
- Preprocessing manifests and research audit documentation
  may be version-controlled separately.

### Dataset integrity

The project preserves the original downloaded files and performs
preprocessing on separate copies.

All preprocessing operations, dataset statistics, and evaluation
decisions should be documented for reproducibility.


## Final held-out evaluation

Phase 9 was evaluated once on the held-out CIC-IDS2017 test split.

| Metric | Result |
|---|---:|
| Records | 423,558 |
| Classes | 15 |
| Accuracy | 0.993755 |
| Macro F1 | 0.854051 |
| Weighted F1 | 0.993992 |

Minority-class performance remains substantially weaker than overall accuracy suggests. See the Phase 9 and Phase 14 reports.

The held-out test results must not be used for further tuning.

## Research limitations

- External evaluation is limited to one CSE-CIC-IDS2018 sample; broader external generalization remains unestablished.
- Synthetic missingness does not establish real-world robustness.
- Local feature ablation is prediction sensitivity, not causal attribution.
- Aggregate calibration metrics can conceal class-specific overconfidence.
