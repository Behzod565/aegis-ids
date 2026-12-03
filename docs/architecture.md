# Architecture Overview

```text
Public datasets / authorized traffic exports
                  |
                  v
       Data ingestion & validation
                  |
                  v
       Reproducible preprocessing
                  |
          +-------+-------+
          |               |
          v               v
  Supervised models   Anomaly models
          |               |
          +-------+-------+
                  |
                  v
       Hybrid scoring / calibration
                  |
          +-------+-------+
          |               |
          v               v
     Explanations     Drift analysis
          |               |
          +-------+-------+
                  |
                  v
             FastAPI
                  |
                  v
          React dashboard
```

The frontend must display only backend-derived metrics for real analysis. Demo data, if added later, must be explicitly labelled.
