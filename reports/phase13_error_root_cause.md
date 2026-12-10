# Phase 13 — Feature-Level Error Root-Cause Investigation

## Methodology

- Frozen Phase 3 model.
- Validation split only.
- No retraining or calibration.
- Test split not accessed.
- All 77 features inspected.
- Reservoir sampling cap: 5,000 rows per cohort.
- Missing values are reported, not silently imputed for profiling.
- Robust effect size is median difference divided by pooled IQR; undefined when pooled IQR is zero.
- This is descriptive analysis, not causal attribution.

## Cohort sizes

| Actual → predicted | Error population | Error sample | Correct population | Correct sample |
|---|---:|---:|---:|---:|
| BENIGN -> Bot | 402 | 402 | 339484 | 5000 |
| BENIGN -> DoS Hulk | 404 | 404 | 339484 | 5000 |
| Web Attack - Brute Force -> Web Attack - XSS | 66 | 66 | 160 | 160 |
| Web Attack - XSS -> Web Attack - Brute Force | 51 | 51 | 47 | 47 |
| PortScan -> BENIGN | 937 | 937 | 22737 | 5000 |

## Largest feature differences

### BENIGN → Bot

| Feature | Error median | Correct median | Median difference | Robust effect | Missing-rate difference |
|---|---:|---:|---:|---:|---:|
| Destination Port | 49184 | 80 | 49104 | 2.18711 | 0 |
| URG Flag Count | 1 | 0 | 1 | 2 | 0 |
| Fwd Packet Length Mean | 6 | 37 | -31 | -1.22772 | 0 |
| Avg Fwd Segment Size | 6 | 37 | -31 | -1.22772 | 0 |
| Packet Length Mean | 6 | 59.6095 | -53.6095 | -1.13994 | 0 |
| Average Packet Size | 9 | 75.5 | -66.5 | -1.10833 | 0 |
| Fwd Packet Length Max | 6 | 40 | -34 | -1.0625 | 0 |
| Init_Win_bytes_backward | 254 | -1 | 255 | 1.03239 | 0 |
| ACK Flag Count | 1 | 0 | 1 | 1 | 0 |
| act_data_pkt_fwd | 0 | 1 | -1 | -1 | 0 |
| Bwd Packet Length Mean | 6 | 79 | -73 | -0.993197 | 0 |
| Avg Bwd Segment Size | 6 | 79 | -73 | -0.993197 | 0 |
| Bwd Packet Length Max | 6 | 87 | -81 | -0.915254 | 0 |
| Max Packet Length | 6 | 94 | -88 | -0.830189 | 0 |
| Total Length of Fwd Packets | 6 | 68 | -62 | -0.805195 | 0 |
### BENIGN → DoS Hulk

| Feature | Error median | Correct median | Median difference | Robust effect | Missing-rate difference |
|---|---:|---:|---:|---:|---:|
| Total Backward Packets | 0 | 2 | -2 | -4 | 0 |
| Subflow Bwd Packets | 0 | 2 | -2 | -4 | 0 |
| ACK Flag Count | 1 | 0 | 1 | 2 | 0 |
| Down/Up Ratio | 0 | 1 | -1 | -2 | 0 |
| min_seg_size_forward | 32 | 20 | 12 | 2 | 0 |
| Fwd Packet Length Mean | 0 | 37 | -37 | -1.66292 | 0 |
| Avg Fwd Segment Size | 0 | 37 | -37 | -1.66292 | 0 |
| Fwd IAT Min | 207.5 | 3 | 204.5 | 1.46726 | 0 |
| Fwd Packet Length Max | 0 | 40 | -40 | -1.37931 | 0 |
| Bwd Header Length | 0 | 40 | -40 | -1.33333 | 0 |
| Average Packet Size | 0 | 75.5 | -75.5 | -1.32456 | 0 |
| Packet Length Mean | 0 | 59.6095 | -59.6095 | -1.31547 | 0 |
| Flow IAT Min | 207.5 | 4 | 203.5 | 1.29206 | 0 |
| Bwd Packet Length Mean | 0 | 79 | -79 | -1.07483 | 0 |
| Avg Bwd Segment Size | 0 | 79 | -79 | -1.07483 | 0 |
### Web Attack - Brute Force → Web Attack - XSS

| Feature | Error median | Correct median | Median difference | Robust effect | Missing-rate difference |
|---|---:|---:|---:|---:|---:|
| Flow Duration | 5.42625e+06 | 5.72885e+06 | -302598 | -0.67961 | 0 |
| Fwd Packets/s | 0.552868 | 0.528191 | 0.0246766 | 0.468156 | 0 |
| Fwd IAT Total | 5.42625e+06 | 5.6377e+06 | -211450 | -0.392486 | 0 |
| Flow IAT Min | 126 | 115 | 11 | 0.279365 | 0 |
| Flow IAT Max | 5.42537e+06 | 5.55411e+06 | -128740 | -0.225892 | 0 |
| Fwd IAT Max | 5.42537e+06 | 5.55411e+06 | -128740 | -0.214518 | 0 |
| Flow Packets/s | 0.737157 | 0.720071 | 0.0170861 | 0.204225 | 0 |
| Fwd IAT Min | 881 | 861 | 20 | 0.135249 | 0 |
| Flow IAT Mean | 1.80875e+06 | 1.85167e+06 | -42919 | -0.134763 | 0 |
| Flow IAT Std | 3.13208e+06 | 3.2064e+06 | -74322.7 | -0.130673 | 0 |
| Fwd IAT Std | 3.83569e+06 | 3.92671e+06 | -91020.2 | -0.118826 | 0 |
| Fwd IAT Mean | 2.71312e+06 | 2.7775e+06 | -64378.5 | -0.096096 | 0 |
| Bwd Packets/s | 0.184289 | 0.180018 | 0.00427152 | 0.0559462 | 0 |
| Init_Win_bytes_backward | 28960 | 28960 | 0 | 0 | 0 |
| Destination Port | 80 | 80 | 0 | N/A | 0 |
### Web Attack - XSS → Web Attack - Brute Force

| Feature | Error median | Correct median | Median difference | Robust effect | Missing-rate difference |
|---|---:|---:|---:|---:|---:|
| Fwd IAT Std | 3.87102e+06 | 3.7453e+06 | 125712 | 0.484609 | 0 |
| Flow IAT Std | 3.16088e+06 | 3.05828e+06 | 102596 | 0.484426 | 0 |
| Flow IAT Max | 5.47517e+06 | 5.29754e+06 | 177621 | 0.484242 | 0 |
| Fwd IAT Max | 5.47517e+06 | 5.29754e+06 | 177621 | 0.484242 | 0 |
| Flow IAT Mean | 1.8253e+06 | 1.76614e+06 | 59153 | 0.483874 | 0 |
| Fwd IAT Mean | 2.73794e+06 | 2.64922e+06 | 88729.5 | 0.483874 | 0 |
| Flow Packets/s | 0.730475 | 0.75494 | -0.0244656 | -0.482175 | 0 |
| Fwd Packets/s | 0.547856 | 0.566205 | -0.0183492 | -0.482175 | 0 |
| Fwd IAT Total | 5.47589e+06 | 5.32565e+06 | 150239 | 0.40622 | 0 |
| Bwd Packets/s | 0.182619 | 0.18777 | -0.00515176 | -0.403421 | 0 |
| Flow Duration | 5.47589e+06 | 5.35544e+06 | 120453 | 0.320502 | 0 |
| Fwd IAT Min | 868 | 886 | -18 | -0.157549 | 0 |
| Flow IAT Min | 126 | 125 | 1 | 0.0296296 | 0 |
| Destination Port | 80 | 80 | 0 | N/A | 0 |
| Total Fwd Packets | 3 | 3 | 0 | N/A | 0 |
### PortScan → BENIGN

| Feature | Error median | Correct median | Median difference | Robust effect | Missing-rate difference |
|---|---:|---:|---:|---:|---:|
| Flow IAT Min | 91 | 45 | 46 | 3.06667 | 0 |
| Flow Duration | 91 | 45 | 46 | 2.96774 | 0 |
| Flow IAT Mean | 91 | 45 | 46 | 2.96774 | 0 |
| Flow IAT Max | 91 | 45 | 46 | 2.96774 | 0 |
| Flow Packets/s | 21978 | 44444.4 | -22466.4 | -2.45756 | 0.00600342 |
| Fwd Packets/s | 10989 | 21980.7 | -10991.7 | -2.40471 | 0 |
| Bwd Packets/s | 10989 | 21980.7 | -10991.7 | -2.40471 | 0 |
| Total Length of Fwd Packets | 2 | 0 | 2 | 2 | 0 |
| Fwd Packet Length Max | 2 | 0 | 2 | 2 | 0 |
| Fwd Packet Length Min | 2 | 0 | 2 | 2 | 0 |
| Fwd Packet Length Mean | 2 | 0 | 2 | 2 | 0 |
| Fwd Header Length | 24 | 40 | -16 | -2 | 0 |
| Min Packet Length | 2 | 0 | 2 | 2 | 0 |
| Packet Length Mean | 3.33333 | 2 | 1.33333 | 2 | 0 |
| Packet Length Std | 2.3094 | 3.4641 | -1.1547 | -2 | 0 |

## Interpretation limitations

- Feature differences do not establish causality.
- Correlated features can produce overlapping explanations.
- CIC-IDS2017 patterns may reflect dataset collection artifacts.
- Reservoir samples are capped and do not replace population-level tests.
- Large robust effects should be investigated, not automatically removed.

## Integrity

- Model retrained: No
- Model modified: No
- Calibration fitted: No
- Test split accessed: No

Elapsed seconds: 250.23
