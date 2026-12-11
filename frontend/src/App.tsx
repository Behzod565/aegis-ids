import { useEffect, useMemo, useState } from "react";
import {
  Activity, AlertTriangle, BrainCircuit, ChartNoAxesCombined,
  CheckCircle2, Database, Download, FileCheck2, FileText,
  LayoutDashboard, Network, RefreshCw, Settings, ShieldAlert,
  ShieldCheck, Upload, XCircle, Zap,
} from "lucide-react";

type Page = "Dashboard" | "Threat Detection" | "Analytics" | "AI Explanations" | "Reports" | "Settings";
type Dataset = {
  dataset: string; total_records: number; processed_files: number;
  feature_count: number; class_count: number; attack_class_count: number;
  classes: string[]; splits: { train: number; validation: number; test: number };
  split_method: string; random_state: number;
  audit: { total_records: number; unique_feature_groups: number; conflicting_groups: number; conflicting_records: number };
  integrity: { unassigned_groups: number; conflicting_groups_excluded: number };
};
type ModelInfo = {
  status: string; model: string; model_type: string; feature_count: number;
  class_count: number; feature_names: string[]; classes: string[];
  training_status: string; test_evaluation_status: string;
};
type Prediction = {
  prediction: string; confidence_percent: number;
  top_predictions: { class: string; probability_percent: number }[];
  model: string; disclaimer: string;
};
type Validation = {
  status: string; filename: string; file_size_bytes: number;
  row_count: number; column_count: number; columns: string[];
  preview: Record<string, string>[];
};

const NAV: { label: Page; icon: typeof Activity }[] = [
  { label: "Dashboard", icon: LayoutDashboard },
  { label: "Threat Detection", icon: ShieldAlert },
  { label: "Analytics", icon: ChartNoAxesCombined },
  { label: "AI Explanations", icon: BrainCircuit },
  { label: "Reports", icon: FileText },
  { label: "Settings", icon: Settings },
];

const fmt = (n: number) => new Intl.NumberFormat("en-US").format(n);
const initialReport = `AEGIS-IDS — PHASE 15 EXTERNAL EVALUATION

Dataset: CSE-CIC-IDS2018, March 1, 2018 sample
Records: 331,100
Benign: 238,037
Attack: 93,063

Frozen model: Phase 3 HistGradientBoosting
Accuracy: 0.715657
Balanced accuracy: 0.499724
Attack precision: 0.265076
Attack recall: 0.006565
Attack F1: 0.012814
Specificity: 0.992883
False positive rate: 0.007117

Confusion matrix:
TN: 236,343
FP: 1,694
FN: 92,452
TP: 611

RST/ECE mean-replacement ablation changed zero predictions.
Destination Port mean-replacement changed 2,787 predictions (0.841740%).
Destination Port ablation reduced attack recall and attack F1.

Limitations:
Only one 103 MB sample was evaluated. Results must not be generalized
to the entire CSE-CIC-IDS2018 dataset. Binary label mapping is not a
15-class external evaluation. Distribution shifts do not establish causation.
No model retraining or threshold adjustment was performed.`;

function App() {
  const [page, setPage] = useState<Page>("Dashboard");
  const [api, setApi] = useState(import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000");
  const [apiStatus, setApiStatus] = useState<"checking" | "online" | "offline">("checking");
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [featureJson, setFeatureJson] = useState("");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [predictionError, setPredictionError] = useState("");
  const [validation, setValidation] = useState<Validation | null>(null);
  const [validating, setValidating] = useState(false);
  const [validationError, setValidationError] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);

  const apiBase = api.trim().replace(/\/+$/, "");
  const metrics = useMemo(() => [
    { label: "Dataset records", value: dataset ? fmt(dataset.total_records) : "—", detail: "Processed CIC-IDS2017 records", icon: Database },
    { label: "Input features", value: dataset ? fmt(dataset.feature_count) : "—", detail: "Dataset feature columns", icon: Network },
    { label: "Attack classes", value: dataset ? fmt(dataset.attack_class_count) : "—", detail: "Excluding BENIGN", icon: ShieldCheck },
    { label: "Conflicting records", value: dataset ? fmt(dataset.audit.conflicting_records) : "—", detail: "Integrity audit", icon: AlertTriangle },
  ], [dataset]);

  async function request(path: string, init?: RequestInit) {
    const response = await fetch(`${apiBase}${path}`, init);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail ?? data);
      throw new Error(detail || `HTTP ${response.status}`);
    }
    return data;
  }

  async function refresh() {
    setLoading(true);
    setError("");
    try {
      const [health, summary, modelInfo] = await Promise.all([
        request("/health"), request("/datasets/summary"), request("/inference/model-info"),
      ]);
      setApiStatus(health.status === "ok" ? "online" : "offline");
      setDataset(summary);
      setModel(modelInfo);
      if (!featureJson && modelInfo.feature_names?.length) {
        const template = Object.fromEntries(modelInfo.feature_names.map((name: string) => [name, 0]));
        setFeatureJson(JSON.stringify(template, null, 2));
      }
    } catch (e) {
      setApiStatus("offline");
      setError(e instanceof Error ? e.message : "API request failed.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => { void refresh(); }, []);

  async function runPrediction() {
    setPredicting(true);
    setPrediction(null);
    setPredictionError("");
    try {
      const features = JSON.parse(featureJson);
      if (!features || typeof features !== "object" || Array.isArray(features)) {
        throw new Error("Provide a JSON object containing model features.");
      }
      const result = await request("/inference/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ features }),
      });
      setPrediction(result);
    } catch (e) {
      setPredictionError(e instanceof Error ? e.message : "Prediction failed.");
    } finally {
      setPredicting(false);
    }
  }

  async function validateCsv() {
    if (!selectedFile) return;
    setValidating(true);
    setValidation(null);
    setValidationError("");
    try {
      const body = new FormData();
      body.append("file", selectedFile);
      const result = await request("/datasets/validate", { method: "POST", body });
      setValidation(result);
    } catch (e) {
      setValidationError(e instanceof Error ? e.message : "CSV validation failed.");
    } finally {
      setValidating(false);
    }
  }

  function downloadReport() {
    const blob = new Blob([initialReport], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "aegis-ids-phase15-external-evaluation.txt";
    anchor.click();
    URL.revokeObjectURL(url);
  }

  function Header({ title, subtitle }: { title: string; subtitle: string }) {
    return (
      <div className="page-heading">
        <div><div className="eyebrow">AEGIS-IDS / SECURITY OPERATIONS</div><h1>{title}</h1><p>{subtitle}</p></div>
        <button className="refresh-button" onClick={() => void refresh()} disabled={loading}>
          <RefreshCw size={15} />{loading ? "Refreshing..." : "Refresh API data"}
        </button>
      </div>
    );
  }

  function Panel({ title, subtitle, children, tag }: { title: string; subtitle?: string; children: React.ReactNode; tag?: string }) {
    return <section className="panel">
      <div className="panel-heading"><div><h2>{title}</h2>{subtitle && <p>{subtitle}</p>}</div>{tag && <span className="panel-tag">{tag}</span>}</div>
      {children}
    </section>;
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand"><div className="brand-mark"><ShieldCheck size={27} /></div><div><strong>AEGIS-IDS</strong><span>NETWORK DEFENSE</span></div></div>
        <div className="nav-label">WORKSPACE</div>
        <nav>
          {NAV.map(({ label, icon: Icon }) => (
            <button key={label} className={`nav-item ${page === label ? "active" : ""}`} onClick={() => setPage(label)}>
              <Icon size={18} /><span>{label}</span>
            </button>
          ))}
        </nav>
        <div className={`sidebar-status api-${apiStatus}`}><span className="status-dot" />API status: {apiStatus === "online" ? "Online" : apiStatus === "offline" ? "Offline" : "Checking..."}</div>
      </aside>

      <main className="main-content">
        <header className="topbar"><div className="breadcrumb">Workspace <span>/</span> {page}</div><div className="topbar-right"><span className="environment-tag">LOCAL RESEARCH</span><div className="avatar">A</div></div></header>

        {error && <div className="notice error-notice"><XCircle size={17} /><div><strong>API connection problem</strong><p>{error}</p></div></div>}

        {page === "Dashboard" && <>
          <Header title="Security overview" subtitle="Dataset monitoring and defensive intrusion-detection research." />
          <div className="notice"><span className="notice-dot" /><div><strong>{dataset ? "Dataset connected" : "Waiting for dataset"}</strong><p>{dataset ? `${dataset.dataset} metadata and frozen model information loaded from the API.` : "Check that the backend is running and dataset metadata is available."}</p></div></div>
          <section className="metric-grid">{metrics.map(({ label, value, detail, icon: Icon }) => <article className="metric-card" key={label}><div className="metric-top"><span>{label}</span><Icon size={18} /></div><div className="metric-value">{loading ? "..." : value}</div><div className="metric-detail">{detail}</div></article>)}</section>
          {dataset && <div className="content-grid">
            <Panel title="Dataset information" subtitle="Processed research dataset" tag="CONNECTED"><div className="dataset-details">
              <div><span>Dataset</span><strong>{dataset.dataset}</strong></div><div><span>Processed files</span><strong>{dataset.processed_files}</strong></div>
              <div><span>Feature groups</span><strong>{fmt(dataset.audit.unique_feature_groups)}</strong></div><div><span>Random state</span><strong>{dataset.random_state}</strong></div>
            </div></Panel>
            <Panel title="Data integrity" subtitle="Grouped split audit" tag="AUDITED"><div className="dataset-details">
              <div><span>Conflicting groups</span><strong>{fmt(dataset.audit.conflicting_groups)}</strong></div><div><span>Conflicting records</span><strong>{fmt(dataset.audit.conflicting_records)}</strong></div>
              <div><span>Excluded groups</span><strong>{fmt(dataset.integrity.conflicting_groups_excluded)}</strong></div><div><span>Split method</span><strong>{dataset.split_method}</strong></div>
            </div></Panel>
          </div>}
          {dataset && <Panel title="Dataset partitioning" subtitle="Deterministic train, validation and test split" tag="GROUPED SPLIT"><div className="split-grid">
            {([["Training", dataset.splits.train], ["Validation", dataset.splits.validation], ["Testing", dataset.splits.test]] as const).map(([name, count]) => <div className="split-card" key={name}><span>{name}</span><strong>{fmt(count)}</strong><small>Records</small></div>)}
          </div></Panel>}
          {dataset && <Panel title="Dataset classes" subtitle={`${dataset.class_count} classes including benign traffic`} tag={`${dataset.attack_class_count} ATTACK CLASSES`}><div className="class-list">{dataset.classes.map(c => <span className={`class-chip ${c === "BENIGN" ? "benign" : ""}`} key={c}>{c}</span>)}</div></Panel>}
          <div className="content-grid">
            <Panel title="Frozen model" subtitle="Inference model metadata" tag={model?.status?.toUpperCase() ?? "UNKNOWN"}><div className="dataset-details">
              <div><span>Model</span><strong>{model?.model ?? "Unavailable"}</strong></div><div><span>Estimator</span><strong>{model?.model_type ?? "—"}</strong></div>
              <div><span>Input features</span><strong>{model?.feature_count ?? "—"}</strong></div><div><span>Training status</span><strong>{model?.training_status ?? "—"}</strong></div>
            </div></Panel>
            <Panel title="Detection pipeline" subtitle="Available application capabilities"><div className="pipeline-list">
              {["Dataset metadata API", "CSV structure validation", "Frozen-model inference", "Model probability output", "Research reports"].map((s, i) => <div className="pipeline-item" key={s}><span className="pipeline-number">0{i + 1}</span><span>{s}</span><span className="planned">AVAILABLE</span></div>)}
            </div></Panel>
          </div>
        </>}

        {page === "Threat Detection" && <>
          <Header title="Threat detection" subtitle="Submit a network-flow feature vector to the frozen Phase 3 classifier." />
          <div className="notice"><AlertTriangle size={17} /><div><strong>Research inference only</strong><p>This does not capture live network traffic. The zero-filled template is only a schema template and is not representative traffic. Replace values with a valid measured flow.</p></div></div>
          <Panel title="Network flow analyzer" subtitle="Single-record inference via POST /inference/predict" tag="FROZEN MODEL">
            <div className="model-summary"><span>Model: <strong>{model?.model_type ?? "Loading..."}</strong></span><span>Required features: <strong>{model?.feature_count ?? "—"}</strong></span><span>Classes: <strong>{model?.class_count ?? "—"}</strong></span></div>
            <label className="field-label" htmlFor="feature-json">Feature JSON</label>
            <textarea id="feature-json" className="inference-input" value={featureJson} onChange={e => setFeatureJson(e.target.value)} spellCheck={false} rows={18} placeholder="Load model info to generate the feature template..." />
            <div className="inference-actions"><button className="refresh-button primary-button" onClick={() => void runPrediction()} disabled={predicting || !featureJson.trim()}><Zap size={15} />{predicting ? "Analyzing..." : "Analyze network flow"}</button><button className="secondary-button" onClick={() => { if (model) setFeatureJson(JSON.stringify(Object.fromEntries(model.feature_names.map(n => [n, 0])), null, 2)); }}>Reset template</button><a href={`${apiBase}/docs`} target="_blank" rel="noreferrer">API documentation ↗</a></div>
            {predictionError && <div className="inference-error">{predictionError}</div>}
            {prediction && <div className="prediction-result"><div className="prediction-main"><span>Predicted class</span><strong>{prediction.prediction}</strong><small>Model confidence: {prediction.confidence_percent.toFixed(2)}%</small></div><h3>Top model predictions</h3><div className="prediction-list">{prediction.top_predictions.map(p => <div className="prediction-row" key={p.class}><span>{p.class}</span><strong>{p.probability_percent.toFixed(2)}%</strong></div>)}</div><p className="inference-disclaimer">{prediction.disclaimer}</p></div>}
          </Panel>
          <Panel title="CSV structure validation" subtitle="Validate a CSV file's structure; this does not run model inference." tag="10 MB MAX">
            <div className="upload-row"><label className="file-picker"><Upload size={16} />Choose CSV<input type="file" accept=".csv,text/csv" onChange={e => { setSelectedFile(e.target.files?.[0] ?? null); setValidation(null); setValidationError(""); }} /></label><span>{selectedFile ? `${selectedFile.name} · ${(selectedFile.size / 1024).toFixed(1)} KB` : "No file selected"}</span><button className="refresh-button" onClick={() => void validateCsv()} disabled={!selectedFile || validating}>{validating ? "Validating..." : "Validate CSV"}</button></div>
            {validationError && <div className="inference-error">{validationError}</div>}
            {validation && <div className="validation-result"><div className="success-line"><CheckCircle2 size={17} /> CSV structure validated</div><div className="dataset-details"><div><span>Rows</span><strong>{fmt(validation.row_count)}</strong></div><div><span>Columns</span><strong>{validation.column_count}</strong></div><div><span>File size</span><strong>{fmt(validation.file_size_bytes)} bytes</strong></div><div><span>Filename</span><strong>{validation.filename}</strong></div></div><p className="field-label">Column names</p><div className="class-list">{validation.columns.map(c => <span className="class-chip" key={c}>{c}</span>)}</div><p className="muted-note">Validation checks CSV structure only. It does not train the model, alter the dataset, or perform threat detection.</p></div>}
          </Panel>
        </>}

        {page === "Analytics" && <>
          <Header title="Analytics" subtitle="Dataset composition, split sizes and documented external evaluation." />
          <div className="notice"><ChartNoAxesCombined size={17} /><div><strong>Scope of available analytics</strong><p>The current API exposes dataset metadata and model inference, not live traffic telemetry or historical prediction storage. Charts below summarize known research results, not live monitoring.</p></div></div>
          {dataset && <Panel title="Dataset split distribution" subtitle="Record counts from preprocessing manifest"><div className="split-grid">{([["Training", dataset.splits.train], ["Validation", dataset.splits.validation], ["Testing", dataset.splits.test]] as const).map(([name, count]) => <div className="split-card" key={name}><span>{name}</span><strong>{fmt(count)}</strong><small>{(count / dataset.total_records * 100).toFixed(2)}% of records</small><div className="bar-track"><div className="bar-fill" style={{ width: `${count / dataset.total_records * 100}%` }} /></div></div>)}</div></Panel>}
          <Panel title="External evaluation — CSE-CIC-IDS2018" subtitle="Single 103 MB sample, March 1, 2018" tag="PHASE 15">
            <div className="metric-grid compact-metrics">
              {[["Accuracy","71.57%"],["Balanced accuracy","49.97%"],["Attack precision","26.51%"],["Attack recall","0.66%"],["Attack F1","1.28%"],["Specificity","99.29%"]].map(([k,v]) => <div className="metric-card" key={k}><div className="metric-top">{k}</div><div className="metric-value">{v}</div></div>)}
            </div>
            <h3 className="subheading">Confusion matrix</h3><div className="table-wrap"><table><thead><tr><th>Actual / predicted</th><th>Benign</th><th>Attack</th></tr></thead><tbody><tr><td>Benign</td><td>236,343 (TN)</td><td>1,694 (FP)</td></tr><tr><td>Attack</td><td>92,452 (FN)</td><td>611 (TP)</td></tr></tbody></table></div>
            <p className="muted-note">The external model detected 611 of 93,063 attacks. These results apply only to the evaluated sample and must not be generalized to the complete CSE-CIC-IDS2018 dataset.</p>
          </Panel>
        </>}

        {page === "AI Explanations" && <>
          <Header title="AI explanations" subtitle="Model behavior, interpretability evidence and explanation limitations." />
          <div className="notice"><BrainCircuit size={17} /><div><strong>No live explanation endpoint is currently implemented</strong><p>The backend exposes prediction probabilities but does not expose SHAP values or per-request feature attribution. The research findings below are documented experiments, not newly generated explanations.</p></div></div>
          <Panel title="Available model output" subtitle="Information returned by the inference endpoint"><div className="dataset-details">
            <div><span>Predicted class</span><strong>Highest-probability model class</strong></div><div><span>Confidence</span><strong>Maximum class probability</strong></div><div><span>Top predictions</span><strong>Five highest class probabilities</strong></div><div><span>Feature attribution</span><strong>Not exposed by API</strong></div>
          </div></Panel>
          <Panel title="Phase 11 — Local feature sensitivity" subtitle="Documented research experiment" tag="COMPLETED">
            <p className="body-copy">The experiment replaced one input feature at a time with a training-fitted preprocessing mean and measured the change in the model's predicted-class probability. This is a reference-dependent sensitivity analysis, not a causal explanation or SHAP attribution.</p>
            <div className="dataset-details"><div><span>Evaluated examples</span><strong>130</strong></div><div><span>Features perturbed</span><strong>77</strong></div><div><span>Total perturbations</span><strong>10,010</strong></div><div><span>Interpretation</span><strong>Prediction sensitivity</strong></div></div>
          </Panel>
          <Panel title="Phase 13 — Error analysis" subtitle="Documented validation-set error investigation" tag="COMPLETED">
            <p className="body-copy">Five confusion pairs were investigated using feature-cohort comparisons. The results identify associations between feature distributions and errors; they do not prove that a feature caused a misclassification.</p>
            <div className="class-list">{["BENIGN → Bot","BENIGN → DoS Hulk","Brute Force → XSS","XSS → Brute Force","PortScan → BENIGN"].map(x => <span className="class-chip" key={x}>{x}</span>)}</div>
          </Panel>
        </>}

        {page === "Reports" && <>
          <Header title="Research reports" subtitle="Documented evaluation results and downloadable project summary." />
          <Panel title="Phase 15 — External generalization" subtitle="CSE-CIC-IDS2018 sample evaluation" tag="REPORT">
            <div className="report-card"><div className="report-icon"><FileText size={24} /></div><div><strong>External dataset evaluation</strong><p>Frozen-model binary evaluation, confusion matrix, feature ablations and limitations.</p><small>331,100 records · March 1, 2018 sample</small></div><button className="refresh-button" onClick={downloadReport}><Download size={15} />Download summary</button></div>
            <div className="dataset-details"><div><span>Attack recall</span><strong>0.6565%</strong></div><div><span>Attack F1</span><strong>0.012814</strong></div><div><span>RST/ECE changed predictions</span><strong>0</strong></div><div><span>Port ablation changed predictions</span><strong>2,787</strong></div></div>
          </Panel>
          <Panel title="Research integrity" subtitle="Interpretation requirements"><div className="pipeline-list">
            {["Model remained frozen during external evaluation","No threshold tuning on external sample","Phase 9 held-out test was not reused","Single sample is not the full external dataset","Feature shifts do not prove causation"].map((s,i) => <div className="pipeline-item" key={s}><CheckCircle2 size={16} /><span>{s}</span><span className="planned">DOCUMENTED</span></div>)}
          </div></Panel>
          <Panel title="Local report files" subtitle="Reports are stored in the project repository"><div className="dataset-details"><div><span>Phase 15 report</span><strong>reports/phase15_external_generalization_report.md</strong></div><div><span>Feature audit</span><strong>reports/phase15_feature_distribution_shift.csv</strong></div><div><span>Phase 14 synthesis</span><strong>reports/phase14_research_synthesis.md</strong></div><div><span>API documentation</span><strong><a href={`${apiBase}/docs`} target="_blank" rel="noreferrer">Open Swagger UI ↗</a></strong></div></div></Panel>
        </>}

        {page === "Settings" && <>
          <Header title="Settings" subtitle="Local API connection, model metadata and system diagnostics." />
          <Panel title="API connection" subtitle="Configure the backend address"><label className="field-label" htmlFor="api-url">Backend base URL</label><input id="api-url" className="text-input" value={api} onChange={e => setApi(e.target.value)} placeholder="http://127.0.0.1:8000" /><div className="inference-actions"><button className="refresh-button" onClick={() => void refresh()} disabled={loading}><RefreshCw size={15} />Test connection</button><span className={`connection-label ${apiStatus}`}>{apiStatus.toUpperCase()}</span></div><p className="muted-note">The API address is held in the current page state. Refreshing the browser restores the default local address.</p></Panel>
          <Panel title="Model information" subtitle="Retrieved from GET /inference/model-info" tag={model?.status?.toUpperCase() ?? "UNKNOWN"}><div className="dataset-details">
            <div><span>Model identifier</span><strong>{model?.model ?? "Unavailable"}</strong></div><div><span>Estimator</span><strong>{model?.model_type ?? "—"}</strong></div><div><span>Feature count</span><strong>{model?.feature_count ?? "—"}</strong></div><div><span>Class count</span><strong>{model?.class_count ?? "—"}</strong></div><div><span>Training status</span><strong>{model?.training_status ?? "—"}</strong></div><div><span>Test evaluation</span><strong>{model?.test_evaluation_status ?? "—"}</strong></div>
          </div></Panel>
          <Panel title="Dataset validation" subtitle="Validate CSV structure using the backend endpoint" tag="AVAILABLE"><p className="body-copy">CSV validation accepts files up to 10 MB and checks UTF-8 encoding, headers, duplicate columns and row structure. It does not import data into the training pipeline.</p><button className="secondary-button" onClick={() => setPage("Threat Detection")}><FileCheck2 size={15} />Open CSV validator</button></Panel>
        </>}

        <footer>AEGIS-IDS <span>·</span> Defensive research platform <span>·</span> v0.1.0</footer>
      </main>
    </div>
  );
}

export default App;
