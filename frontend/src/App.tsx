import {
  Activity,
  BrainCircuit,
  ChartNoAxesCombined,
  FileText,
  LayoutDashboard,
  Network,
  Settings,
  ShieldCheck,
  Database,
  Layers3,
  AlertTriangle,
  RefreshCw,
} from "lucide-react";
import { useEffect, useState } from "react";

const API = "http://127.0.0.1:8000";

const navigation = [
  { label: "Dashboard", icon: LayoutDashboard, active: true },
  { label: "Threats", icon: ShieldCheck },
  { label: "Analytics", icon: ChartNoAxesCombined },
  { label: "AI Explanations", icon: BrainCircuit },
  { label: "Reports", icon: FileText },
  { label: "Settings", icon: Settings },
];

type DatasetSummary = {
  dataset: string;
  total_records: number;
  processed_files: number;
  feature_count: number;
  class_count: number;
  attack_class_count: number;
  classes: string[];
  splits: {
    train: number;
    validation: number;
    test: number;
  };
  split_method: string;
  random_state: number;
  audit: {
    total_records: number;
    unique_feature_groups: number;
    conflicting_groups: number;
    conflicting_records: number;
  };
  integrity: {
    unassigned_groups: number;
    conflicting_groups_excluded: number;
  };
};

type ApiStatus = "checking" | "online" | "offline";

type PredictionResult = {
  prediction: string;
  confidence_percent: number;
  top_predictions: {
    class: string;
    probability_percent: number;
  }[];
  model: string;
  disclaimer: string;
};

const formatNumber = (value: number) =>
  new Intl.NumberFormat("en-US").format(value);

function App() {
  const [apiStatus, setApiStatus] = useState<ApiStatus>("checking");
  const [dataset, setDataset] = useState<DatasetSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [predictionJson, setPredictionJson] = useState("");
  const [predictionBusy, setPredictionBusy] = useState(false);
  const [predictionError, setPredictionError] = useState<string | null>(null);
  const [predictionResult, setPredictionResult] =
    useState<PredictionResult | null>(null);

  async function runPrediction() {
    setPredictionBusy(true);
    setPredictionError(null);
    setPredictionResult(null);

    try {
      const features = JSON.parse(predictionJson);

      if (!features || typeof features !== "object" || Array.isArray(features)) {
        throw new Error("Input must be a JSON object of feature names and values.");
      }

      const response = await fetch(`${API}/inference/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ features }),
      });

      const data = await response.json();

      if (!response.ok) {
        const detail = typeof data.detail === "string"
          ? data.detail
          : JSON.stringify(data.detail);
        throw new Error(detail || "Prediction request failed.");
      }

      setPredictionResult(data as PredictionResult);
    } catch (err) {
      setPredictionError(
        err instanceof Error ? err.message : "Unable to perform prediction."
      );
    } finally {
      setPredictionBusy(false);
    }
  }

  async function loadDashboard() {
    setLoading(true);
    setError(null);

    try {
      const [healthResponse, summaryResponse] = await Promise.all([
        fetch(`${API}/health`),
        fetch(`${API}/datasets/summary`),
      ]);

      if (!healthResponse.ok || !summaryResponse.ok) {
        throw new Error("Unable to retrieve dashboard data.");
      }

      const health = await healthResponse.json();
      const summary: DatasetSummary = await summaryResponse.json();

      setApiStatus(health.status === "ok" ? "online" : "offline");
      setDataset(summary);
    } catch {
      setApiStatus("offline");
      setError("Unable to connect to the API or load dataset metadata.");
      setDataset(null);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadDashboard();
  }, []);

  const metrics = [
    {
      label: "Dataset records",
      value: dataset ? formatNumber(dataset.total_records) : "—",
      detail: dataset ? `${dataset.processed_files} processed CSV files` : "Awaiting dataset",
      icon: Database,
    },
    {
      label: "Input features",
      value: dataset ? formatNumber(dataset.feature_count) : "—",
      detail: "Available dataset features",
      icon: Layers3,
    },
    {
      label: "Attack classes",
      value: dataset ? formatNumber(dataset.attack_class_count) : "—",
      detail: dataset ? `${dataset.class_count} classes including BENIGN` : "Awaiting metadata",
      icon: ShieldCheck,
    },
    {
      label: "Conflicting records",
      value: dataset ? formatNumber(dataset.audit.conflicting_records) : "—",
      detail: "Identified during integrity audit",
      icon: AlertTriangle,
    },
  ];

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><ShieldCheck size={27} /></div>
          <div><strong>AEGIS-IDS</strong><span>NETWORK DEFENSE</span></div>
        </div>

        <div className="nav-label">WORKSPACE</div>
        <nav>
          {navigation.map(({ label, icon: Icon, active }) => (
            <a className={`nav-item ${active ? "active" : ""}`} href="#" key={label}>
              <Icon size={18} /><span>{label}</span>
            </a>
          ))}
        </nav>

        <div className={`sidebar-status api-${apiStatus}`}>
          <span className="status-dot" />
          API status: {
            apiStatus === "online"
              ? "Online"
              : apiStatus === "offline"
                ? "Offline"
                : "Checking..."
          }
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">Workspace <span>/</span> Dashboard</div>
          <div className="topbar-right">
            <span className="environment-tag">DEVELOPMENT</span>
            <div className="avatar">A</div>
          </div>
        </header>

        <section className="page-heading">
          <div>
            <div className="eyebrow">SECURITY OPERATIONS</div>
            <h1>Security overview</h1>
            <p>Dataset monitoring and network intrusion detection research.</p>
          </div>
          <button className="refresh-button" onClick={() => void loadDashboard()} disabled={loading}>
            <RefreshCw size={15} />
            {loading ? "Loading..." : "Refresh data"}
          </button>
        </section>

        <div className="notice">
          <span className="notice-dot" />
          <div>
            <strong>{dataset ? "Dataset connected" : "Dataset unavailable"}</strong>
            <p>
              {dataset
                ? `${dataset.dataset} metadata loaded from the backend. Model training and detection metrics are not yet available.`
                : error ?? "Waiting for dataset metadata."}
            </p>
          </div>
        </div>

        <section className="metric-grid">
          {metrics.map(({ label, value, detail, icon: Icon }) => (
            <article className="metric-card" key={label}>
              <div className="metric-top"><span>{label}</span><Icon size={18} /></div>
              <div className="metric-value">{loading ? "..." : value}</div>
              <div className="metric-detail">{detail}</div>
            </article>
          ))}
        </section>

        {dataset && (
          <>
            <section className="content-grid">
              <article className="panel">
                <div className="panel-heading">
                  <div>
                    <h2>Dataset information</h2>
                    <p>Preprocessed research dataset</p>
                  </div>
                  <span className="panel-tag">CONNECTED</span>
                </div>

                <div className="dataset-details">
                  <div><span>Dataset</span><strong>{dataset.dataset}</strong></div>
                  <div><span>Processed files</span><strong>{dataset.processed_files}</strong></div>
                  <div><span>Feature groups</span><strong>{formatNumber(dataset.audit.unique_feature_groups)}</strong></div>
                  <div><span>Random state</span><strong>{dataset.random_state}</strong></div>
                </div>
              </article>

              <article className="panel">
                <div className="panel-heading">
                  <div>
                    <h2>Data integrity</h2>
                    <p>Grouped split audit</p>
                  </div>
                  <span className="panel-tag">AUDITED</span>
                </div>

                <div className="dataset-details">
                  <div><span>Conflicting groups</span><strong>{formatNumber(dataset.audit.conflicting_groups)}</strong></div>
                  <div><span>Excluded groups</span><strong>{formatNumber(dataset.integrity.conflicting_groups_excluded)}</strong></div>
                  <div><span>Unassigned groups</span><strong>{dataset.integrity.unassigned_groups}</strong></div>
                  <div><span>Split method</span><strong>{dataset.split_method}</strong></div>
                </div>
              </article>
            </section>

            <section className="panel split-panel">
              <div className="panel-heading">
                <div>
                  <h2>Dataset partitioning</h2>
                  <p>Deterministic grouped train, validation and test split</p>
                </div>
                <span className="panel-tag">70 / 15 / 15</span>
              </div>

              <div className="split-grid">
                {([
                  ["Training", dataset.splits.train, "70%"],
                  ["Validation", dataset.splits.validation, "15%"],
                  ["Testing", dataset.splits.test, "15%"],
                ] as const).map(([label, records, proportion]) => (
                  <div className="split-card" key={label}>
                    <span>{label}</span>
                    <strong>{formatNumber(records)}</strong>
                    <small>{proportion} target proportion</small>
                  </div>
                ))}
              </div>
            </section>

            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h2>Dataset classes</h2>
                  <p>{dataset.class_count} total classes, including benign traffic</p>
                </div>
                <span className="panel-tag">{dataset.attack_class_count} ATTACK CLASSES</span>
              </div>

              <div className="class-list">
                {dataset.classes.map((className) => (
                  <span className={`class-chip ${className === "BENIGN" ? "benign" : ""}`} key={className}>
                    {className}
                  </span>
                ))}
              </div>
            </section>
          </>
        )}

        <section className="content-grid">
          <article className="panel chart-panel">
            <div className="panel-heading">
              <div><h2>Network activity</h2><p>Traffic analysis timeline</p></div>
              <span className="panel-tag">NOT AVAILABLE</span>
            </div>
            <div className="empty-chart">
              <div className="empty-icon"><ChartNoAxesCombined size={25} /></div>
              <strong>Traffic analysis not implemented</strong>
              <span>Visualization will be enabled after the analysis pipeline is connected.</span>
            </div>
          </article>

          <article className="panel">
            <div className="panel-heading">
              <div><h2>Detection pipeline</h2><p>Implementation roadmap</p></div>
            </div>
            <div className="pipeline-list">
              {[
                "Data preprocessing",
                "Supervised classification",
                "Anomaly detection",
                "Hybrid risk scoring",
                "Explainability",
              ].map((item, i) => (
                <div className="pipeline-item" key={item}>
                  <span className="pipeline-number">0{i + 1}</span>
                  <span>{item}</span>
                  <span className="planned">PLANNED</span>
                </div>
              ))}
            </div>
          </article>
        </section>

        <section className="panel events-panel">
          <div className="panel-heading">
            <div><h2>Recent security events</h2><p>Real analyzed records will appear here</p></div>
            <span className="panel-tag">0 EVENTS</span>
          </div>
          <div className="table-empty">No model predictions are available yet.</div>
        </section>


        <section className="panel inference-panel">
          <div className="panel-heading">
            <div>
              <h2>Network flow inference</h2>
              <p>Single-record prediction using the frozen Phase 3 model</p>
            </div>
            <span className="panel-tag">FROZEN MODEL</span>
          </div>

          <p className="inference-help">
            Submit one complete feature object containing all model input
            features. Retrieve the required names from
            <code> /inference/model-info </code>.
            This is a research inference interface, not live packet capture.
          </p>

          <textarea
            className="inference-input"
            value={predictionJson}
            onChange={(event) => setPredictionJson(event.target.value)}
            placeholder={'Paste a JSON object containing all model features...'}
            spellCheck={false}
            rows={9}
            aria-label="Network flow feature JSON"
          />

          <div className="inference-actions">
            <button
              className="refresh-button"
              onClick={() => void runPrediction()}
              disabled={predictionBusy || !predictionJson.trim()}
            >
              {predictionBusy ? "Analyzing..." : "Analyze network flow"}
            </button>
            <a href={`${API}/docs`} target="_blank" rel="noreferrer">
              API documentation
            </a>
          </div>

          {predictionError && (
            <div className="inference-error" role="alert">
              {predictionError}
            </div>
          )}

          {predictionResult && (
            <div className="prediction-result">
              <div className="prediction-main">
                <span>Predicted class</span>
                <strong>{predictionResult.prediction}</strong>
                <small>
                  Model confidence: {predictionResult.confidence_percent.toFixed(2)}%
                </small>
              </div>

              <h3>Top model predictions</h3>
              <div className="prediction-list">
                {predictionResult.top_predictions.map((item) => (
                  <div className="prediction-row" key={item.class}>
                    <span>{item.class}</span>
                    <strong>{item.probability_percent.toFixed(2)}%</strong>
                  </div>
                ))}
              </div>

              <p className="inference-disclaimer">
                {predictionResult.disclaimer}
              </p>
            </div>
          )}
        </section>

        <footer>AEGIS-IDS <span>·</span> Defensive research platform <span>·</span> v0.1.0</footer>
      </main>
    </div>
  );
}

export default App;
