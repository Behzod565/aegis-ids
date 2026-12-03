import { Activity, BrainCircuit, ChartNoAxesCombined, FileText, LayoutDashboard, Network, Settings, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";

const navigation = [
  { label: "Dashboard", icon: LayoutDashboard, active: true },
  { label: "Threats", icon: ShieldCheck },
  { label: "Analytics", icon: ChartNoAxesCombined },
  { label: "AI Explanations", icon: BrainCircuit },
  { label: "Reports", icon: FileText },
  { label: "Settings", icon: Settings },
];

function App() {
    const [apiStatus, setApiStatus] = useState<
    "checking" | "online" | "offline"
  >("checking");

  useEffect(() => {
    let active = true;

    fetch("http://127.0.0.1:8000/health")
      .then((response) => {
        if (!response.ok) {
          throw new Error("API request failed");
        }
        return response.json();
      })
      .then((data) => {
        if (active) {
          setApiStatus(data.status === "ok" ? "online" : "offline");
        }
      })
      .catch(() => {
        if (active) {
          setApiStatus("offline");
        }
      });

    return () => {
      active = false;
    };
  }, []);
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
          <div className="topbar-right"><span className="environment-tag">DEVELOPMENT</span><div className="avatar">A</div></div>
        </header>

        <section className="page-heading">
          <div><div className="eyebrow">SECURITY OPERATIONS</div><h1>Security overview</h1><p>Your network analysis workspace is ready for its first dataset.</p></div>
          <div className="date-chip"><Activity size={15} /> Research environment</div>
        </section>

        <div className="notice"><span className="notice-dot" /><div><strong>Foundation mode</strong><p>No dataset or trained model is connected yet. Metrics and detections will appear here only after real analysis is implemented.</p></div></div>

        <section className="metric-grid">
          {[
            ["Events analyzed", "—", "Awaiting dataset", Activity],
            ["Suspicious events", "—", "No predictions yet", ShieldCheck],
            ["Model precision", "—", "Not evaluated", BrainCircuit],
            ["Inference time", "—", "Not measured", Network],
          ].map(([label, value, detail, Icon]) => {
            const MetricIcon = Icon as typeof Activity;
            return <article className="metric-card" key={label as string}><div className="metric-top"><span>{label as string}</span><MetricIcon size={18} /></div><div className="metric-value">{value as string}</div><div className="metric-detail">{detail as string}</div></article>;
          })}
        </section>

        <section className="content-grid">
          <article className="panel chart-panel"><div className="panel-heading"><div><h2>Network activity</h2><p>Traffic analysis timeline</p></div><span className="panel-tag">NO DATA</span></div><div className="empty-chart"><div className="empty-icon"><ChartNoAxesCombined size={25} /></div><strong>Waiting for network data</strong><span>Import an authorized dataset to populate this chart.</span></div></article>
          <article className="panel"><div className="panel-heading"><div><h2>Detection pipeline</h2><p>Planned analysis components</p></div></div><div className="pipeline-list">{["Data preprocessing", "Supervised classification", "Anomaly detection", "Hybrid risk scoring", "Explainability"].map((item, i) => <div className="pipeline-item" key={item}><span className="pipeline-number">0{i + 1}</span><span>{item}</span><span className="planned">PLANNED</span></div>)}</div></article>
        </section>

        <section className="panel events-panel"><div className="panel-heading"><div><h2>Recent security events</h2><p>Real analyzed records will appear here</p></div><span className="panel-tag">0 EVENTS</span></div><div className="table-empty">No security events to display.</div></section>
        <footer>AEGIS-IDS <span>·</span> Defensive research platform <span>·</span> v0.1.0</footer>
      </main>
    </div>
  );
}

export default App;
