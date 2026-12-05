import { useState } from "react";
import StatusBar from "./components/StatusBar.jsx";
import PredictTab from "./components/PredictTab.jsx";
import DataTab from "./components/DataTab.jsx";
import RetrainTab from "./components/RetrainTab.jsx";
import ModelTab from "./components/ModelTab.jsx";

const TABS = [
  { id: "predict", label: "Predict", component: PredictTab },
  { id: "data", label: "Data & Insights", component: DataTab },
  { id: "retrain", label: "Upload & Retrain", component: RetrainTab },
  { id: "model", label: "Model Performance", component: ModelTab },
];

export default function App() {
  const initial = window.location.hash.slice(1);
  const [tab, setTabState] = useState(TABS.some((t) => t.id === initial) ? initial : "predict");
  const setTab = (id) => { setTabState(id); window.history.replaceState(null, "", `#${id}`); };
  const Active = TABS.find((t) => t.id === tab).component;
  return (
    <>
      <header className="header">
        <div className="header-top">
          <div className="brand">
            <div className="logo">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                <path d="M14 2v6h6M8 13h8M8 17h5" />
              </svg>
            </div>
            <div>
              <h1>Financial Document Classifier</h1>
              <p className="subtitle">Sorts the scanned documents a lender receives with a credit application</p>
            </div>
          </div>
          <StatusBar />
        </div>
      </header>
      <div className="tabbar">
        <nav className="tabs">
          {TABS.map((t) => (
            <button key={t.id} className={`tab ${tab === t.id ? "active" : ""}`} onClick={() => setTab(t.id)}>
              {t.label}
            </button>
          ))}
        </nav>
      </div>
      <main>
        <Active />
      </main>
    </>
  );
}
