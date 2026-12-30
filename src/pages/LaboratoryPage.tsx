import { AnalyticsPanel } from '../components/lab/AnalyticsPanel';
import { DatasetPanel } from '../components/lab/DatasetPanel';
import { NetworkPanel } from '../components/lab/NetworkPanel';
import { TrainingPanel } from '../components/lab/TrainingPanel';

const CAPABILITIES = [
  { label: 'Datasets', value: 'Operational', tone: 'ready' },
  { label: 'Architecture', value: 'Operational', tone: 'ready' },
  { label: 'Training engine', value: 'Phase 2', tone: 'pending' },
] as const;

export function LaboratoryPage() {
  return (
    <div className="container page lab-page">
      <header className="page-head">
        <p className="eyebrow">Phase 1 · Foundation</p>
        <h1 className="page-title">Laboratory</h1>
        <p className="page-lead">
          Choose a dataset, shape the network, and check every parameter before training.
        </p>
      </header>

      <ul className="status-strip" aria-label="Feature status">
        {CAPABILITIES.map((item) => (
          <li key={item.label}>
            <span className={`status-dot status-dot--${item.tone}`} aria-hidden="true" />
            <span className="status-key">{item.label}</span>
            <span className={`status-val${item.tone === 'pending' ? ' status-val--pending' : ''}`}>
              {item.value}
            </span>
          </li>
        ))}
      </ul>

      <div className="lab-grid">
        <DatasetPanel />
        <NetworkPanel />
        <TrainingPanel />
        <AnalyticsPanel />
      </div>
    </div>
  );
}
