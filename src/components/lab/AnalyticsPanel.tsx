import { StatusBadge } from '../ui/StatusBadge';
import { LossChart } from './LossChart';

const METRICS = [
  { label: 'Train loss', tone: 'train' },
  { label: 'Test loss', tone: 'test' },
  { label: 'Train accuracy', tone: 'train' },
  { label: 'Test accuracy', tone: 'test' },
] as const;

export function AnalyticsPanel() {
  return (
    <section className="panel analytics-panel" aria-labelledby="analytics-title">
      <header className="panel-head">
        <div className="panel-heading">
          <p className="eyebrow">04 · Analytics</p>
          <h2 id="analytics-title" className="panel-title">
            Analytics
          </h2>
        </div>
        <StatusBadge tone="idle">No data yet</StatusBadge>
      </header>

      <div className="chart-card">
        <div className="chart-head">
          <div>
            <p className="chart-title">Loss</p>
            <p className="chart-sub">Train and test loss by epoch</p>
          </div>
          <div className="chart-legend">
            <span className="legend-item">
              <span className="legend-dot legend-dot--train" aria-hidden="true" />
              Train
              <span className="legend-value">—</span>
            </span>
            <span className="legend-item">
              <span className="legend-dot legend-dot--test" aria-hidden="true" />
              Test
              <span className="legend-value">—</span>
            </span>
          </div>
        </div>
        <LossChart />
      </div>

      <dl className="metric-grid">
        {METRICS.map((metric) => (
          <div key={metric.label} className="metric">
            <dt className="metric-label">
              <span className={`metric-dot metric-dot--${metric.tone}`} aria-hidden="true" />
              {metric.label}
            </dt>
            <dd className="metric-value">
              —<span className="sr-only"> No data yet</span>
            </dd>
          </div>
        ))}
      </dl>

      <footer className="model-status">
        <div className="model-status-item">
          <span className="status-dot status-dot--idle" aria-hidden="true" />
          <span className="model-status-key">Model status</span>
          <span className="model-status-value">Untrained</span>
        </div>
        <span className="model-status-divider" aria-hidden="true" />
        <div className="model-status-item">
          <span className="model-status-key">Training engine</span>
          <span className="model-status-value">Not connected</span>
        </div>
      </footer>
    </section>
  );
}
