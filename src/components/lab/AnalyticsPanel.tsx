import { useTraining, type TrainingStatus } from '../../state/labState';
import { analyticsBadge } from '../../state/trainingStatus';
import { StatusBadge } from '../ui/StatusBadge';
import { LossChart } from './LossChart';

function formatLoss(value: number | null): string {
  if (value === null || !Number.isFinite(value)) {
    return '—';
  }
  const magnitude = Math.abs(value);
  if (magnitude === 0) {
    return '0.0000';
  }
  if (magnitude < 0.0001) {
    // Keep very small losses readable instead of rounding them to 0.0000.
    return value.toExponential(2);
  }
  if (magnitude >= 10) {
    return value.toFixed(2);
  }
  return value.toFixed(4);
}

function formatAccuracy(value: number | null): string {
  if (value === null || !Number.isFinite(value)) {
    return '—';
  }
  return `${(value * 100).toFixed(1)}%`;
}

function describeModel(status: TrainingStatus, epoch: number): string {
  switch (status) {
    case 'idle':
      return 'Untrained';
    case 'training':
      return `Training · epoch ${epoch}`;
    case 'paused':
      return `Paused · epoch ${epoch}`;
    case 'completed':
      return `Trained · epoch ${epoch}`;
  }
}

export function AnalyticsPanel() {
  const { snapshot } = useTraining();
  const latest = snapshot.latest;
  const badge = analyticsBadge(snapshot);

  const metrics = [
    { label: 'Train loss', tone: 'train', value: latest ? formatLoss(latest.trainLoss) : null },
    { label: 'Test loss', tone: 'test', value: latest ? formatLoss(latest.testLoss) : null },
    {
      label: 'Train accuracy',
      tone: 'train',
      value: latest ? formatAccuracy(latest.trainAccuracy) : null,
    },
    {
      label: 'Test accuracy',
      tone: 'test',
      value: latest ? formatAccuracy(latest.testAccuracy) : null,
    },
  ] as const;

  return (
    <section
      id="analytics"
      className="panel analytics-panel lab-panel"
      aria-labelledby="analytics-title"
    >
      <header className="panel-head">
        <div className="panel-heading">
          <p className="eyebrow">04 · Analytics</p>
          <h2 id="analytics-title" tabIndex={-1} className="panel-title">
            Analytics
          </h2>
        </div>
        <StatusBadge tone={badge.tone}>{badge.label}</StatusBadge>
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
              <span className="legend-value">{formatLoss(latest ? latest.trainLoss : null)}</span>
            </span>
            <span className="legend-item">
              <span className="legend-dot legend-dot--test" aria-hidden="true" />
              Test
              <span className="legend-value">{formatLoss(latest ? latest.testLoss : null)}</span>
            </span>
          </div>
        </div>
        <LossChart history={snapshot.history} />
      </div>

      <dl className="metric-grid">
        {metrics.map((metric) => (
          <div key={metric.label} className="metric">
            <dt className="metric-label">
              <span className={`metric-dot metric-dot--${metric.tone}`} aria-hidden="true" />
              {metric.label}
            </dt>
            <dd className={`metric-value${metric.value === null ? ' is-empty' : ''}`}>
              {metric.value ?? '—'}
              {metric.value === null && <span className="sr-only"> No data yet</span>}
            </dd>
          </div>
        ))}
      </dl>

      <footer className="model-status">
        <div className="model-status-item">
          <span
            className={`status-dot status-dot--${snapshot.status === 'training' ? 'active' : snapshot.latest ? 'ready' : 'idle'}`}
            aria-hidden="true"
          />
          <span className="model-status-key">Model status</span>
          <span className="model-status-value">{describeModel(snapshot.status, snapshot.epoch)}</span>
        </div>
        <span className="model-status-divider" aria-hidden="true" />
        <div className="model-status-item">
          <span className="model-status-key">Optimiser</span>
          <span className="model-status-value">Mini-batch SGD</span>
        </div>
        <span className="model-status-divider" aria-hidden="true" />
        <div className="model-status-item">
          <span className="model-status-key">Weight seed</span>
          <span className="model-status-value mono">{snapshot.weightSeed}</span>
        </div>
      </footer>
    </section>
  );
}
