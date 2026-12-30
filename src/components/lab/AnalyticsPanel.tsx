import { useTraining, type TrainingStatus } from '../../state/labState';
import { analyticsBadge } from '../../state/trainingStatus';
import { StatusBadge } from '../ui/StatusBadge';
import { formatAccuracy, formatLoss, formatPercentTick } from './format';
import { MetricChart, type ChartSeries } from './MetricChart';

const LOSS_SERIES: readonly [ChartSeries, ChartSeries] = [
  { key: 'trainLoss', label: 'Train', tone: 'train' },
  { key: 'testLoss', label: 'Test', tone: 'test' },
];

const ACCURACY_SERIES: readonly [ChartSeries, ChartSeries] = [
  { key: 'trainAccuracy', label: 'Train', tone: 'train' },
  { key: 'testAccuracy', label: 'Test', tone: 'test' },
];

function formatLossTick(value: number): string {
  return String(Number(value.toFixed(3)));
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

      <div className="charts-grid">
        <MetricChart
          title="Loss"
          subtitle="Binary cross-entropy on train and test sets by epoch"
          history={snapshot.history}
          series={LOSS_SERIES}
          scaleKind="loss"
          formatValue={formatLoss}
          formatTick={formatLossTick}
          emptyCopy="Start training to plot real train and test loss at every epoch."
        />
        <MetricChart
          title="Accuracy"
          subtitle="Share of correctly classified points by epoch"
          history={snapshot.history}
          series={ACCURACY_SERIES}
          scaleKind="accuracy"
          formatValue={formatAccuracy}
          formatTick={formatPercentTick}
          emptyCopy="Start training to plot real train and test accuracy at every epoch."
        />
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
