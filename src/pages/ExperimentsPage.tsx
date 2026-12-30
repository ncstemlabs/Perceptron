import { Icon } from '../components/icons/Icon';
import { StatusBadge } from '../components/ui/StatusBadge';

interface Experiment {
  index: string;
  title: string;
  dataset: string;
  variable: string;
  summary: string;
  focus: string;
}

const EXPERIMENTS: Experiment[] = [
  {
    index: '01',
    title: 'The shape of a boundary',
    dataset: 'Gaussian clusters',
    variable: 'Hidden layers',
    summary:
      'Train a small network on two clouds of points and inspect the boundary it draws between them.',
    focus: 'How architecture shapes the decision boundary.',
  },
  {
    index: '02',
    title: 'Why XOR needs depth',
    dataset: 'XOR',
    variable: 'Depth',
    summary: 'Compare one hidden layer against two on a problem that has no straight-line solution.',
    focus: 'Why non-linearity and depth matter.',
  },
  {
    index: '03',
    title: 'Rings and network width',
    dataset: 'Concentric circles',
    variable: 'Neurons per layer',
    summary: 'Hold the depth fixed and add neurons until the network can wrap around the inner ring.',
    focus: 'Width as a measure of capacity.',
  },
  {
    index: '04',
    title: 'Spiral under noise',
    dataset: 'Spiral',
    variable: 'Noise level',
    summary:
      'Raise the noise and compare training accuracy with test accuracy as the task gets harder.',
    focus: 'Overfitting, seen through the train–test gap.',
  },
];

export function ExperimentsPage() {
  return (
    <div className="container page">
      <header className="page-head">
        <p className="eyebrow">Experiments</p>
        <h1 className="page-title">Guided comparisons, one variable at a time.</h1>
        <p className="page-lead">
          Experiments are short, structured studies built on the same engine as the Laboratory.
          Each one changes a single input and asks you to read the result. They arrive with the
          training engine in Phase 2.
        </p>
      </header>

      <div className="experiment-grid">
        {EXPERIMENTS.map((experiment) => (
          <article key={experiment.index} className="panel experiment-card">
            <header className="experiment-head">
              <span className="experiment-index">Study {experiment.index}</span>
              <StatusBadge tone="planned">Planned · Phase 2</StatusBadge>
            </header>
            <h2 className="experiment-title">{experiment.title}</h2>
            <p className="experiment-summary">{experiment.summary}</p>
            <dl className="experiment-meta">
              <div>
                <dt>Dataset</dt>
                <dd>{experiment.dataset}</dd>
              </div>
              <div>
                <dt>Variable</dt>
                <dd>{experiment.variable}</dd>
              </div>
              <div>
                <dt>Focus</dt>
                <dd>{experiment.focus}</dd>
              </div>
            </dl>
          </article>
        ))}
      </div>

      <aside className="panel cta-panel" aria-label="Open the Laboratory">
        <div>
          <h2 className="cta-title">Prepare a study in the Laboratory</h2>
          <p className="cta-copy">
            Datasets and architecture controls are live today. Set up a network now and it will be
            ready when training arrives.
          </p>
        </div>
        <a className="btn btn--primary" href="#/laboratory">
          Open the Laboratory
          <Icon name="arrowRight" size={16} />
        </a>
      </aside>
    </div>
  );
}
