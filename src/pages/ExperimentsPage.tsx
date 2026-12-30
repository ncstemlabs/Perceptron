import { Icon } from '../components/icons/Icon';
import { StatusBadge } from '../components/ui/StatusBadge';
import { getDatasetInfo } from '../datasets';
import { EXPERIMENTS } from '../experiments/presets';
import { useLab, type LabPreset } from '../state/labState';

export function ExperimentsPage() {
  const { dispatch } = useLab();

  const loadExperiment = (preset: LabPreset) => {
    dispatch({ type: 'applyPreset', preset });
    window.location.hash = '#/laboratory';
  };

  return (
    <div className="container page">
      <header className="page-head">
        <p className="eyebrow">Experiments</p>
        <h1 className="page-title">Guided comparisons, one variable at a time.</h1>
        <p className="page-lead">
          Experiments are short, structured studies built on the same engine as the Laboratory.
          Load one to set up the dataset, network, and training plan, then change a single input
          and read the result in the decision map, network diagram, and charts.
        </p>
      </header>

      <div className="experiment-grid">
        {EXPERIMENTS.map((experiment) => (
          <article key={experiment.index} className="panel experiment-card">
            <header className="experiment-head">
              <span className="experiment-index">Study {experiment.index}</span>
              <StatusBadge tone="ready">Ready</StatusBadge>
            </header>
            <h2 className="experiment-title">{experiment.title}</h2>
            <p className="experiment-summary">{experiment.summary}</p>
            <dl className="experiment-meta">
              <div>
                <dt>Dataset</dt>
                <dd>{getDatasetInfo(experiment.preset.datasetId).name}</dd>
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
            <button
              type="button"
              className="btn btn-secondary experiment-load"
              onClick={() => loadExperiment(experiment.preset)}
            >
              Load in Laboratory
              <Icon name="arrowRight" size={15} />
            </button>
          </article>
        ))}
      </div>

      <aside className="panel cta-panel" aria-label="Open the Laboratory">
        <div>
          <h2 className="cta-title">Prepare a study in the Laboratory</h2>
          <p className="cta-copy">
            Loading a study applies its preset to the Laboratory, where every control stays
            adjustable and training starts when you press Start. As it trains, watch the
            decision boundary, activations, and metrics update.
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
