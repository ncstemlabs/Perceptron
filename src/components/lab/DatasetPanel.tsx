import {
  DATASETS,
  NOISE_LIMITS,
  SAMPLE_LIMITS,
  getDatasetInfo,
} from '../../datasets';
import { useLab } from '../../state/labState';
import { Icon } from '../icons/Icon';
import { StatusBadge } from '../ui/StatusBadge';
import { fillStyle } from '../ui/fillStyle';
import { DatasetGlyph } from './DatasetGlyph';
import { DecisionMap } from './DecisionMap';

const SAMPLE_SPAN = SAMPLE_LIMITS.max - SAMPLE_LIMITS.min;
const NOISE_SPAN = NOISE_LIMITS.max - NOISE_LIMITS.min;

export function DatasetPanel() {
  const { state, dispatch } = useLab();
  const info = getDatasetInfo(state.datasetId);
  const samplesFill = ((state.samples - SAMPLE_LIMITS.min) / SAMPLE_SPAN) * 100;
  const noiseFill = ((state.noise - NOISE_LIMITS.min) / NOISE_SPAN) * 100;

  return (
    <section
      id="dataset"
      className="panel dataset-panel lab-panel"
      aria-labelledby="dataset-title"
    >
      <header className="panel-head">
        <div className="panel-heading">
          <p className="eyebrow">01 · Data</p>
          <h2 id="dataset-title" tabIndex={-1} className="panel-title">
            Decision map
          </h2>
        </div>
        <StatusBadge tone="ready">Operational</StatusBadge>
      </header>

      <div className="data-layout">
        <DecisionMap
          datasetName={info.name}
          animationKey={`${state.datasetId}-${state.seed}`}
        />

        <aside className="data-rail" aria-label="Dataset controls">
          <fieldset className="dataset-picker">
            <legend className="sr-only">Classification dataset</legend>
            <div className="dataset-grid">
              {DATASETS.map((dataset) => {
                const selected = dataset.id === state.datasetId;
                return (
                  <label
                    key={dataset.id}
                    className={`dataset-option${selected ? ' is-selected' : ''}`}
                  >
                    <input
                      type="radio"
                      name="dataset"
                      value={dataset.id}
                      checked={selected}
                      onChange={() => dispatch({ type: 'selectDataset', datasetId: dataset.id })}
                      className="sr-only"
                    />
                    <DatasetGlyph id={dataset.id} />
                    <span className="dataset-option-name">{dataset.name}</span>
                  </label>
                );
              })}
            </div>
          </fieldset>

          <div className="dataset-note">
            <p>{info.description}</p>
            <span className="chip">{info.property}</span>
          </div>

          <div className="control-grid">
            <div className="field">
              <div className="field-head">
                <label
                  className="field-label"
                  htmlFor="sample-count"
                  title="Total number of generated points across the training and test sets"
                >
                  Samples
                </label>
                <output className="field-value" htmlFor="sample-count">
                  {state.samples}
                </output>
              </div>
              <input
                id="sample-count"
                className="slider"
                type="range"
                min={SAMPLE_LIMITS.min}
                max={SAMPLE_LIMITS.max}
                step={SAMPLE_LIMITS.step}
                value={state.samples}
                onChange={(event) =>
                  dispatch({ type: 'setSamples', samples: Number(event.target.value) })
                }
                style={fillStyle(samplesFill)}
                aria-valuetext={`${state.samples} samples, ${state.samples / 2} of each class`}
                aria-describedby="sample-count-hint"
              />
              <div className="field-scale" aria-hidden="true">
                <span>{SAMPLE_LIMITS.min}</span>
                <span>{SAMPLE_LIMITS.max}</span>
              </div>
              <p id="sample-count-hint" className="field-hint field-hint--left">
                Total points; one fifth are held out for testing.
              </p>
            </div>

            <div className="field">
              <div className="field-head">
                <label
                  className="field-label"
                  htmlFor="noise-level"
                  title="How far generated points spread around the ideal shape of the dataset"
                >
                  Noise
                </label>
                <output className="field-value" htmlFor="noise-level">
                  {state.noise.toFixed(2)}
                </output>
              </div>
              <input
                id="noise-level"
                className="slider"
                type="range"
                min={NOISE_LIMITS.min}
                max={NOISE_LIMITS.max}
                step={NOISE_LIMITS.step}
                value={state.noise}
                onChange={(event) =>
                  dispatch({ type: 'setNoise', noise: Number(event.target.value) })
                }
                style={fillStyle(noiseFill)}
                aria-valuetext={`Noise level ${state.noise.toFixed(2)}`}
                aria-describedby="noise-level-hint"
              />
              <div className="field-scale" aria-hidden="true">
                <span>Clean</span>
                <span>Noisy</span>
              </div>
              <p id="noise-level-hint" className="field-hint field-hint--left">
                How far points spread around the ideal shape of the dataset.
              </p>
            </div>
          </div>

          <footer className="dataset-footer">
            <span className="seed-label">
              Seed <span className="mono">{state.seed}</span>
            </span>
            <button
              type="button"
              className="btn btn-secondary btn--sm"
              onClick={() => dispatch({ type: 'regenerate' })}
            >
              <Icon name="refresh" size={15} />
              Regenerate dataset
            </button>
          </footer>
        </aside>
      </div>
    </section>
  );
}
