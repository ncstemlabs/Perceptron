import { useMemo } from 'react';
import {
  DATASETS,
  NOISE_LIMITS,
  SAMPLE_LIMITS,
  countByClass,
  generateDataset,
  getDatasetInfo,
} from '../../datasets';
import { useLab } from '../../state/labState';
import { Icon } from '../icons/Icon';
import { StatusBadge } from '../ui/StatusBadge';
import { fillStyle } from '../ui/fillStyle';
import { DatasetGlyph } from './DatasetGlyph';
import { DatasetPlot } from './DatasetPlot';

const SAMPLE_SPAN = SAMPLE_LIMITS.max - SAMPLE_LIMITS.min;
const NOISE_SPAN = NOISE_LIMITS.max - NOISE_LIMITS.min;

export function DatasetPanel() {
  const { state, dispatch } = useLab();
  const info = getDatasetInfo(state.datasetId);

  const samples = useMemo(
    () =>
      generateDataset(state.datasetId, {
        samples: state.samples,
        noise: state.noise,
        seed: state.seed,
      }),
    [state.datasetId, state.samples, state.noise, state.seed],
  );
  const counts = useMemo(() => countByClass(samples), [samples]);

  const samplesFill = ((state.samples - SAMPLE_LIMITS.min) / SAMPLE_SPAN) * 100;
  const noiseFill = ((state.noise - NOISE_LIMITS.min) / NOISE_SPAN) * 100;

  return (
    <section className="panel dataset-panel" aria-labelledby="dataset-title">
      <header className="panel-head">
        <div className="panel-heading">
          <p className="eyebrow">01 · Data</p>
          <h2 id="dataset-title" className="panel-title">
            Dataset
          </h2>
        </div>
        <StatusBadge tone="ready">Operational</StatusBadge>
      </header>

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

      <div className="plot-card">
        <div className="plot-bar">
          <div className="legend" aria-hidden="true">
            <span className="legend-item">
              <span className="legend-dot legend-dot--class0" />
              Class 0
            </span>
            <span className="legend-item">
              <span className="legend-dot legend-dot--class1" />
              Class 1
            </span>
          </div>
          <span className="plot-count" aria-hidden="true">
            {counts.zero} + {counts.one} pts
          </span>
        </div>
        <DatasetPlot
          samples={samples}
          datasetName={info.name}
          animationKey={`${state.datasetId}-${state.seed}`}
        />
      </div>

      <div className="control-grid">
        <div className="field">
          <div className="field-head">
            <label className="field-label" htmlFor="sample-count">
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
            onChange={(event) => dispatch({ type: 'setSamples', samples: Number(event.target.value) })}
            style={fillStyle(samplesFill)}
            aria-valuetext={`${state.samples} samples, ${state.samples / 2} of each class`}
          />
          <div className="field-scale" aria-hidden="true">
            <span>{SAMPLE_LIMITS.min}</span>
            <span>{SAMPLE_LIMITS.max}</span>
          </div>
        </div>

        <div className="field">
          <div className="field-head">
            <label className="field-label" htmlFor="noise-level">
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
            onChange={(event) => dispatch({ type: 'setNoise', noise: Number(event.target.value) })}
            style={fillStyle(noiseFill)}
            aria-valuetext={`Noise level ${state.noise.toFixed(2)}`}
          />
          <div className="field-scale" aria-hidden="true">
            <span>Clean</span>
            <span>Noisy</span>
          </div>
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
    </section>
  );
}
