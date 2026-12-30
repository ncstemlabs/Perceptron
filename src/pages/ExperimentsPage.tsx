import { useRef, useState } from 'react';
import { ActivationPicker } from '../components/controls/ActivationPicker';
import { ArchitectureEditor } from '../components/controls/ArchitectureEditor';
import { SliderField } from '../components/controls/SliderField';
import { Icon } from '../components/icons/Icon';
import { DatasetGlyph } from '../components/lab/DatasetGlyph';
import { StatusBadge } from '../components/ui/StatusBadge';
import { NOISE_LIMITS, SAMPLE_LIMITS, getDatasetInfo } from '../datasets';
import { EXPERIMENTS, getExperiment } from '../experiments/presets';
import {
  BATCH_SIZE_OPTIONS,
  EPOCH_LIMITS,
  LEARNING_RATE_OPTIONS,
  useLab,
  type LabPreset,
} from '../state/labState';
import { setComparePrefill } from '../state/compareHandoff';

function resolvedNoise(preset: LabPreset): number {
  return preset.noise ?? getDatasetInfo(preset.datasetId).defaultNoise;
}

/** Comparable signature of a preset, so a draft can be checked against the recommendation. */
function presetKey(preset: LabPreset): string {
  return [
    preset.datasetId,
    preset.samples,
    resolvedNoise(preset),
    preset.architecture.hiddenLayers.join(','),
    preset.activation,
    preset.learningRateIndex,
    preset.batchSizeIndex,
    preset.epochs,
  ].join('|');
}

export function ExperimentsPage() {
  const { loadPreset } = useLab();
  const [selectedIndex, setSelectedIndex] = useState(EXPERIMENTS[0].index);
  const [drafts, setDrafts] = useState<Record<string, LabPreset>>({});
  const detailRef = useRef<HTMLElement>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);

  const experiment = getExperiment(selectedIndex) ?? EXPERIMENTS[0];
  const recommended = experiment.preset;
  const draft = drafts[experiment.index] ?? recommended;
  const modified = presetKey(draft) !== presetKey(recommended);
  const datasetInfo = getDatasetInfo(draft.datasetId);
  const noise = resolvedNoise(draft);
  const learningRate = LEARNING_RATE_OPTIONS[draft.learningRateIndex];
  const batchSize = BATCH_SIZE_OPTIONS[draft.batchSizeIndex];

  const update = (patch: Partial<LabPreset>) => {
    setDrafts((current) => ({
      ...current,
      [experiment.index]: { ...draft, ...patch, noise: resolvedNoise(draft) },
    }));
  };

  const resetDraft = () => {
    setDrafts((current) => {
      const next = { ...current };
      delete next[experiment.index];
      return next;
    });
  };

  const selectExperiment = (index: string) => {
    setSelectedIndex(index);
    // On narrow layouts the detail sits below the library, so bring it into view.
    if (window.matchMedia('(max-width: 960px)').matches) {
      requestAnimationFrame(() => {
        const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        detailRef.current?.scrollIntoView({
          behavior: reduceMotion ? 'auto' : 'smooth',
          block: 'start',
        });
        headingRef.current?.focus({ preventScroll: true });
      });
    }
  };

  const runInLaboratory = (start: boolean) => {
    loadPreset(draft, { start });
    window.location.hash = '#/laboratory';
  };

  const openComparison = () => {
    if (!experiment.compare) return;
    setComparePrefill(experiment.compare);
    window.location.hash = '#/compare';
  };

  return (
    <div className="container page experiments-page">
      <header className="page-head">
        <p className="eyebrow">Experiments</p>
        <h1 className="page-title">Six guided studies in how neural networks learn.</h1>
        <p className="page-lead">
          Each experiment sets up a dataset and a network for one scientific question. Read the
          objective, adjust the parameters, then run the real model in the Laboratory or compare
          two configurations side by side. Every number comes from the engine; no outcomes are
          prewritten.
        </p>
      </header>

      <div className="experiments-layout">
        <aside className="experiment-library" aria-label="Experiment library">
          <p className="library-title">Experiment library</p>
          <ol className="experiment-list">
            {EXPERIMENTS.map((item) => {
              const active = item.index === experiment.index;
              const itemDataset = getDatasetInfo(item.preset.datasetId);
              return (
                <li key={item.index}>
                  <button
                    type="button"
                    className={`experiment-item${active ? ' is-active' : ''}`}
                    aria-pressed={active}
                    onClick={() => selectExperiment(item.index)}
                  >
                    <span className="experiment-item-index">Experiment {item.index}</span>
                    <span className="experiment-item-title">{item.title}</span>
                    <span className="experiment-item-summary">{item.summary}</span>
                    <span className="experiment-item-tags">
                      <span className="chip">{itemDataset.name}</span>
                      <span className="chip">{item.variable}</span>
                    </span>
                  </button>
                </li>
              );
            })}
          </ol>
          <p className="library-note">
            Four studies include a ready comparison of two models on the same dataset and
            train/test split. All six presets run on the real engine.
          </p>
        </aside>

        <article
          className="experiment-detail"
          ref={detailRef}
          aria-labelledby="experiment-detail-title"
        >
          <header className="panel experiment-brief">
            <div className="experiment-brief-head">
              <div>
                <p className="eyebrow">
                  Experiment {experiment.index} · {experiment.focus}
                </p>
                <h2
                  id="experiment-detail-title"
                  ref={headingRef}
                  tabIndex={-1}
                  className="experiment-detail-title"
                >
                  {experiment.title}
                </h2>
              </div>
              <StatusBadge tone="active">Interactive</StatusBadge>
            </div>

            <p className="experiment-tagline">{experiment.tagline}</p>

            <section className="experiment-objective" aria-labelledby="experiment-objective-title">
              <h3 id="experiment-objective-title" className="experiment-subhead">
                Scientific objective
              </h3>
              <p>{experiment.objective}</p>
            </section>

            <dl className="experiment-facts">
              <div>
                <dt>Dataset</dt>
                <dd>{datasetInfo.name}</dd>
              </div>
              <div>
                <dt>Variable to explore</dt>
                <dd>{experiment.variable}</dd>
              </div>
              <div>
                <dt>Focus</dt>
                <dd>{experiment.focus}</dd>
              </div>
            </dl>

            <div className="experiment-brief-grid">
              <section aria-labelledby="experiment-observe-title">
                <h3 id="experiment-observe-title" className="experiment-subhead">
                  What to observe
                </h3>
                <ul className="experiment-observe">
                  {experiment.observe.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                </ul>
              </section>
              <section aria-labelledby="experiment-questions-title">
                <h3 id="experiment-questions-title" className="experiment-subhead">
                  Reflection questions
                </h3>
                <ol className="experiment-questions">
                  {experiment.questions.map((question, index) => (
                    <li key={question}>
                      <span className="question-num" aria-hidden="true">
                        {index + 1}
                      </span>
                      <span>{question}</span>
                    </li>
                  ))}
                </ol>
              </section>
            </div>
          </header>

          <section className="panel experiment-config" aria-labelledby="experiment-config-title">
            <header className="config-head">
              <div>
                <h3 id="experiment-config-title" className="experiment-config-title">
                  Initial configuration
                </h3>
                <p className="config-sub">
                  {modified
                    ? 'Modified from the recommended starting values for this study.'
                    : 'Recommended starting values for this study.'}{' '}
                  Changes apply when you open or run the Laboratory, or start the comparison.
                </p>
              </div>
              <div className="config-head-actions">
                <StatusBadge tone={modified ? 'pending' : 'ready'}>
                  {modified ? 'Modified' : 'Recommended'}
                </StatusBadge>
                {modified && (
                  <button type="button" className="btn btn-secondary btn--sm" onClick={resetDraft}>
                    <Icon name="reset" size={14} />
                    Restore recommended
                  </button>
                )}
              </div>
            </header>

            <div className="experiment-dataset">
              <DatasetGlyph id={datasetInfo.id} />
              <div className="experiment-dataset-copy">
                <p className="experiment-dataset-name">
                  {datasetInfo.name}
                  <span className="chip">Dataset fixed for this study</span>
                </p>
                <p className="experiment-dataset-desc">{datasetInfo.description}</p>
              </div>
            </div>

            <div className="config-grid">
              <div className="config-span">
                <p className="config-label">Network architecture</p>
                <ArchitectureEditor
                  hiddenLayers={draft.architecture.hiddenLayers}
                  minLayers={1}
                  minNeurons={1}
                  maxNeurons={16}
                  onChange={(hiddenLayers) =>
                    update({
                      architecture: { inputSize: 2, hiddenLayers, outputSize: 1 },
                    })
                  }
                  maxLayersNote="At most 4 hidden layers"
                />
              </div>

              <div className="config-span">
                <p className="config-label" id="exp-activation-label">
                  Hidden activation
                </p>
                <ActivationPicker
                  name="experiment-activation"
                  value={draft.activation}
                  labelledBy="exp-activation-label"
                  onChange={(activation) => update({ activation })}
                />
                <p className="field-hint field-hint--left">
                  Output layer always uses sigmoid. Initialisation follows the activation: He for
                  ReLU, Xavier for Tanh and Sigmoid.
                </p>
              </div>

              <SliderField
                id="exp-samples"
                label="Samples"
                valueText={String(draft.samples)}
                min={SAMPLE_LIMITS.min}
                max={SAMPLE_LIMITS.max}
                step={SAMPLE_LIMITS.step}
                value={draft.samples}
                onChange={(samples) => update({ samples })}
                scaleMin={String(SAMPLE_LIMITS.min)}
                scaleMax={String(SAMPLE_LIMITS.max)}
                hint="Total generated points; one fifth are held out for testing."
                ariaValueText={`${draft.samples} samples`}
                tooltip="Number of real points generated for the training and test sets."
              />

              <SliderField
                id="exp-noise"
                label="Noise"
                valueText={noise.toFixed(2)}
                min={NOISE_LIMITS.min}
                max={NOISE_LIMITS.max}
                step={NOISE_LIMITS.step}
                value={noise}
                onChange={(value) => update({ noise: value })}
                scaleMin="Clean"
                scaleMax="Noisy"
                hint="How far points spread around the ideal shape of the dataset."
                ariaValueText={`Noise level ${noise.toFixed(2)}`}
                tooltip="Spread added to the points around the ideal pattern."
              />

              <SliderField
                id="exp-learning-rate"
                label="Learning rate"
                valueText={learningRate.toFixed(3)}
                min={0}
                max={LEARNING_RATE_OPTIONS.length - 1}
                step={1}
                value={draft.learningRateIndex}
                onChange={(index) => update({ learningRateIndex: index })}
                scaleMin={LEARNING_RATE_OPTIONS[0].toFixed(3)}
                scaleMax={LEARNING_RATE_OPTIONS[LEARNING_RATE_OPTIONS.length - 1].toFixed(3)}
                hint="Step size for each weight update."
                ariaValueText={`Learning rate ${learningRate.toFixed(3)}`}
                tooltip="Multiplies every gradient step. Small values learn slowly; large values can overshoot."
              />

              <SliderField
                id="exp-batch-size"
                label="Batch size"
                valueText={String(batchSize)}
                min={0}
                max={BATCH_SIZE_OPTIONS.length - 1}
                step={1}
                value={draft.batchSizeIndex}
                onChange={(index) => update({ batchSizeIndex: index })}
                scaleMin={String(BATCH_SIZE_OPTIONS[0])}
                scaleMax={String(BATCH_SIZE_OPTIONS[BATCH_SIZE_OPTIONS.length - 1])}
                hint="Samples averaged into one weight update."
                ariaValueText={`${batchSize} samples per weight update`}
                tooltip="How many training points are averaged into each gradient step."
              />

              <SliderField
                id="exp-epochs"
                label="Epochs per run"
                valueText={String(draft.epochs)}
                min={EPOCH_LIMITS.min}
                max={EPOCH_LIMITS.max}
                step={EPOCH_LIMITS.step}
                value={draft.epochs}
                onChange={(epochs) => update({ epochs })}
                scaleMin={String(EPOCH_LIMITS.min)}
                scaleMax={String(EPOCH_LIMITS.max)}
                hint="One epoch is one full pass over the training points."
                ariaValueText={`${draft.epochs} epochs per run`}
                tooltip="Length of one training run in the Laboratory."
              />
            </div>

            <div className="experiment-actions">
              <button
                type="button"
                className="btn btn--primary"
                onClick={() => runInLaboratory(true)}
                title="Apply this configuration and start training in the Laboratory"
              >
                <Icon name="play" size={15} />
                Run in Laboratory
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => runInLaboratory(false)}
                title="Apply this configuration without starting training"
              >
                <Icon name="arrowRight" size={15} />
                Load without starting
              </button>
              {experiment.compare && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={openComparison}
                  title="Open Model comparison with two configurations for this study"
                >
                  <Icon name="activity" size={15} />
                  Open in Model comparison
                </button>
              )}
            </div>

            <p className="config-footnote">
              The Laboratory runs the real training engine on this device. Nothing on this page
              predicts a result: run the model and read its measured charts, boundary, and test
              scores.
            </p>
          </section>
        </article>
      </div>
    </div>
  );
}
