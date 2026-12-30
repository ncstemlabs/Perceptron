import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BoundaryPlot } from '../components/compare/BoundaryPlot';
import { ActivationPicker } from '../components/controls/ActivationPicker';
import { ArchitectureEditor } from '../components/controls/ArchitectureEditor';
import { SliderField } from '../components/controls/SliderField';
import { Icon } from '../components/icons/Icon';
import { DatasetGlyph } from '../components/lab/DatasetGlyph';
import { formatAccuracy, formatLoss } from '../components/lab/format';
import { StatusBadge } from '../components/ui/StatusBadge';
import { DATASETS, generateDataset, getDatasetInfo, type DatasetId } from '../datasets';
import { ACTIVATIONS, DEFAULT_TEST_FRACTION, splitTrainTest } from '../engine';
import { getExperiment } from '../experiments/presets';
import { clearComparePrefill, getComparePrefill } from '../state/compareHandoff';
import {
  COMPARE_HIDDEN_LAYER_LIMITS,
  COMPARE_NEURON_LIMITS,
  COMPARE_NOISE_LIMITS,
  COMPARE_SAMPLE_LIMITS,
  DEFAULT_COMPARE_DATA,
  DEFAULT_COMPARE_MODEL_A,
  DEFAULT_COMPARE_MODEL_B,
  DEFAULT_COMPARE_WEIGHT_SEED,
  betterSide,
  collectComparison,
  compareParameterCount,
  compareSignature,
  createCompareSession,
  describeComparison,
  normaliseCompareData,
  normaliseCompareModel,
  type CompareDataConfig,
  type CompareModelConfig,
  type ComparisonResult,
  type ComparisonSide,
} from '../state/comparison';
import {
  BATCH_SIZE_OPTIONS,
  EPOCH_LIMITS,
  LEARNING_RATE_OPTIONS,
} from '../state/labState';
import { nextSeed } from '../state/seeds';

interface CompareInitial {
  data: CompareDataConfig;
  modelA: CompareModelConfig;
  modelB: CompareModelConfig;
  source: string | null;
}

function readInitialSetup(): CompareInitial {
  const prefill = getComparePrefill();
  if (prefill) {
    return {
      data: normaliseCompareData(prefill.data),
      modelA: normaliseCompareModel(prefill.modelA),
      modelB: normaliseCompareModel(prefill.modelB),
      source: prefill.source ?? null,
    };
  }
  return {
    data: normaliseCompareData(DEFAULT_COMPARE_DATA),
    modelA: normaliseCompareModel(DEFAULT_COMPARE_MODEL_A),
    modelB: normaliseCompareModel(DEFAULT_COMPARE_MODEL_B),
    source: null,
  };
}

function activationLabel(name: CompareModelConfig['activation']): string {
  return ACTIVATIONS.find((item) => item.id === name)?.name ?? name;
}

/** Train accuracy minus test accuracy, shown in signed percentage points. */
function formatGap(gap: number): string {
  const sign = gap >= 0 ? '+' : '−';
  return `${sign}${(Math.abs(gap) * 100).toFixed(1)} pts`;
}

function sideLabel(side: 'a' | 'b'): string {
  return side === 'a' ? 'Model A' : 'Model B';
}

interface ModelProgress {
  epoch: number;
  target: number;
}

interface RunProgress {
  a: ModelProgress;
  b: ModelProgress;
}

interface ActiveRun {
  cancelled: boolean;
  frame: number | null;
}

interface ModelCardProps {
  side: 'a' | 'b';
  config: CompareModelConfig;
  disabled: boolean;
  onChange: (patch: Partial<CompareModelConfig>) => void;
}

function ModelCard({ side, config, disabled, onChange }: ModelCardProps) {
  const prefix = `compare-${side}`;
  const learningRate = LEARNING_RATE_OPTIONS[config.learningRateIndex];
  const batchSize = BATCH_SIZE_OPTIONS[config.batchSizeIndex];
  const hasHidden = config.hiddenLayers.length > 0;

  return (
    <section
      className={`panel compare-model compare-model--${side}`}
      aria-labelledby={`${prefix}-title`}
    >
      <header className="compare-model-head">
        <div className="compare-model-title-row">
          <span className={`compare-mark compare-mark--${side}`} aria-hidden="true" />
          <h2 id={`${prefix}-title`} className="compare-model-title">
            {sideLabel(side)}
          </h2>
          <StatusBadge tone={side === 'a' ? 'active' : 'pending'}>
            {side === 'a' ? 'Configuration A' : 'Configuration B'}
          </StatusBadge>
        </div>
        <p className="compare-model-sub">
          <span className="mono">{compareSignature(config)}</span>
          {' · '}
          <span className="mono">{compareParameterCount(config).toLocaleString('en-US')}</span>{' '}
          trainable parameters
        </p>
      </header>

      <div className="config-grid">
        <div className="config-span">
          <p className="config-label">Hidden layers</p>
          <ArchitectureEditor
            hiddenLayers={config.hiddenLayers}
            minLayers={COMPARE_HIDDEN_LAYER_LIMITS.min}
            maxLayers={COMPARE_HIDDEN_LAYER_LIMITS.max}
            minNeurons={COMPARE_NEURON_LIMITS.min}
            maxNeurons={COMPARE_NEURON_LIMITS.max}
            onChange={(hiddenLayers) => onChange({ hiddenLayers })}
            zeroLayerNote="No hidden layers. This model is a linear classifier: it applies the sigmoid directly to a weighted sum of the inputs, so its decision boundary is a straight line."
            maxLayersNote="At most 4 hidden layers"
            disabled={disabled}
          />
        </div>

        <div className="config-span">
          <p className="config-label" id={`${prefix}-activation-label`}>
            Hidden activation
          </p>
          <ActivationPicker
            name={`${prefix}-activation`}
            value={config.activation}
            labelledBy={`${prefix}-activation-label`}
            onChange={(activation) => onChange({ activation })}
            disabled={disabled}
          />
          <p className="field-hint field-hint--left">
            {hasHidden
              ? 'Output layer always uses sigmoid. Initialisation: He for ReLU, Xavier for Tanh and Sigmoid.'
              : 'Only the sigmoid output layer is used; the activation choice does not change this model.'}
          </p>
        </div>

        <SliderField
          id={`${prefix}-learning-rate`}
          label="Learning rate"
          valueText={learningRate.toFixed(3)}
          min={0}
          max={LEARNING_RATE_OPTIONS.length - 1}
          step={1}
          value={config.learningRateIndex}
          onChange={(index) => onChange({ learningRateIndex: index })}
          scaleMin={LEARNING_RATE_OPTIONS[0].toFixed(3)}
          scaleMax={LEARNING_RATE_OPTIONS[LEARNING_RATE_OPTIONS.length - 1].toFixed(3)}
          hint="Step size for each weight update."
          ariaValueText={`Learning rate ${learningRate.toFixed(3)}`}
          disabled={disabled}
        />

        <SliderField
          id={`${prefix}-batch-size`}
          label="Batch size"
          valueText={String(batchSize)}
          min={0}
          max={BATCH_SIZE_OPTIONS.length - 1}
          step={1}
          value={config.batchSizeIndex}
          onChange={(index) => onChange({ batchSizeIndex: index })}
          scaleMin={String(BATCH_SIZE_OPTIONS[0])}
          scaleMax={String(BATCH_SIZE_OPTIONS[BATCH_SIZE_OPTIONS.length - 1])}
          hint="Samples averaged into one weight update."
          ariaValueText={`${batchSize} samples per weight update`}
          disabled={disabled}
        />

        <div className="config-span">
          <SliderField
            id={`${prefix}-epochs`}
            label="Epochs"
            valueText={String(config.epochs)}
            min={EPOCH_LIMITS.min}
            max={EPOCH_LIMITS.max}
            step={EPOCH_LIMITS.step}
            value={config.epochs}
            onChange={(epochs) => onChange({ epochs })}
            scaleMin={String(EPOCH_LIMITS.min)}
            scaleMax={String(EPOCH_LIMITS.max)}
            hint="One epoch is one full pass over the training points."
            ariaValueText={`${config.epochs} epochs`}
            disabled={disabled}
          />
        </div>
      </div>
    </section>
  );
}

function ProgressRow({
  side,
  progress,
}: {
  side: 'a' | 'b';
  progress: ModelProgress;
}) {
  const percent =
    progress.target > 0
      ? Math.max(0, Math.min(100, Math.round((progress.epoch / progress.target) * 100)))
      : 0;
  return (
    <div className="compare-progress-row">
      <div className="compare-progress-label">
        <span className={`compare-mark compare-mark--${side}`} aria-hidden="true" />
        <span className="compare-progress-name">{sideLabel(side)}</span>
        <span className="mono compare-progress-epoch">
          Epoch {progress.epoch} of {progress.target}
        </span>
        <span className="mono compare-progress-percent">{percent}%</span>
      </div>
      <div
        className="progress"
        role="progressbar"
        aria-label={`${sideLabel(side)} training progress`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        aria-valuetext={`Epoch ${progress.epoch} of ${progress.target}`}
      >
        <div className={`progress-fill progress-fill--${side}`} style={{ width: `${percent}%` }} />
      </div>
    </div>
  );
}

interface MetricRow {
  label: string;
  a: string;
  b: string;
  better?: ComparisonSide;
  emphasis?: boolean;
}

export function ComparePage() {
  const [initial] = useState<CompareInitial>(readInitialSetup);
  const [data, setData] = useState<CompareDataConfig>(initial.data);
  const [modelA, setModelA] = useState<CompareModelConfig>(initial.modelA);
  const [modelB, setModelB] = useState<CompareModelConfig>(initial.modelB);
  const [source] = useState<string | null>(initial.source);
  const [progress, setProgress] = useState<RunProgress | null>(null);
  const [result, setResult] = useState<ComparisonResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const runRef = useRef<ActiveRun | null>(null);
  const verdictRef = useRef<HTMLHeadingElement>(null);
  const runButtonRef = useRef<HTMLButtonElement>(null);

  const running = progress !== null;

  // The prefill is consumed once this page has captured it.
  useEffect(() => {
    clearComparePrefill();
  }, []);

  // When a comparison finishes, the button that started it is gone; move focus
  // to the verdict so keyboard and screen-reader users land on the result.
  useEffect(() => {
    if (!result) return;
    verdictRef.current?.focus();
  }, [result]);

  // Stop any scheduled frame when the page unmounts.
  useEffect(
    () => () => {
      const run = runRef.current;
      if (run) {
        run.cancelled = true;
        if (run.frame !== null) cancelAnimationFrame(run.frame);
        runRef.current = null;
      }
    },
    [],
  );

  const sourceExperiment = source ? getExperiment(source) : null;
  const prefillBase = sourceExperiment?.compare ?? null;
  const datasetInfo = getDatasetInfo(data.datasetId);

  const counts = useMemo(() => {
    const dataset = generateDataset(data.datasetId, {
      samples: data.samples,
      noise: data.noise,
      seed: data.seed,
    });
    const split = splitTrainTest(dataset, { testFraction: DEFAULT_TEST_FRACTION, seed: data.seed });
    return { total: dataset.length, train: split.train.length, test: split.test.length };
  }, [data]);

  const prefillMatches = useMemo(() => {
    if (!prefillBase) return false;
    const d = normaliseCompareData(prefillBase.data);
    const a = normaliseCompareModel(prefillBase.modelA);
    const b = normaliseCompareModel(prefillBase.modelB);
    return (
      JSON.stringify(d) === JSON.stringify(data) &&
      JSON.stringify(a) === JSON.stringify(modelA) &&
      JSON.stringify(b) === JSON.stringify(modelB)
    );
  }, [prefillBase, data, modelA, modelB]);

  const invalidate = useCallback(() => {
    setResult(null);
    setError(null);
  }, []);

  const stopRun = useCallback(() => {
    const run = runRef.current;
    if (run) {
      run.cancelled = true;
      if (run.frame !== null) cancelAnimationFrame(run.frame);
      runRef.current = null;
    }
  }, []);

  const startComparison = () => {
    if (runRef.current) return;
    setResult(null);
    setError(null);
    const session = createCompareSession(data, modelA, modelB);
    const run: ActiveRun = { cancelled: false, frame: null };
    runRef.current = run;
    session.controllerA.start();
    session.controllerB.start();
    setProgress({
      a: { epoch: 0, target: session.setupA.epochs },
      b: { epoch: 0, target: session.setupB.epochs },
    });

    const finish = () => {
      runRef.current = null;
      const snapA = session.controllerA.getSnapshot();
      const snapB = session.controllerB.getSnapshot();
      const comparison = collectComparison(session, snapA, snapB);
      setProgress(null);
      if (!comparison.a.latest || !comparison.b.latest) {
        setResult(null);
        setError(
          'Training stopped before the first epoch for at least one model. Lower the learning rate, then compare again.',
        );
        return;
      }
      setResult(comparison);
    };

    const step = () => {
      run.frame = null;
      if (run.cancelled) return;
      // Small slices per frame keep the page responsive while both models train.
      if (session.controllerA.getStatus() === 'training') session.controllerA.advance(6);
      if (session.controllerB.getStatus() === 'training') session.controllerB.advance(6);
      const snapA = session.controllerA.getSnapshot();
      const snapB = session.controllerB.getSnapshot();
      if (snapA.status !== 'training' && snapB.status !== 'training') {
        finish();
        return;
      }
      setProgress({
        a: { epoch: snapA.epoch, target: snapA.targetEpoch },
        b: { epoch: snapB.epoch, target: snapB.targetEpoch },
      });
      run.frame = requestAnimationFrame(step);
    };

    run.frame = requestAnimationFrame(step);
  };

  const cancelComparison = () => {
    stopRun();
    setProgress(null);
    setResult(null);
    setError(null);
    // The Cancel button unmounts; return focus to the button that starts a run.
    requestAnimationFrame(() => runButtonRef.current?.focus());
  };

  const selectDataset = (datasetId: DatasetId) => {
    if (running) return;
    const info = getDatasetInfo(datasetId);
    setData((previous) =>
      normaliseCompareData({ ...previous, datasetId, noise: info.defaultNoise }),
    );
    invalidate();
  };

  const updateData = (patch: Partial<CompareDataConfig>) => {
    if (running) return;
    setData((previous) => normaliseCompareData({ ...previous, ...patch }));
    invalidate();
  };

  const regenerate = () => {
    if (running) return;
    setData((previous) => normaliseCompareData({ ...previous, seed: nextSeed(previous.seed) }));
    invalidate();
  };

  const updateModel = (side: 'a' | 'b', patch: Partial<CompareModelConfig>) => {
    if (running) return;
    const setter = side === 'a' ? setModelA : setModelB;
    setter((previous) => normaliseCompareModel({ ...previous, ...patch }));
    invalidate();
  };

  const resetSetup = () => {
    if (running) return;
    if (prefillBase) {
      setData(normaliseCompareData(prefillBase.data));
      setModelA(normaliseCompareModel(prefillBase.modelA));
      setModelB(normaliseCompareModel(prefillBase.modelB));
    } else {
      setData(normaliseCompareData(DEFAULT_COMPARE_DATA));
      setModelA(normaliseCompareModel(DEFAULT_COMPARE_MODEL_A));
      setModelB(normaliseCompareModel(DEFAULT_COMPARE_MODEL_B));
    }
    invalidate();
  };

  const metricsA = result?.a.latest ?? null;
  const metricsB = result?.b.latest ?? null;
  const verdict = metricsA && metricsB ? describeComparison(metricsA, metricsB) : null;

  const rows: MetricRow[] = [];
  if (result && metricsA && metricsB) {
    const { a, b } = result;
    const aGap = metricsA.trainAccuracy - metricsA.testAccuracy;
    const bGap = metricsB.trainAccuracy - metricsB.testAccuracy;
    rows.push(
      { label: 'Architecture', a: a.signature, b: b.signature },
      { label: 'Hidden activation', a: activationLabel(a.activation), b: activationLabel(b.activation) },
      {
        label: 'Trainable parameters',
        a: a.parameterCount.toLocaleString('en-US'),
        b: b.parameterCount.toLocaleString('en-US'),
      },
      {
        label: 'Epochs trained',
        a: `${a.completedEpochs} of ${a.epochs}`,
        b: `${b.completedEpochs} of ${b.epochs}`,
      },
      { label: 'Learning rate', a: a.learningRate.toFixed(3), b: b.learningRate.toFixed(3) },
      { label: 'Batch size', a: String(a.batchSize), b: String(b.batchSize) },
      {
        label: 'Training loss',
        a: formatLoss(metricsA.trainLoss),
        b: formatLoss(metricsB.trainLoss),
        better: betterSide(metricsA.trainLoss, metricsB.trainLoss, false),
        emphasis: true,
      },
      {
        label: 'Test loss',
        a: formatLoss(metricsA.testLoss),
        b: formatLoss(metricsB.testLoss),
        better: betterSide(metricsA.testLoss, metricsB.testLoss, false),
        emphasis: true,
      },
      {
        label: 'Training accuracy',
        a: formatAccuracy(metricsA.trainAccuracy),
        b: formatAccuracy(metricsB.trainAccuracy),
        better: betterSide(metricsA.trainAccuracy, metricsB.trainAccuracy, true),
        emphasis: true,
      },
      {
        label: 'Test accuracy',
        a: formatAccuracy(metricsA.testAccuracy),
        b: formatAccuracy(metricsB.testAccuracy),
        better: betterSide(metricsA.testAccuracy, metricsB.testAccuracy, true),
        emphasis: true,
      },
      { label: 'Train–test accuracy gap', a: formatGap(aGap), b: formatGap(bGap) },
    );
  }

  return (
    <div className="container page compare-page">
      <header className="page-head">
        <p className="eyebrow">Compare · Two models, one dataset</p>
        <h1 className="page-title">Model comparison</h1>
        <p className="page-lead">
          Train two configurations on exactly the same points and the same train/test split.
          Compare architecture, parameter counts, losses, accuracies, and decision boundaries.
          Held-out test scores show which model generalises better; training accuracy alone does
          not.
        </p>
      </header>

      {sourceExperiment && prefillBase && (
        <p className="compare-prefill-note">
          <span className="compare-prefill-icon" aria-hidden="true">
            <Icon name="activity" size={15} />
          </span>
          {prefillMatches ? (
            <span>
              Prefilled from{' '}
              <a href="#/experiments">
                Experiment {sourceExperiment.index} · {sourceExperiment.title}
              </a>
              . Run the comparison to see the real measurements.
            </span>
          ) : (
            <span>
              Started from Experiment {sourceExperiment.index} · {sourceExperiment.title}. The
              configuration has changed; restore it with “Restore experiment setup” below.
            </span>
          )}
        </p>
      )}

      <div className="compare-stack">
        <section className="panel compare-data" aria-labelledby="compare-data-title">
          <header className="panel-head">
            <div className="panel-heading">
              <p className="eyebrow">Shared data</p>
              <h2 id="compare-data-title" tabIndex={-1} className="panel-title">
                One dataset, one split
              </h2>
            </div>
            <StatusBadge tone="ready">
              {counts.train} train · {counts.test} test
            </StatusBadge>
          </header>

          <div className="compare-data-layout">
            <fieldset className="dataset-picker compare-dataset-picker" disabled={running}>
              <legend className="sr-only">Dataset for both models</legend>
              <div className="dataset-grid">
                {DATASETS.map((dataset) => {
                  const selected = dataset.id === data.datasetId;
                  return (
                    <label
                      key={dataset.id}
                      className={`dataset-option${selected ? ' is-selected' : ''}${running ? ' is-disabled' : ''}`}
                    >
                      <input
                        type="radio"
                        name="compare-dataset"
                        value={dataset.id}
                        checked={selected}
                        onChange={() => selectDataset(dataset.id)}
                        className="sr-only"
                      />
                      <DatasetGlyph id={dataset.id} />
                      <span className="dataset-option-name">{dataset.name}</span>
                    </label>
                  );
                })}
              </div>
            </fieldset>

            <div className="compare-data-controls">
              <p className="compare-data-note">
                {datasetInfo.description} <span className="chip">{datasetInfo.property}</span>
              </p>

              <div className="control-grid compare-data-sliders">
                <SliderField
                  id="compare-samples"
                  label="Samples"
                  valueText={String(data.samples)}
                  min={COMPARE_SAMPLE_LIMITS.min}
                  max={COMPARE_SAMPLE_LIMITS.max}
                  step={COMPARE_SAMPLE_LIMITS.step}
                  value={data.samples}
                  onChange={(samples) => updateData({ samples })}
                  scaleMin={String(COMPARE_SAMPLE_LIMITS.min)}
                  scaleMax={String(COMPARE_SAMPLE_LIMITS.max)}
                  hint="Total points. The split holds out one fifth for testing."
                  ariaValueText={`${data.samples} samples`}
                  disabled={running}
                />
                <SliderField
                  id="compare-noise"
                  label="Noise"
                  valueText={data.noise.toFixed(2)}
                  min={COMPARE_NOISE_LIMITS.min}
                  max={COMPARE_NOISE_LIMITS.max}
                  step={COMPARE_NOISE_LIMITS.step}
                  value={data.noise}
                  onChange={(noise) => updateData({ noise })}
                  scaleMin="Clean"
                  scaleMax="Noisy"
                  hint="Spread added around the ideal shape of the dataset."
                  ariaValueText={`Noise level ${data.noise.toFixed(2)}`}
                  disabled={running}
                />
              </div>

              <div className="compare-data-foot">
                <span className="seed-label">
                  Seed <span className="mono">{data.seed}</span>
                </span>
                <span className="compare-split-note">
                  Stratified 80/20 split · same points for both models
                </span>
                <button
                  type="button"
                  className="btn btn-secondary btn--sm"
                  onClick={regenerate}
                  disabled={running}
                  title="Generate a new dataset with a new seed for both models"
                >
                  <Icon name="refresh" size={15} />
                  Regenerate points
                </button>
              </div>
            </div>
          </div>
        </section>

        <div className="compare-models">
          <ModelCard
            side="a"
            config={modelA}
            disabled={running}
            onChange={(patch) => updateModel('a', patch)}
          />
          <ModelCard
            side="b"
            config={modelB}
            disabled={running}
            onChange={(patch) => updateModel('b', patch)}
          />
        </div>

        <section className="panel compare-action-panel" aria-label="Run the comparison">
          {error && (
            <div className="notice notice--pending" role="alert">
              <span className="notice-icon" aria-hidden="true">
                <Icon name="alert" size={16} />
              </span>
              <p>{error}</p>
            </div>
          )}

          {progress ? (
            <div className="compare-progress" aria-live="polite">
              <div className="compare-progress-head">
                <div>
                  <p className="compare-progress-title">Training both models…</p>
                  <p className="compare-progress-sub">
                    Both use the same {counts.total} points and the same split. Results appear when
                    both finish.
                  </p>
                </div>
                <button
                  type="button"
                  className="btn btn-secondary btn--sm"
                  onClick={cancelComparison}
                >
                  <Icon name="close" size={14} />
                  Cancel
                </button>
              </div>
              <ProgressRow side="a" progress={progress.a} />
              <ProgressRow side="b" progress={progress.b} />
            </div>
          ) : (
            <div className="compare-run-row">
              <div className="compare-run-copy">
                <p className="compare-run-title">
                  {result ? 'Train again with these configurations' : 'Ready to compare'}
                </p>
                <p className="compare-run-note">
                  Both models start from weight seed {DEFAULT_COMPARE_WEIGHT_SEED} and train on the
                  same {counts.total} points ({counts.train} train, {counts.test} test). Training
                  runs locally in your browser.
                </p>
              </div>
              <div className="compare-run-actions">
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={resetSetup}
                  title={
                    prefillBase
                      ? 'Restore the experiment’s dataset and both model configurations'
                      : 'Restore the default dataset and both model configurations'
                  }
                >
                  <Icon name="reset" size={15} />
                  {prefillBase ? 'Restore experiment setup' : 'Reset to defaults'}
                </button>
                <button
                  ref={runButtonRef}
                  type="button"
                  className="btn btn--primary"
                  onClick={startComparison}
                >
                  <Icon name="play" size={15} />
                  {result ? 'Train again' : 'Compare models'}
                </button>
              </div>
            </div>
          )}
        </section>

        {result && metricsA && metricsB && verdict ? (
          <div className="compare-results" aria-busy={running}>
            {(result.a.warning || result.b.warning) && (
              <div className="notice notice--pending" role="alert">
                <span className="notice-icon" aria-hidden="true">
                  <Icon name="alert" size={16} />
                </span>
                <div className="compare-warning-copy">
                  {result.a.warning && (
                    <p>
                      <strong>Model A:</strong> {result.a.warning} Stored after epoch{' '}
                      {result.a.completedEpochs} of {result.a.epochs}.
                    </p>
                  )}
                  {result.b.warning && (
                    <p>
                      <strong>Model B:</strong> {result.b.warning} Stored after epoch{' '}
                      {result.b.completedEpochs} of {result.b.epochs}.
                    </p>
                  )}
                </div>
              </div>
            )}

            <section className="panel compare-verdict" aria-labelledby="compare-verdict-title">
              <div className="compare-verdict-top">
                <p className="eyebrow">Verdict from the measured results</p>
                <StatusBadge tone="ready">Comparison complete</StatusBadge>
              </div>
              <h2
                id="compare-verdict-title"
                ref={verdictRef}
                tabIndex={-1}
                className="compare-verdict-headline"
              >
                {verdict.headline}
              </h2>
              <p className="compare-verdict-copy">{verdict.explanation}</p>
              <p className="compare-verdict-reminder">
                <span className="compare-reminder-icon" aria-hidden="true">
                  <Icon name="alert" size={15} />
                </span>
                <span>
                  <strong>A higher training accuracy does not automatically mean a better model.</strong>{' '}
                  Test metrics are measured on points neither model used for learning. Prefer the
                  model that classifies more held-out points with a lower test loss, and check that
                  the gap between its training and test scores is small.
                </span>
              </p>
            </section>

            <section className="panel compare-table-panel" aria-labelledby="compare-table-title">
              <header className="panel-head">
                <div className="panel-heading">
                  <p className="eyebrow">Measured metrics</p>
                  <h2 id="compare-table-title" tabIndex={-1} className="panel-title">
                    Side by side
                  </h2>
                </div>
                <span className="plot-count">
                  {result.totalPoints} pts · {result.trainPoints} train · {result.testPoints} test
                </span>
              </header>

              <div className="compare-table-wrap">
                <table className="compare-table">
                  <caption className="sr-only">
                    Comparison of Model A and Model B trained on the same dataset and train/test
                    split
                  </caption>
                  <thead>
                    <tr>
                      <th scope="col">Metric</th>
                      <th scope="col">
                        <span className="compare-mark compare-mark--a" aria-hidden="true" />
                        Model A
                      </th>
                      <th scope="col">
                        <span className="compare-mark compare-mark--b" aria-hidden="true" />
                        Model B
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((row) => (
                      <tr key={row.label} className={row.emphasis ? 'is-emphasis' : undefined}>
                        <th scope="row">{row.label}</th>
                        <td className={row.better === 'A' ? 'is-better' : undefined}>
                          <span className="mono">{row.a}</span>
                          {row.better === 'A' && (
                            <>
                              <span className="better-mark" aria-hidden="true">
                                Better
                              </span>
                              <span className="sr-only"> (better)</span>
                            </>
                          )}
                        </td>
                        <td className={row.better === 'B' ? 'is-better' : undefined}>
                          <span className="mono">{row.b}</span>
                          {row.better === 'B' && (
                            <>
                              <span className="better-mark" aria-hidden="true">
                                Better
                              </span>
                              <span className="sr-only"> (better)</span>
                            </>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <p className="compare-table-note">
                Loss is mean binary cross-entropy (lower is better). Accuracy is the share of
                correct predictions (higher is better). Train–test gap = training accuracy − test
                accuracy in percentage points; a negative value means the test score was higher.
              </p>
            </section>

            <div className="compare-plots">
              <BoundaryPlot
                label="Model A"
                mark="a"
                signature={result.a.signature}
                model={result.a.model}
                split={result.split}
                testAccuracy={metricsA.testAccuracy}
                testLoss={metricsA.testLoss}
              />
              <BoundaryPlot
                label="Model B"
                mark="b"
                signature={result.b.signature}
                model={result.b.model}
                split={result.split}
                testAccuracy={metricsB.testAccuracy}
                testLoss={metricsB.testLoss}
              />
            </div>
          </div>
        ) : !running && !error ? (
          <section className="panel compare-empty" aria-label="No comparison yet">
            <span className="compare-empty-icon" aria-hidden="true">
              <Icon name="activity" size={20} />
            </span>
            <h2 className="compare-empty-title">No comparison yet</h2>
            <p className="compare-empty-copy">
              Choose two configurations, then select Compare models. Both models train on the same
              points and the same train/test split, and their metrics and decision boundaries
              appear here.
            </p>
          </section>
        ) : null}
      </div>
    </div>
  );
}
