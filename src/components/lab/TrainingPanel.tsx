import { ACTIVATIONS } from '../../engine';
import {
  BATCH_SIZE_OPTIONS,
  EPOCH_LIMITS,
  LEARNING_RATE_OPTIONS,
  useLab,
  useTraining,
  type TrainingSnapshot,
} from '../../state/labState';
import { TRAINING_STATUS_META } from '../../state/trainingStatus';
import { Icon, type IconName } from '../icons/Icon';
import { StatusBadge } from '../ui/StatusBadge';
import { fillStyle } from '../ui/fillStyle';

const EPOCH_SPAN = EPOCH_LIMITS.max - EPOCH_LIMITS.min;

function describeStatus(snapshot: TrainingSnapshot, epochs: number): string {
  switch (snapshot.status) {
    case 'idle':
      return `Ready. Start training runs ${epochs} epochs; one epoch advances a single step.`;
    case 'training':
      return `Mini-batch gradient descent is running. Epoch ${snapshot.epoch} of ${snapshot.targetEpoch}.`;
    case 'paused':
      return snapshot.epoch === 0
        ? 'Paused before the first epoch. Resume to start training.'
        : `Paused at epoch ${snapshot.epoch}. Resume to continue to epoch ${snapshot.targetEpoch}.`;
    case 'completed':
      return `Completed epoch ${snapshot.epoch}. Start training again to run ${epochs} more from these weights.`;
  }
}

interface PrimaryAction {
  label: string;
  icon: IconName;
  onClick: () => void;
  title: string;
}

export function TrainingPanel() {
  const { state, dispatch } = useLab();
  const {
    snapshot,
    start,
    pause,
    resume,
    trainOneEpoch,
    resetModel,
    restartWithNewWeights,
  } = useTraining();

  const status = snapshot.status;
  const badge = TRAINING_STATUS_META[status];
  const learningRate = LEARNING_RATE_OPTIONS[state.learningRateIndex];
  const learningRatePercent = (state.learningRateIndex / (LEARNING_RATE_OPTIONS.length - 1)) * 100;
  const batchSize = BATCH_SIZE_OPTIONS[state.batchSizeIndex];
  const batchPercent = (state.batchSizeIndex / (BATCH_SIZE_OPTIONS.length - 1)) * 100;
  const epochsPercent = ((state.epochs - EPOCH_LIMITS.min) / EPOCH_SPAN) * 100;
  const progress = Math.max(
    0,
    Math.min(100, snapshot.targetEpoch > 0 ? Math.round((snapshot.epoch / snapshot.targetEpoch) * 100) : 0),
  );

  const primary: PrimaryAction =
    status === 'training'
      ? { label: 'Pause', icon: 'pause', onClick: pause, title: 'Pause training after the current frame' }
      : status === 'paused'
        ? { label: 'Resume', icon: 'play', onClick: resume, title: 'Continue the current run' }
        : {
            label: 'Start training',
            icon: 'play',
            onClick: start,
            title:
              status === 'completed'
                ? `Train ${state.epochs} more epochs from the current weights`
                : `Train for ${state.epochs} epochs`,
          };

  return (
    <section
      id="training"
      className="panel training-panel lab-panel"
      aria-labelledby="training-title"
    >
      <header className="panel-head">
        <div className="panel-heading">
          <p className="eyebrow">03 · Training</p>
          <h2 id="training-title" tabIndex={-1} className="panel-title">
            Training
          </h2>
        </div>
        <StatusBadge tone={badge.tone}>{badge.label}</StatusBadge>
      </header>

      {snapshot.warning && (
        <div className="notice notice--pending" role="alert">
          <span className="notice-icon" aria-hidden="true">
            <Icon name="alert" size={16} />
          </span>
          <p>{snapshot.warning}</p>
        </div>
      )}

      <div className="training-actions">
        <button
          type="button"
          className="btn btn--primary btn--block"
          onClick={primary.onClick}
          title={primary.title}
        >
          <Icon name={primary.icon} size={15} />
          {primary.label}
        </button>
        <div className="training-actions-row">
          <button
            type="button"
            className="btn btn-secondary"
            onClick={trainOneEpoch}
            disabled={status === 'training'}
            title="Train exactly one epoch"
            aria-label="Train one epoch"
          >
            <Icon name="step" size={15} />
            1 epoch
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={resetModel}
            title="Reset to the initial weights for this seed"
            aria-label="Reset model"
          >
            <Icon name="reset" size={15} />
            Reset
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={restartWithNewWeights}
            title="Restart with new random weights"
            aria-label="Restart with new random weights"
          >
            <Icon name="refresh" size={15} />
            Restart
          </button>
        </div>
      </div>

      <div className="training-controls">
        <div className="field">
          <div className="field-head">
            <label
              className="field-label"
              htmlFor="learning-rate"
              title="Multiplies every gradient step: w ← w − η · ∂L/∂w"
            >
              Learning rate
            </label>
            <output className="field-value" htmlFor="learning-rate">
              {learningRate.toFixed(3)}
            </output>
          </div>
          <input
            id="learning-rate"
            className="slider"
            type="range"
            min={0}
            max={LEARNING_RATE_OPTIONS.length - 1}
            step={1}
            value={state.learningRateIndex}
            onChange={(event) =>
              dispatch({ type: 'setLearningRateIndex', index: Number(event.target.value) })
            }
            style={fillStyle(learningRatePercent)}
            aria-valuetext={learningRate.toFixed(3)}
            aria-describedby="learning-rate-hint"
          />
          <div className="field-scale" aria-hidden="true">
            <span>{LEARNING_RATE_OPTIONS[0].toFixed(3)}</span>
            <span>{LEARNING_RATE_OPTIONS[LEARNING_RATE_OPTIONS.length - 1].toFixed(3)}</span>
          </div>
          <p id="learning-rate-hint" className="field-hint field-hint--left">
            Step size for each weight update. Small values learn slowly; large values can overshoot.
          </p>
        </div>

        <div className="field">
          <div className="field-head">
            <label
              className="field-label"
              htmlFor="training-epochs"
              title="Length of one training run. One epoch is one full pass over the training points."
            >
              Epochs per run
            </label>
            <output className="field-value" htmlFor="training-epochs">
              {state.epochs}
            </output>
          </div>
          <input
            id="training-epochs"
            className="slider"
            type="range"
            min={EPOCH_LIMITS.min}
            max={EPOCH_LIMITS.max}
            step={EPOCH_LIMITS.step}
            value={state.epochs}
            onChange={(event) => dispatch({ type: 'setEpochs', epochs: Number(event.target.value) })}
            style={fillStyle(epochsPercent)}
            aria-valuetext={`${state.epochs} epochs per run`}
            aria-describedby="training-epochs-hint"
          />
          <div className="field-scale" aria-hidden="true">
            <span>{EPOCH_LIMITS.min}</span>
            <span>{EPOCH_LIMITS.max}</span>
          </div>
          <p id="training-epochs-hint" className="field-hint field-hint--left">
            One epoch is one full pass over the training points.
          </p>
        </div>

        <div className="field">
          <div className="field-head">
            <label
              className="field-label"
              htmlFor="batch-size"
              title="Mini-batch size: how many samples are averaged into one weight update"
            >
              Batch size
            </label>
            <output className="field-value" htmlFor="batch-size">
              {batchSize}
            </output>
          </div>
          <input
            id="batch-size"
            className="slider"
            type="range"
            min={0}
            max={BATCH_SIZE_OPTIONS.length - 1}
            step={1}
            value={state.batchSizeIndex}
            onChange={(event) =>
              dispatch({ type: 'setBatchSizeIndex', index: Number(event.target.value) })
            }
            style={fillStyle(batchPercent)}
            aria-valuetext={`${batchSize} samples per weight update`}
            aria-describedby="batch-size-hint"
          />
          <div className="field-scale" aria-hidden="true">
            <span>{BATCH_SIZE_OPTIONS[0]}</span>
            <span>{BATCH_SIZE_OPTIONS[BATCH_SIZE_OPTIONS.length - 1]}</span>
          </div>
          <p id="batch-size-hint" className="field-hint field-hint--left">
            Samples averaged into one weight update. Smaller batches update more often.
          </p>
        </div>

        <div className="field">
          <span
            className="field-label"
            id="activation-label"
            title="Activation function applied inside every hidden layer"
          >
            Hidden activation
          </span>
          <div className="segmented" role="radiogroup" aria-labelledby="activation-label">
            {ACTIVATIONS.map((item) => {
              const selected = state.activation === item.id;
              return (
                <label
                  key={item.id}
                  className={`segmented-option${selected ? ' is-selected' : ''}`}
                  title={`${item.formula} · ${item.initialisation} initialisation`}
                >
                  <input
                    type="radio"
                    name="hidden-activation"
                    value={item.id}
                    className="sr-only"
                    checked={selected}
                    onChange={() => dispatch({ type: 'setActivation', activation: item.id })}
                  />
                  {item.name}
                </label>
              );
            })}
          </div>
          <p className="field-hint field-hint--left">Output layer always uses sigmoid</p>
        </div>
      </div>

      <div className="epoch-block">
        <div className="epoch-head">
          <div>
            <p className="field-label">Epoch</p>
            <output className="epoch-value" aria-label={`Epoch ${snapshot.epoch}`}>
              {snapshot.epoch}
            </output>
          </div>
          <div className="epoch-progress">
            <span className="field-label">Target {snapshot.targetEpoch}</span>
            <output className="epoch-percent">{progress}%</output>
          </div>
        </div>
        <div
          className="progress"
          role="progressbar"
          aria-label="Training progress"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={progress}
          aria-valuetext={`${progress}% — epoch ${snapshot.epoch} of ${snapshot.targetEpoch}`}
        >
          <div className="progress-fill" style={{ width: `${progress}%` }} />
        </div>
        <p className="epoch-note">{describeStatus(snapshot, state.epochs)}</p>
        <p className="training-seed">
          Weight init seed <span className="mono">{snapshot.weightSeed}</span>
        </p>
      </div>
    </section>
  );
}
