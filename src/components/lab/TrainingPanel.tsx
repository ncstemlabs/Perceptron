import { LEARNING_RATE_OPTIONS, useLab } from '../../state/labState';
import { Icon } from '../icons/Icon';
import { StatusBadge } from '../ui/StatusBadge';
import { fillStyle } from '../ui/fillStyle';

export function TrainingPanel() {
  const { state, dispatch } = useLab();
  const index = state.learningRateIndex;
  const learningRate = LEARNING_RATE_OPTIONS[index];
  const percent = (index / (LEARNING_RATE_OPTIONS.length - 1)) * 100;

  return (
    <section className="panel training-panel" aria-labelledby="training-title">
      <header className="panel-head">
        <div className="panel-heading">
          <p className="eyebrow">03 · Training</p>
          <h2 id="training-title" className="panel-title">
            Training
          </h2>
        </div>
        <StatusBadge tone="pending">Phase 2</StatusBadge>
      </header>

      <div className="notice notice--pending">
        <span className="notice-icon" aria-hidden="true">
          <Icon name="clock" size={16} />
        </span>
        <p>
          <strong>Training engine arrives in Phase 2.</strong> Start, pause, single step and
          reset activate when the engine is connected. No results are simulated.
        </p>
      </div>

      <div className="training-actions">
        <button type="button" className="btn btn--primary btn--block" disabled title="Available in Phase 2">
          <Icon name="play" size={15} />
          Start training
        </button>
        <div className="training-actions-row">
          <button type="button" className="btn btn-secondary" disabled title="Available in Phase 2">
            <Icon name="pause" size={15} />
            Pause
          </button>
          <button type="button" className="btn btn-secondary" disabled title="Available in Phase 2">
            <Icon name="step" size={15} />
            Single step
          </button>
          <button type="button" className="btn btn-secondary" disabled title="Available in Phase 2">
            <Icon name="reset" size={15} />
            Reset model
          </button>
        </div>
      </div>

      <div className="field">
        <div className="field-head">
          <label className="field-label" htmlFor="learning-rate">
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
          value={index}
          disabled
          onChange={(event) =>
            dispatch({ type: 'setLearningRateIndex', index: Number(event.target.value) })
          }
          style={fillStyle(percent)}
          aria-valuetext={learningRate.toFixed(3)}
        />
        <div className="field-scale">
          <span>{LEARNING_RATE_OPTIONS[0].toFixed(3)}</span>
          <span className="field-hint">Step size per weight update</span>
          <span>{LEARNING_RATE_OPTIONS[LEARNING_RATE_OPTIONS.length - 1].toFixed(3)}</span>
        </div>
      </div>

      <div className="epoch-block">
        <div className="epoch-head">
          <div>
            <p className="field-label">Epoch</p>
            <output className="epoch-value">0</output>
          </div>
          <div className="epoch-progress">
            <span className="field-label">Progress</span>
            <output className="epoch-percent">0%</output>
          </div>
        </div>
        <div
          className="progress"
          role="progressbar"
          aria-label="Training progress"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={0}
          aria-valuetext="0%"
        >
          <div className="progress-fill" style={{ width: '0%' }} />
        </div>
        <p className="epoch-note">Epoch counts and progress appear once the engine runs.</p>
      </div>
    </section>
  );
}
