import { ARCHITECTURE_LIMITS, architectureSignature, countTrainableParameters } from '../../engine';
import { Icon } from '../icons/Icon';

interface ArchitectureEditorProps {
  hiddenLayers: number[];
  onChange: (layers: number[]) => void;
  /** Minimum hidden layers allowed (0 permits a linear classifier). */
  minLayers?: number;
  maxLayers?: number;
  minNeurons?: number;
  maxNeurons?: number;
  /** Shown when there are no hidden layers. */
  zeroLayerNote?: string;
  /** Tooltip on the add button when the layer limit is reached. */
  maxLayersNote?: string;
  disabled?: boolean;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/**
 * Hidden-layer editor shared by the Experiments configurator and the Model
 * comparison cards. It uses the same layer rows, steppers, and limit checks
 * as the Laboratory's architecture panel.
 */
export function ArchitectureEditor({
  hiddenLayers,
  onChange,
  minLayers = 0,
  maxLayers = ARCHITECTURE_LIMITS.hiddenLayers.max,
  minNeurons = ARCHITECTURE_LIMITS.neuronsPerLayer.min,
  maxNeurons = ARCHITECTURE_LIMITS.neuronsPerLayer.max,
  zeroLayerNote,
  maxLayersNote,
  disabled = false,
}: ArchitectureEditorProps) {
  const architecture = { inputSize: 2, hiddenLayers, outputSize: 1 };

  const setUnits = (index: number, units: number) => {
    if (disabled) return;
    const next = clamp(Math.round(units), minNeurons, maxNeurons);
    onChange(hiddenLayers.map((value, position) => (position === index ? next : value)));
  };

  const addLayer = () => {
    if (disabled || hiddenLayers.length >= maxLayers) return;
    const copyFrom = hiddenLayers[hiddenLayers.length - 1] ?? 8;
    onChange([...hiddenLayers, clamp(copyFrom, minNeurons, maxNeurons)]);
  };

  const removeLayer = (index: number) => {
    if (disabled || hiddenLayers.length <= minLayers) return;
    onChange(hiddenLayers.filter((_, position) => position !== index));
  };

  const atMax = hiddenLayers.length >= maxLayers;

  return (
    <div className="arch-editor">
      {hiddenLayers.length > 0 ? (
        <ul className="layer-list">
          {hiddenLayers.map((units, index) => (
            <li key={index} className="layer-row">
              <span className="layer-tag" aria-hidden="true">
                H{index + 1}
              </span>
              <span className="layer-name">Hidden layer {index + 1}</span>
              <div
                className="stepper"
                role="group"
                aria-label={`Neurons in hidden layer ${index + 1}`}
              >
                <button
                  type="button"
                  className="stepper-btn"
                  onClick={() => setUnits(index, units - 1)}
                  disabled={disabled || units <= minNeurons}
                  aria-label={`Remove one neuron from hidden layer ${index + 1}`}
                >
                  <Icon name="minus" size={14} />
                </button>
                <output className="stepper-value" aria-label={`${units} neurons`}>
                  {units}
                </output>
                <button
                  type="button"
                  className="stepper-btn"
                  onClick={() => setUnits(index, units + 1)}
                  disabled={disabled || units >= maxNeurons}
                  aria-label={`Add one neuron to hidden layer ${index + 1}`}
                >
                  <Icon name="plus" size={14} />
                </button>
              </div>
              <button
                type="button"
                className="icon-btn icon-btn--danger layer-remove"
                onClick={() => removeLayer(index)}
                disabled={disabled || hiddenLayers.length <= minLayers}
                aria-label={`Remove hidden layer ${index + 1}`}
                title={
                  hiddenLayers.length <= minLayers
                    ? minLayers === 0
                      ? 'No hidden layers: a linear model'
                      : 'At least one hidden layer is required'
                    : `Remove hidden layer ${index + 1}`
                }
              >
                <Icon name="trash" size={15} />
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <p className="arch-empty-note">
          {zeroLayerNote ?? 'No hidden layers: the model is a linear classifier.'}
        </p>
      )}

      <div className="arch-editor-foot">
        <span className="arch-editor-summary">
          <span className="mono">{architectureSignature(architecture)}</span>
          {' · '}
          <span className="mono">{countTrainableParameters(architecture).toLocaleString('en-US')}</span>{' '}
          trainable parameters
        </span>
        <button
          type="button"
          className="btn btn-secondary btn--sm"
          onClick={addLayer}
          disabled={disabled || atMax}
          title={atMax ? (maxLayersNote ?? `At most ${maxLayers} hidden layers`) : 'Add a hidden layer'}
        >
          <Icon name="plus" size={15} />
          Add layer
        </button>
      </div>
    </div>
  );
}
