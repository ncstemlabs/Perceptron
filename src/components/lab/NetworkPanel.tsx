import {
  ARCHITECTURE_LIMITS,
  architectureSignature,
  countTrainableParameters,
  layerParameterCounts,
} from '../../engine';
import { useLab } from '../../state/labState';
import { Icon } from '../icons/Icon';
import { StatusBadge } from '../ui/StatusBadge';
import { NetworkDiagram } from './NetworkDiagram';

export function NetworkPanel() {
  const { state, dispatch } = useLab();
  const { architecture } = state;
  const { hiddenLayers } = architecture;
  const { min: minLayers, max: maxLayers } = ARCHITECTURE_LIMITS.hiddenLayers;
  const { min: minNeurons, max: maxNeurons } = ARCHITECTURE_LIMITS.neuronsPerLayer;

  const totalParameters = countTrainableParameters(architecture);
  const signature = architectureSignature(architecture);
  const breakdown = layerParameterCounts(architecture);

  return (
    <section
      id="network"
      className="panel network-panel lab-panel"
      aria-labelledby="network-title"
    >
      <header className="panel-head">
        <div className="panel-heading">
          <p className="eyebrow">02 · Architecture</p>
          <h2 id="network-title" tabIndex={-1} className="panel-title">
            Network architecture
          </h2>
        </div>
        <StatusBadge tone="ready">Operational</StatusBadge>
      </header>

      <div className="diagram-stage">
        <NetworkDiagram architecture={architecture} />
      </div>

      <div className="arch-controls">
        <div className="arch-controls-head">
          <div>
            <h3 className="subhead">Hidden layers</h3>
            <p className="subnote">
              {hiddenLayers.length} of {maxLayers} · {minNeurons}–{maxNeurons} neurons each
            </p>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn--sm"
            onClick={() => dispatch({ type: 'addHiddenLayer' })}
            disabled={hiddenLayers.length >= maxLayers}
          >
            <Icon name="plus" size={15} />
            Add layer
          </button>
        </div>

        <ul className="layer-list">
          {hiddenLayers.map((units, index) => (
            <li key={index} className="layer-row">
              <span className="layer-tag" aria-hidden="true">
                H{index + 1}
              </span>
              <span className="layer-name">Hidden layer {index + 1}</span>
              <div className="stepper" role="group" aria-label={`Neurons in hidden layer ${index + 1}`}>
                <button
                  type="button"
                  className="stepper-btn"
                  onClick={() =>
                    dispatch({ type: 'setHiddenNeurons', index, neurons: units - 1 })
                  }
                  disabled={units <= minNeurons}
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
                  onClick={() =>
                    dispatch({ type: 'setHiddenNeurons', index, neurons: units + 1 })
                  }
                  disabled={units >= maxNeurons}
                  aria-label={`Add one neuron to hidden layer ${index + 1}`}
                >
                  <Icon name="plus" size={14} />
                </button>
              </div>
              <button
                type="button"
                className="icon-btn icon-btn--danger layer-remove"
                onClick={() => dispatch({ type: 'removeHiddenLayer', index })}
                disabled={hiddenLayers.length <= minLayers}
                aria-label={`Remove hidden layer ${index + 1}`}
                title={
                  hiddenLayers.length <= minLayers
                    ? 'At least one hidden layer is required'
                    : `Remove hidden layer ${index + 1}`
                }
              >
                <Icon name="trash" size={15} />
              </button>
            </li>
          ))}
        </ul>
      </div>

      <div className="breakdown">
        <div className="breakdown-head">
          <span>Transition</span>
          <span>Parameters</span>
        </div>
        <ul className="breakdown-list">
          {breakdown.map((count, index) => {
            const from = index === 0 ? 'Input' : `Hidden ${index}`;
            const to = index === breakdown.length - 1 ? 'Output' : `Hidden ${index + 1}`;
            return (
              <li key={index}>
                <span>
                  {from} → {to}
                </span>
                <span className="mono">{count}</span>
              </li>
            );
          })}
        </ul>
      </div>

      <footer className="param-footer">
        <div className="param-copy">
          <p className="param-label">Trainable parameters</p>
          <p className="param-formula">{signature} · weights and biases</p>
        </div>
        <output className="param-value" aria-label={`${totalParameters} trainable parameters`}>
          {totalParameters.toLocaleString('en-US')}
        </output>
      </footer>
    </section>
  );
}
