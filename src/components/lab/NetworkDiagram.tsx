import { useMemo } from 'react';
import {
  architectureSignature,
  countTrainableParameters,
  type NetworkArchitecture,
} from '../../engine';

const VIEW_WIDTH = 560;
const PADDING_X = 48;

type LayerKind = 'input' | 'hidden' | 'output';

interface LayerSpec {
  kind: LayerKind;
  units: number;
  name: string;
  countLabel: string;
}

interface LayerLayout extends LayerSpec {
  key: string;
  x: number;
  ys: number[];
}

interface EdgeLayout {
  key: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

function describeUnits(units: number, kind: LayerKind): string {
  if (kind === 'input') return `${units} features`;
  if (kind === 'output') return `${units} output`;
  return `${units} ${units === 1 ? 'neuron' : 'neurons'}`;
}

export function NetworkDiagram({ architecture }: { architecture: NetworkArchitecture }) {
  const totalParameters = countTrainableParameters(architecture);
  const signature = architectureSignature(architecture);

  const { layers, edges, height, nodeRadius, haloPadding, edgeOpacity } = useMemo(() => {
    const specs: LayerSpec[] = [
      { kind: 'input', units: architecture.inputSize, name: 'Input', countLabel: describeUnits(architecture.inputSize, 'input') },
      ...architecture.hiddenLayers.map((units, index) => ({
        kind: 'hidden' as const,
        units,
        name: `Hidden ${index + 1}`,
        countLabel: describeUnits(units, 'hidden'),
      })),
      { kind: 'output', units: architecture.outputSize, name: 'Output', countLabel: describeUnits(architecture.outputSize, 'output') },
    ];

    const maxUnits = Math.max(...specs.map((spec) => spec.units));
    const stepY = maxUnits <= 8 ? 30 : maxUnits <= 12 ? 25 : 19;
    const diagramHeight = Math.max(224, (maxUnits - 1) * stepY + 44);
    const radius = maxUnits <= 6 ? 10 : maxUnits <= 10 ? 8.6 : maxUnits <= 14 ? 7.2 : 6.2;
    const haloPad = maxUnits <= 10 ? 4.5 : 3.2;
    const columnGap = (VIEW_WIDTH - PADDING_X * 2) / Math.max(1, specs.length - 1);
    const centerY = diagramHeight / 2;

    const layout: LayerLayout[] = specs.map((spec, layerIndex) => ({
      ...spec,
      key: `${spec.kind}-${layerIndex}`,
      x: PADDING_X + layerIndex * columnGap,
      ys: Array.from(
        { length: spec.units },
        (_, neuronIndex) => centerY + (neuronIndex - (spec.units - 1) / 2) * stepY,
      ),
    }));

    const edgeList: EdgeLayout[] = [];
    for (let layerIndex = 0; layerIndex < layout.length - 1; layerIndex += 1) {
      const from = layout[layerIndex];
      const to = layout[layerIndex + 1];
      for (let a = 0; a < from.ys.length; a += 1) {
        for (let b = 0; b < to.ys.length; b += 1) {
          edgeList.push({
            key: `${layerIndex}-${a}-${b}`,
            x1: from.x,
            y1: from.ys[a],
            x2: to.x,
            y2: to.ys[b],
          });
        }
      }
    }

    const largestPair = specs
      .slice(1)
      .reduce((largest, spec, index) => Math.max(largest, spec.units * specs[index].units), 0);
    const opacity = largestPair > 100 ? 0.055 : largestPair > 40 ? 0.085 : largestPair > 16 ? 0.115 : 0.15;

    return {
      layers: layout,
      edges: edgeList,
      height: diagramHeight,
      nodeRadius: radius,
      haloPadding: haloPad,
      edgeOpacity: opacity,
    };
  }, [architecture]);

  const ariaLabel = `Fully connected neural network with layer sizes ${signature}, and ${totalParameters} trainable parameters.`;

  return (
    <div className="diagram">
      <svg
        className="diagram-svg"
        viewBox={`0 0 ${VIEW_WIDTH} ${height}`}
        role="img"
        aria-label={ariaLabel}
      >
        <g aria-hidden="true">
          {edges.map((edge) => (
            <line
              key={edge.key}
              className="net-edge"
              x1={edge.x1}
              y1={edge.y1}
              x2={edge.x2}
              y2={edge.y2}
              strokeOpacity={edgeOpacity}
            />
          ))}
        </g>
        <g aria-hidden="true">
          {layers.map((layer, layerIndex) => (
            <g key={layer.key}>
              {layer.ys.map((y, neuronIndex) => (
                <g
                  key={`${layer.key}-${neuronIndex}`}
                  className={`net-node net-node--${layer.kind}`}
                  style={{
                    transform: `translate(${layer.x}px, ${y}px)`,
                    animationDelay: `${Math.min(layerIndex * 40, 160)}ms`,
                  }}
                >
                  <circle className="net-node-halo" r={nodeRadius + haloPadding} />
                  <circle className="net-node-dot" r={nodeRadius} />
                </g>
              ))}
            </g>
          ))}
        </g>
      </svg>

      <div className="diagram-labels" aria-hidden="true">
        {layers.map((layer) => (
          <div
            key={layer.key}
            className="diagram-label"
            style={{ left: `${(layer.x / VIEW_WIDTH) * 100}%` }}
          >
            <span className="diagram-label-name">{layer.name}</span>
            <span className="diagram-label-count">{layer.countLabel}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
