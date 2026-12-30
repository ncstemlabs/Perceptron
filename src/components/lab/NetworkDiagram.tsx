import {
  memo,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import { architectureSignature, countTrainableParameters, type Network } from '../../engine';
import { usePlot, useProbe, useTraining } from '../../state/labState';
import { VISUAL_INTERVAL_MS, useVisualEpoch } from '../../state/useVisualEpoch';
import {
  activationStrength,
  computeActivationSnapshot,
  edgeOpacity,
  edgeStrokeWidth,
  maxAbsWeight,
  weightTone,
  type ActivationSnapshot,
} from '../../visualization/networkView';
import { formatSigned } from './format';

const VIEW_WIDTH = 640;
const PADDING_X = 58;
const TIP_W = 214;
const TIP_H = 150;

type LayerKind = 'input' | 'hidden' | 'output';

interface LayerSpec {
  kind: LayerKind;
  units: number;
  name: string;
  countLabel: string;
}

interface LayerLayout extends LayerSpec {
  key: string;
  layerIndex: number;
  x: number;
  ys: number[];
}

interface EdgeLayout {
  key: string;
  layerIndex: number;
  from: number;
  to: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

type Hit =
  | { kind: 'node'; key: string; layerIndex: number; index: number }
  | { kind: 'edge'; key: string; layerIndex: number; from: number; to: number };

interface TipPosition {
  left: number;
  top: number;
}

function describeUnits(units: number, kind: LayerKind): string {
  if (kind === 'input') return `${units} features`;
  if (kind === 'output') return `${units} output`;
  return `${units} ${units === 1 ? 'neuron' : 'neurons'}`;
}

function activationLabel(activation: Network['activation']): string {
  if (activation === 'relu') return 'ReLU';
  if (activation === 'tanh') return 'Tanh';
  return 'Sigmoid';
}

/** Squared distance from point (px, py) to segment (x1, y1)–(x2, y2). */
function segmentDistanceSq(px: number, py: number, x1: number, y1: number, x2: number, y2: number): number {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const lengthSq = dx * dx + dy * dy;
  let t = lengthSq > 0 ? ((px - x1) * dx + (py - y1) * dy) / lengthSq : 0;
  t = Math.max(0, Math.min(1, t));
  const cx = x1 + t * dx;
  const cy = y1 + t * dy;
  return (px - cx) ** 2 + (py - cy) ** 2;
}

interface EdgeLayerProps {
  edges: EdgeLayout[];
  network: Network;
  visualEpoch: number;
  activeEdgeKey: string | null;
  /** When a neuron is hovered, its incoming and outgoing edges stay bright. */
  activeNodeLayer: number | null;
  activeNodeIndex: number | null;
}

/**
 * All connections. Each line's thickness is |w| / max|w| and its colour is the
 * sign of w (blue positive, rose negative). Memoised: hovering a neuron or
 * moving the probe does not rebuild these lines, and weights only redraw at
 * the visual throttle.
 */
const EdgeLayer = memo(function EdgeLayer({
  edges,
  network,
  visualEpoch,
  activeEdgeKey,
  activeNodeLayer,
  activeNodeIndex,
}: EdgeLayerProps) {
  const lines = useMemo(() => {
    const maxAbs = maxAbsWeight(network);
    return edges.map((edge) => {
      const weight = network.layers[edge.layerIndex].weights[edge.to][edge.from];
      const tone = weightTone(weight);
      let className = `net-edge net-edge--${tone}`;
      if (activeEdgeKey !== null) {
        className += edge.key === activeEdgeKey ? ' is-active' : ' is-dimmed';
      } else if (activeNodeLayer !== null && activeNodeIndex !== null) {
        // Incoming edges end at this neuron; outgoing edges start from it.
        const incoming = edge.layerIndex === activeNodeLayer - 1 && edge.to === activeNodeIndex;
        const outgoing = edge.layerIndex === activeNodeLayer && edge.from === activeNodeIndex;
        className += incoming || outgoing ? ' is-active' : ' is-dimmed';
      }
      return {
        key: edge.key,
        x1: edge.x1,
        y1: edge.y1,
        x2: edge.x2,
        y2: edge.y2,
        className,
        width: edgeStrokeWidth(weight, maxAbs).toFixed(2),
        opacity: edgeOpacity(weight, maxAbs).toFixed(3),
      };
    });
  }, [edges, network, visualEpoch, activeEdgeKey, activeNodeLayer, activeNodeIndex]);

  const focus = activeEdgeKey ? edges.find((edge) => edge.key === activeEdgeKey) ?? null : null;
  const focusTone =
    focus !== null
      ? weightTone(network.layers[focus.layerIndex].weights[focus.to][focus.from])
      : null;

  return (
    <g aria-hidden="true" className="net-edges">
      {lines.map((line) => (
        <line
          key={line.key}
          className={line.className}
          x1={line.x1}
          y1={line.y1}
          x2={line.x2}
          y2={line.y2}
          strokeWidth={line.width}
          strokeOpacity={line.opacity}
        />
      ))}
      {focus && focusTone && (
        <line
          className={`net-edge-focus net-edge-focus--${focusTone}`}
          x1={focus.x1}
          y1={focus.y1}
          x2={focus.x2}
          y2={focus.y2}
        />
      )}
    </g>
  );
});

interface DiagramTooltip {
  title: string;
  rows: Array<{ label: string; value: string }>;
}

/** Numerical details for a hovered or pinned neuron / connection. */
function hitStillExists(hit: Hit, layers: LayerLayout[], edges: EdgeLayout[]): boolean {
  if (hit.kind === 'node') {
    const layer = layers[hit.layerIndex];
    return layer !== undefined && hit.index >= 0 && hit.index < layer.ys.length;
  }
  return edges.some((edge) => edge.key === hit.key);
}

function describeHit(
  hit: Hit,
  network: Network,
  activation: ActivationSnapshot,
  layers: LayerLayout[],
): DiagramTooltip {
  const lastLayer = network.layers.length - 1;

  if (hit.kind === 'node') {
    if (hit.layerIndex === 0) {
      const feature = hit.index === 0 ? 'x₁' : 'x₂';
      return {
        title: `Input · ${feature}`,
        rows: [{ label: 'Feature value', value: formatSigned(activation.input[hit.index] ?? 0, 3) }],
      };
    }
    if (hit.layerIndex === layers.length - 1) {
      return {
        title: 'Output neuron',
        rows: [
          { label: 'P(class 1)', value: activation.output.toFixed(4) },
          { label: 'Logit z', value: formatSigned(activation.outputPre, 3) },
          { label: 'Bias b', value: formatSigned(network.layers[lastLayer].biases[0], 3) },
          { label: 'Predicted class', value: activation.output >= 0.5 ? '1' : '0' },
        ],
      };
    }
    const hiddenIndex = hit.layerIndex - 1;
    const value = activation.hidden[hiddenIndex]?.[hit.index] ?? 0;
    const pre = activation.hiddenPre[hiddenIndex]?.[hit.index] ?? 0;
    const bias = network.layers[hiddenIndex].biases[hit.index] ?? 0;
    return {
      title: `${layers[hit.layerIndex].name} · Neuron ${hit.index + 1}`,
      rows: [
        { label: 'Activation a', value: formatSigned(value, 3) },
        { label: 'Pre-activation z', value: formatSigned(pre, 3) },
        { label: 'Bias b', value: formatSigned(bias, 3) },
        {
          label: 'Function',
          value: `${activationLabel(network.activation)}(${formatSigned(pre, 3)})`,
        },
      ],
    };
  }

  const weight = network.layers[hit.layerIndex].weights[hit.to][hit.from];
  const sourceActivation =
    hit.layerIndex === 0
      ? activation.input[hit.from] ?? 0
      : activation.hidden[hit.layerIndex - 1]?.[hit.from] ?? 0;
  const sourceName =
    hit.layerIndex === 0
      ? `Input ${hit.from === 0 ? 'x₁' : 'x₂'}`
      : `${layers[hit.layerIndex].name} · Neuron ${hit.from + 1}`;
  const targetName =
    hit.layerIndex === lastLayer
      ? 'Output'
      : `${layers[hit.layerIndex + 1].name} · Neuron ${hit.to + 1}`;
  return {
    title: `${sourceName} → ${targetName}`,
    rows: [
      { label: 'Weight w', value: formatSigned(weight, 3) },
      { label: 'Source activation a', value: formatSigned(sourceActivation, 3) },
      { label: 'Contribution w · a', value: formatSigned(weight * sourceActivation, 3) },
    ],
  };
}

/**
 * Interactive network diagram.
 *
 * Every visual value is real: node circles grow brighter with the actual
 * activation of the probe point (the point hovered or pinned in the decision
 * map, else the first test point), edge thickness follows |weight|, and edge
 * colour follows the sign of the weight. Hovering (or tapping) a neuron or
 * connection shows its numbers in a tooltip.
 */
export function NetworkDiagram() {
  const { model, snapshot } = useTraining();
  const { defaultProbe } = usePlot();
  const { probe } = useProbe();
  const visualEpoch = useVisualEpoch(snapshot.status, snapshot.epoch, VISUAL_INTERVAL_MS);

  const activePoint = probe ?? defaultProbe;
  const probeX = activePoint ? activePoint.sample.x : 0;
  const probeY = activePoint ? activePoint.sample.y : 0;

  // Geometry, weights, and activations all come from the same model object.
  // An architecture edit reaches the controller one effect later, so deriving
  // the layout from the model (not the edited configuration) keeps the diagram
  // consistent on every render, including the render between click and sync.
  const architecture = model.architecture;
  const totalParameters = countTrainableParameters(architecture);
  const signature = architectureSignature(architecture);

  const layout = useMemo(() => {
    const specs: LayerSpec[] = [
      {
        kind: 'input',
        units: architecture.inputSize,
        name: 'Input',
        countLabel: describeUnits(architecture.inputSize, 'input'),
      },
      ...architecture.hiddenLayers.map((units, index) => ({
        kind: 'hidden' as const,
        units,
        name: `Hidden ${index + 1}`,
        countLabel: describeUnits(units, 'hidden'),
      })),
      {
        kind: 'output',
        units: architecture.outputSize,
        name: 'Output',
        countLabel: describeUnits(architecture.outputSize, 'output'),
      },
    ];

    const maxUnits = Math.max(...specs.map((spec) => spec.units));
    const stepY = maxUnits <= 8 ? 34 : maxUnits <= 12 ? 27 : 20;
    const diagramHeight = Math.max(260, (maxUnits - 1) * stepY + 64);
    const radius = maxUnits <= 6 ? 11 : maxUnits <= 10 ? 9.4 : maxUnits <= 14 ? 7.8 : 6.6;
    const haloPad = maxUnits <= 10 ? 5 : 3.6;
    const columnGap = (VIEW_WIDTH - PADDING_X * 2) / Math.max(1, specs.length - 1);
    const centerY = diagramHeight / 2;

    const layerLayout: LayerLayout[] = specs.map((spec, layerIndex) => ({
      ...spec,
      key: `${spec.kind}-${layerIndex}`,
      layerIndex,
      x: PADDING_X + layerIndex * columnGap,
      ys: Array.from(
        { length: spec.units },
        (_, neuronIndex) => centerY + (neuronIndex - (spec.units - 1) / 2) * stepY,
      ),
    }));

    const edgeList: EdgeLayout[] = [];
    for (let layerIndex = 0; layerIndex < layerLayout.length - 1; layerIndex += 1) {
      const from = layerLayout[layerIndex];
      const to = layerLayout[layerIndex + 1];
      for (let a = 0; a < from.ys.length; a += 1) {
        for (let b = 0; b < to.ys.length; b += 1) {
          edgeList.push({
            key: `${layerIndex}-${a}-${b}`,
            layerIndex,
            from: a,
            to: b,
            x1: from.x,
            y1: from.ys[a],
            x2: to.x,
            y2: to.ys[b],
          });
        }
      }
    }

    return { layers: layerLayout, edges: edgeList, height: diagramHeight, nodeRadius: radius, haloPadding: haloPad };
  }, [model]);

  const { layers, edges, height, nodeRadius, haloPadding } = layout;

  // Real activations of the probe point; refreshed at the visual throttle.
  const activation = useMemo(
    () => computeActivationSnapshot(model, [probeX, probeY]),
    // visualEpoch advances as weights change; model is mutated in place.
    [model, visualEpoch, probeX, probeY],
  );

  const nodeViews = useMemo(
    () =>
      layers.map((layer, layerIndex) => {
        if (layer.kind === 'input') {
          return layer.ys.map((_, neuronIndex) => ({
            strength: activationStrength(
              'input',
              model.activation,
              activation.input[neuronIndex] ?? 0,
            ),
          }));
        }
        if (layer.kind === 'output') {
          return [{ strength: activationStrength('output', model.activation, activation.output) }];
        }
        const hiddenIndex = layerIndex - 1;
        const values = activation.hidden[hiddenIndex] ?? [];
        let peak = 0;
        for (const value of values) {
          const magnitude = Math.abs(value);
          if (Number.isFinite(magnitude) && magnitude > peak) peak = magnitude;
        }
        return layer.ys.map((_, neuronIndex) => ({
          strength: activationStrength(
            'hidden',
            model.activation,
            values[neuronIndex] ?? 0,
            peak,
          ),
        }));
      }),
    [layers, activation, model.activation],
  );

  const svgRef = useRef<SVGSVGElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<Hit | null>(null);
  const [hoverTip, setHoverTip] = useState<TipPosition | null>(null);
  const [pinnedHit, setPinnedHit] = useState<Hit | null>(null);
  const [pinnedTip, setPinnedTip] = useState<TipPosition | null>(null);

  // A new model (architecture, activation, dataset, reset) makes stored hit
  // keys meaningless. Validity is also checked during render so a stale pin
  // can never read outside the current layers.
  useEffect(() => {
    setHover(null);
    setHoverTip(null);
    setPinnedHit(null);
    setPinnedTip(null);
  }, [model]);

  const coordsFor = (clientX: number, clientY: number) => {
    const svg = svgRef.current;
    const wrap = wrapRef.current;
    if (!svg || !wrap) return null;
    const rect = svg.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;
    const wrapRect = wrap.getBoundingClientRect();
    return {
      vx: ((clientX - rect.left) / rect.width) * VIEW_WIDTH,
      vy: ((clientY - rect.top) / rect.height) * height,
      localX: clientX - wrapRect.left,
      localY: clientY - wrapRect.top,
      wrapWidth: wrapRect.width,
      wrapHeight: wrapRect.height,
    };
  };

  const hitTest = (vx: number, vy: number): Hit | null => {
    let bestNode: Hit | null = null;
    let bestNodeDist = (nodeRadius + 6) ** 2;
    for (let layerIndex = 0; layerIndex < layers.length; layerIndex += 1) {
      const layer = layers[layerIndex];
      for (let neuronIndex = 0; neuronIndex < layer.ys.length; neuronIndex += 1) {
        const dx = vx - layer.x;
        const dy = vy - layer.ys[neuronIndex];
        const dist = dx * dx + dy * dy;
        if (dist <= bestNodeDist) {
          bestNodeDist = dist;
          bestNode = { kind: 'node', key: `${layerIndex}-${neuronIndex}`, layerIndex, index: neuronIndex };
        }
      }
    }
    if (bestNode) return bestNode;

    let bestEdge: Hit | null = null;
    let bestEdgeDist = 5.5 ** 2;
    for (const edge of edges) {
      const dist = segmentDistanceSq(vx, vy, edge.x1, edge.y1, edge.x2, edge.y2);
      if (dist <= bestEdgeDist) {
        bestEdgeDist = dist;
        bestEdge = {
          kind: 'edge',
          key: edge.key,
          layerIndex: edge.layerIndex,
          from: edge.from,
          to: edge.to,
        };
      }
    }
    return bestEdge;
  };

  const placeTip = (
    localX: number,
    localY: number,
    wrapWidth: number,
    wrapHeight: number,
  ): TipPosition => {
    let left = localX + 14;
    if (left + TIP_W > wrapWidth - 4) left = localX - TIP_W - 14;
    left = Math.max(4, Math.min(left, Math.max(4, wrapWidth - TIP_W - 4)));
    const wantedTop = localY + 18;
    let top = wantedTop + TIP_H > wrapHeight - 4 ? localY - TIP_H - 12 : wantedTop;
    top = Math.max(4, Math.min(top, Math.max(4, wrapHeight - TIP_H - 4)));
    return { left, top };
  };

  const handlePointerMove = (event: ReactPointerEvent<SVGSVGElement>) => {
    if (event.pointerType === 'touch') return;
    const coords = coordsFor(event.clientX, event.clientY);
    if (!coords) return;
    const hit = hitTest(coords.vx, coords.vy);
    if ((hit?.key ?? null) !== (hover?.key ?? null)) {
      setHover(hit);
      setHoverTip(
        hit ? placeTip(coords.localX, coords.localY, coords.wrapWidth, coords.wrapHeight) : null,
      );
    }
  };

  const handlePointerLeave = () => {
    setHover(null);
    setHoverTip(null);
  };

  const handleClick = (event: ReactMouseEvent<SVGSVGElement>) => {
    const coords = coordsFor(event.clientX, event.clientY);
    if (!coords) return;
    const hit = hitTest(coords.vx, coords.vy);
    if (!hit) {
      setPinnedHit(null);
      setPinnedTip(null);
      return;
    }
    if (pinnedHit?.key === hit.key) {
      setPinnedHit(null);
      setPinnedTip(null);
      return;
    }
    setPinnedHit(hit);
    setPinnedTip(placeTip(coords.localX, coords.localY, coords.wrapWidth, coords.wrapHeight));
  };

  const candidateHit = hover ?? pinnedHit;
  const displayedHit =
    candidateHit && hitStillExists(candidateHit, layers, edges) ? candidateHit : null;
  const tipPosition = displayedHit ? (hover ? hoverTip : pinnedTip) : null;
  const tooltip = displayedHit ? describeHit(displayedHit, model, activation, layers) : null;
  const activeNodeKey = displayedHit?.kind === 'node' ? displayedHit.key : null;
  const activeEdgeKey = displayedHit?.kind === 'edge' ? displayedHit.key : null;
  const activeNodeLayer = displayedHit?.kind === 'node' ? displayedHit.layerIndex : null;
  const activeNodeIndex = displayedHit?.kind === 'node' ? displayedHit.index : null;

  const probeDescription = activePoint
    ? `${activePoint.split === 'train' ? 'train' : 'test'} point ${activePoint.index} of class ${activePoint.sample.label} at (${formatSigned(probeX, 2)}, ${formatSigned(probeY, 2)})`
    : 'origin';
  const ariaLabel = `Fully connected neural network with layer sizes ${signature}, and ${totalParameters} trainable parameters. Active probe: ${probeDescription}. Output probability P(class 1) = ${activation.output.toFixed(3)} after epoch ${snapshot.epoch}.`;

  return (
    <div className="diagram" ref={wrapRef}>
      <div className="net-legend" aria-hidden="true">
        <span className="net-legend-item">
          <span className="net-legend-swatch net-legend-swatch--pos" />
          positive weight
        </span>
        <span className="net-legend-item">
          <span className="net-legend-swatch net-legend-swatch--neg" />
          negative weight
        </span>
        <span className="net-legend-item">
          <span className="net-legend-weight" />
          thicker = larger |w|
        </span>
        <span className="net-legend-item">
          <span className="net-legend-glow" />
          brighter = stronger activation
        </span>
      </div>

      <svg
        ref={svgRef}
        className="diagram-svg"
        viewBox={`0 0 ${VIEW_WIDTH} ${height}`}
        role="img"
        aria-label={ariaLabel}
        onPointerMove={handlePointerMove}
        onPointerLeave={handlePointerLeave}
        onPointerCancel={handlePointerLeave}
        onClick={handleClick}
      >
        <EdgeLayer
          edges={edges}
          network={model}
          visualEpoch={visualEpoch}
          activeEdgeKey={activeEdgeKey}
          activeNodeLayer={activeNodeLayer}
          activeNodeIndex={activeNodeIndex}
        />

        <g aria-hidden="true" className="net-nodes">
          {layers.map((layer, layerIndex) => (
            <g key={layer.key}>
              {layer.ys.map((y, neuronIndex) => {
                const strength = nodeViews[layerIndex]?.[neuronIndex]?.strength ?? 0;
                const nodeKey = `${layerIndex}-${neuronIndex}`;
                const active = activeNodeKey === nodeKey;
                const dotRadius = nodeRadius * (0.84 + 0.24 * strength);
                const haloRadius = nodeRadius + haloPadding + 4 * strength;
                const haloOpacity = (0.06 + 0.3 * strength).toFixed(3);
                const dotOpacity = (0.32 + 0.68 * strength).toFixed(3);
                return (
                  <g
                    key={nodeKey}
                    className={`net-node net-node--${layer.kind}${active ? ' is-active' : ''}`}
                    data-node={nodeKey}
                    style={{
                      transform: `translate(${layer.x}px, ${y}px)`,
                      animationDelay: `${Math.min(layerIndex * 40, 160)}ms`,
                    }}
                  >
                    <circle
                      className="net-node-halo"
                      r={haloRadius}
                      fillOpacity={haloOpacity}
                    />
                    <circle
                      className="net-node-dot"
                      r={dotRadius}
                      fillOpacity={dotOpacity}
                    />
                    {active && (
                      <circle className="net-node-ring" r={nodeRadius + haloPadding + 3.4} />
                    )}
                  </g>
                );
              })}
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

      <div className="diagram-probe">
        <span className="diagram-probe-main">
          {activePoint && (
            <span
              className={`legend-dot legend-dot--class${activePoint.sample.label}`}
              aria-hidden="true"
            />
          )}
          <span className="diagram-probe-label">Probe</span>
          {activePoint && (
            <>
              <span>
                {activePoint.split === 'train' ? 'Train' : 'Test'} #{activePoint.index}
              </span>
              <span className="mono">
                ({formatSigned(probeX, 2)}, {formatSigned(probeY, 2)})
              </span>
              <span>class {activePoint.sample.label}</span>
            </>
          )}
        </span>
        <span className="diagram-probe-output">
          P(class 1) = <strong className="mono">{activation.output.toFixed(3)}</strong>
        </span>
      </div>

      <p className="diagram-hint">
        Hover or tap a neuron or connection for its numbers. Hover or pin a point in the decision map
        to change the probe.
      </p>

      {displayedHit && tooltip && tipPosition && (
        <div
          className="diagram-tip"
          role="tooltip"
          style={{ left: tipPosition.left, top: tipPosition.top }}
        >
          <p className="diagram-tip-title">{tooltip.title}</p>
          <dl className="diagram-tip-rows">
            {tooltip.rows.map((row) => (
              <div key={row.label}>
                <dt>{row.label}</dt>
                <dd className="mono">{row.value}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}
    </div>
  );
}
