import {
  memo,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import { classFromProbability, predictProbability } from '../../engine';
import { useThemeVersion } from '../../hooks/useThemeVersion';
import { usePlot, useProbe, useTraining, type PlotPoint } from '../../state/labState';
import { useVisualEpoch } from '../../state/useVisualEpoch';
import { parseCssColor } from '../../visualization/colors';
import {
  DECISION_GRID_RESOLUTION,
  FEATURE_EXTENT,
  computeDecisionField,
  extractBoundarySegments,
} from '../../visualization/decisionField';
import {
  DEFAULT_HEATMAP_PALETTE,
  paintDecisionHeatmap,
  type HeatmapPalette,
} from '../../visualization/heatmap';
import { inspectSample } from '../../visualization/networkView';
import { formatSigned } from './format';
import { PlotSummary } from './PlotSummary';

const VIEW_W = 640;
const PLOT = { left: 44, top: 28, size: 576 };
const VIEW_H = PLOT.top + PLOT.size + 44;
const GRID_VALUES = [-1, -0.5, 0, 0.5, 1];
const TICK_VALUES = [-1, 0, 1];
/** Canvas pixels per side: one per decision-field vertex (65 for 64 × 64 cells). */
const FIELD_SIZE = DECISION_GRID_RESOLUTION + 1;
const TIP_W = 196;
const TIP_H = 142;

/** The canvas sits exactly over the plot square of the SVG (same viewBox). */
const CANVAS_STYLE = {
  left: `${(PLOT.left / VIEW_W) * 100}%`,
  top: `${(PLOT.top / VIEW_H) * 100}%`,
  width: `${(PLOT.size / VIEW_W) * 100}%`,
  height: `${(PLOT.size / VIEW_H) * 100}%`,
};

function toX(value: number): number {
  return PLOT.left + ((value + 1) / 2) * PLOT.size;
}

function toY(value: number): number {
  return PLOT.top + ((1 - value) / 2) * PLOT.size;
}

function tickLabel(value: number): string {
  return value === -1 ? '−1' : String(value);
}

function readPalette(element: HTMLElement | null): HeatmapPalette {
  const fallback = DEFAULT_HEATMAP_PALETTE;
  if (!element) return fallback;
  const styles = getComputedStyle(element);
  return {
    background: parseCssColor(styles.getPropertyValue('--plot-bg')) ?? fallback.background,
    class0: parseCssColor(styles.getPropertyValue('--cyan')) ?? fallback.class0,
    class1: parseCssColor(styles.getPropertyValue('--violet')) ?? fallback.class1,
    minAlpha: fallback.minAlpha,
    maxAlpha: fallback.maxAlpha,
  };
}

interface TipPosition {
  left: number;
  top: number;
}

interface CursorRegion {
  x: number;
  y: number;
}

/** Keep a tooltip fully inside the plot stage (px relative to the stage). */
function clampedTip(x: number, y: number, width: number, height: number): TipPosition {
  let left = x + 14;
  if (left + TIP_W > width - 4) left = x - TIP_W - 14;
  left = Math.max(4, Math.min(left, Math.max(4, width - TIP_W - 4)));
  let top = y - TIP_H - 12;
  if (top < 4) top = y + 16;
  top = Math.max(4, Math.min(top, Math.max(4, height - TIP_H - 4)));
  return { left, top };
}

interface PointsLayerProps {
  points: PlotPoint[];
  activeKey: string | null;
  pinnedKey: string | null;
  animationKey: string;
}

/**
 * All dataset points, drawn as real split members: training points are filled
 * circles, test points are hollow rings. Memoised so training snapshots do
 * not rebuild the point cloud; the ring marks the active network probe.
 */
const PointsLayer = memo(function PointsLayer({
  points,
  activeKey,
  pinnedKey,
  animationKey,
}: PointsLayerProps) {
  const active = activeKey ? points.find((point) => point.key === activeKey) ?? null : null;
  return (
    <g key={animationKey} className="scatter-points">
      {points.map((point) => {
        const cx = toX(point.sample.x);
        const cy = toY(point.sample.y);
        const pinned = point.key === pinnedKey;
        return (
          <g key={point.key}>
            {pinned && <circle className="plot-pin-ring" cx={cx} cy={cy} r={8.8} />}
            <circle
              className={`plot-point plot-point--class${point.sample.label} plot-point--${point.split}${pinned ? ' is-pinned' : ''}`}
              cx={cx}
              cy={cy}
              r={point.split === 'train' ? 4.5 : 5}
            />
          </g>
        );
      })}
      {active && (
        <circle
          className="plot-probe-ring"
          cx={toX(active.sample.x)}
          cy={toY(active.sample.y)}
          r={11.5}
        />
      )}
    </g>
  );
});

interface DecisionMapProps {
  datasetName: string;
  /** Changing this key replays the short fade-in for the point cloud. */
  animationKey: string;
}

/**
 * Large interactive 2D classification visualisation.
 *
 * - Heatmap canvas: P(class 1) sampled on a 64 × 64 cell grid (65 × 65
 *   vertices) from the current network, blended with each class colour by
 *   confidence.
 * - Boundary path: P = 0.5 contour extracted from the same grid.
 * - Points: every training point (filled) and test point (hollow ring).
 * - Probe: hover a point to inspect it and feed it to the network diagram;
 *   click to pin it. Hovering empty space reads the predicted region.
 *
 * The grid and contour refresh at most every ~90 ms while training and
 * immediately when training pauses or ends (`useVisualEpoch`).
 */
export function DecisionMap({ datasetName, animationKey }: DecisionMapProps) {
  const rawId = useId();
  const clipId = `scatter-clip-${rawId.replace(/[^a-zA-Z0-9_-]/g, '')}`;
  const { model, snapshot } = useTraining();
  const { points } = usePlot();
  const { probe, pinnedProbe, hoverProbe, setHoverProbe, setPinnedProbe } = useProbe();
  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const themeVersion = useThemeVersion();
  const visualEpoch = useVisualEpoch(snapshot.status, snapshot.epoch);
  const [region, setRegion] = useState<CursorRegion | null>(null);
  const [tip, setTip] = useState<TipPosition | null>(null);

  // Real P(class 1) across the feature square; recomputed by the throttle.
  const field = useMemo(
    () => computeDecisionField(model, DECISION_GRID_RESOLUTION, FEATURE_EXTENT),
    // visualEpoch advances with the model's weights; model is mutated in place.
    [model, visualEpoch],
  );

  const boundaryPath = useMemo(() => {
    const segments = extractBoundarySegments(field, 0.5);
    if (segments.length === 0) return '';
    return segments
      .map(
        (segment) =>
          `M ${toX(segment.x1).toFixed(2)} ${toY(segment.y1).toFixed(2)} L ${toX(segment.x2).toFixed(2)} ${toY(segment.y2).toFixed(2)}`,
      )
      .join(' ');
  }, [field]);

  // Paint the heatmap to the canvas whenever the field or the theme changes.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const context = canvas.getContext('2d');
    if (!context) return;
    const palette = readPalette(stageRef.current);
    const pixels = paintDecisionHeatmap(field, palette);
    const image = context.createImageData(field.size, field.size);
    image.data.set(pixels);
    context.putImageData(image, 0, 0);
  }, [field, themeVersion]);

  // Live prediction for the probe point (one forward pass per snapshot).
  const probeInspection = useMemo(
    () => (probe ? inspectSample(model, probe.sample) : null),
    [model, snapshot.epoch, probe],
  );

  const counts = useMemo(() => {
    let train = 0;
    for (const point of points) {
      if (point.split === 'train') train += 1;
    }
    return { train, test: points.length - train };
  }, [points]);

  const locate = (clientX: number, clientY: number) => {
    const stage = stageRef.current;
    if (!stage) return null;
    const rect = stage.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;
    // The SVG keeps the viewBox aspect ratio, so one scale maps both axes.
    const scale = rect.width / VIEW_W;
    const vx = (clientX - rect.left) / scale;
    const vy = (clientY - rect.top) / scale;
    const inside =
      vx >= PLOT.left && vx <= PLOT.left + PLOT.size && vy >= PLOT.top && vy <= PLOT.top + PLOT.size;
    return {
      rect,
      scale,
      vx,
      vy,
      inside,
      x: ((vx - PLOT.left) / PLOT.size) * 2 - 1,
      y: 1 - ((vy - PLOT.top) / PLOT.size) * 2,
    };
  };

  const nearestPoint = (vx: number, vy: number, scale: number, radiusCss: number): PlotPoint | null => {
    let best: PlotPoint | null = null;
    let bestDist = radiusCss * radiusCss;
    for (const point of points) {
      const dx = (toX(point.sample.x) - vx) * scale;
      const dy = (toY(point.sample.y) - vy) * scale;
      const dist = dx * dx + dy * dy;
      if (dist <= bestDist) {
        bestDist = dist;
        best = point;
      }
    }
    return best;
  };

  const pointTip = (point: PlotPoint, rect: DOMRect): TipPosition => {
    const scale = rect.width / VIEW_W;
    return clampedTip(toX(point.sample.x) * scale, toY(point.sample.y) * scale, rect.width, rect.height);
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.pointerType === 'touch') return;
    const info = locate(event.clientX, event.clientY);
    if (!info) return;
    const hit = info.inside ? nearestPoint(info.vx, info.vy, info.scale, 11) : null;
    const nextHoverKey = hit?.key ?? null;
    if (nextHoverKey !== (hoverProbe?.key ?? null)) {
      setHoverProbe(hit);
    }
    if (hit) {
      if (nextHoverKey !== (hoverProbe?.key ?? null) || region !== null) {
        setRegion(null);
        setTip(pointTip(hit, info.rect));
      }
      return;
    }
    if (info.inside) {
      const x = Math.max(-1, Math.min(1, info.x));
      const y = Math.max(-1, Math.min(1, info.y));
      setRegion({ x, y });
      setTip(clampedTip(toX(x) * info.scale, toY(y) * info.scale, info.rect.width, info.rect.height));
    } else {
      if (region !== null) setRegion(null);
      if (tip !== null) setTip(null);
    }
  };

  const showPinnedTip = () => {
    if (pinnedProbe && stageRef.current) {
      setTip(pointTip(pinnedProbe, stageRef.current.getBoundingClientRect()));
    } else {
      setTip(null);
    }
  };

  const handlePointerLeave = () => {
    if (hoverProbe) setHoverProbe(null);
    setRegion(null);
    showPinnedTip();
  };

  const handleClick = (event: ReactMouseEvent<HTMLDivElement>) => {
    const info = locate(event.clientX, event.clientY);
    if (!info) return;
    const hit = info.inside ? nearestPoint(info.vx, info.vy, info.scale, 16) : null;
    setRegion(null);
    if (hit) {
      const unpin = pinnedProbe?.key === hit.key;
      setPinnedProbe(unpin ? null : hit);
      if (unpin) {
        // Keep the hover tooltip while the pointer is still on the point.
        setTip(hoverProbe?.key === hit.key ? pointTip(hit, info.rect) : null);
      } else {
        setTip(pointTip(hit, info.rect));
      }
    } else {
      setPinnedProbe(null);
      setTip(null);
    }
  };

  const ariaLabel = `${datasetName} decision map. ${points.length} points: ${counts.train} training points (filled circles) and ${counts.test} test points (hollow rings). Background shading and the P = 0.5 boundary are computed from the model's output probabilities after epoch ${snapshot.epoch}.`;

  // Floating tooltip: hovered point, else cursor region, else the pinned point.
  const tipPoint = hoverProbe ?? (region === null ? pinnedProbe : null);
  const pointInspection =
    tipPoint && probe && tipPoint.key === probe.key ? probeInspection : null;
  const showRegion = !tipPoint && region !== null;
  // Read the region from the live model on every render, so the tooltip keeps
  // tracking the weights while training runs under a stationary pointer.
  const regionProbability = region
    ? (() => {
        const probability = predictProbability(model, [region.x, region.y]);
        return Number.isFinite(probability) ? probability : 0.5;
      })()
    : null;

  return (
    <div className="plot-card decision-card">
      <div className="plot-bar plot-bar--decision">
        <div className="legend">
          <span className="legend-item">
            <span className="legend-dot legend-dot--class0" aria-hidden="true" />
            Class 0
          </span>
          <span className="legend-item">
            <span className="legend-dot legend-dot--class1" aria-hidden="true" />
            Class 1
          </span>
          <span className="legend-divider" aria-hidden="true" />
          <span className="legend-item">
            <span className="legend-shape legend-shape--train" aria-hidden="true" />
            Train
          </span>
          <span className="legend-item">
            <span className="legend-shape legend-shape--test" aria-hidden="true" />
            Test
          </span>
          <span className="legend-divider" aria-hidden="true" />
          <span className="legend-item">
            <span className="legend-boundary" aria-hidden="true" />
            Boundary P = 0.5
          </span>
        </div>
        <PlotSummary />
      </div>

      <div
        ref={stageRef}
        className="decision-stage"
        onPointerMove={handlePointerMove}
        onPointerLeave={handlePointerLeave}
        onPointerCancel={handlePointerLeave}
        onClick={handleClick}
      >
        <canvas
          ref={canvasRef}
          className="decision-canvas"
          width={FIELD_SIZE}
          height={FIELD_SIZE}
          style={CANVAS_STYLE}
          aria-hidden="true"
        />
        <svg
          className="scatter decision-svg"
          viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
          role="img"
          aria-label={ariaLabel}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={PLOT.left} y={PLOT.top} width={PLOT.size} height={PLOT.size} rx="10" />
            </clipPath>
          </defs>

          <rect
            className="scatter-field"
            x={PLOT.left}
            y={PLOT.top}
            width={PLOT.size}
            height={PLOT.size}
            rx="10"
          />

          <g clipPath={`url(#${clipId})`} aria-hidden="true">
            {GRID_VALUES.map((value) => (
              <g key={value}>
                <line
                  className={value === 0 ? 'scatter-gridline scatter-gridline--zero' : 'scatter-gridline'}
                  x1={toX(value)}
                  y1={PLOT.top}
                  x2={toX(value)}
                  y2={PLOT.top + PLOT.size}
                />
                <line
                  className={value === 0 ? 'scatter-gridline scatter-gridline--zero' : 'scatter-gridline'}
                  x1={PLOT.left}
                  y1={toY(value)}
                  x2={PLOT.left + PLOT.size}
                  y2={toY(value)}
                />
              </g>
            ))}

            {boundaryPath && <path className="decision-boundary" d={boundaryPath} />}

            <PointsLayer
              points={points}
              activeKey={probe?.key ?? null}
              pinnedKey={pinnedProbe?.key ?? null}
              animationKey={animationKey}
            />
          </g>

          <g className="scatter-ticks" aria-hidden="true">
            {TICK_VALUES.map((value) => (
              <g key={value}>
                <text x={toX(value)} y={PLOT.top + PLOT.size + 19} textAnchor="middle">
                  {tickLabel(value)}
                </text>
                <text x={PLOT.left - 9} y={toY(value) + 3.4} textAnchor="end">
                  {tickLabel(value)}
                </text>
              </g>
            ))}
            <text className="scatter-axis-name" x={PLOT.left} y={17} textAnchor="start">
              x₂
            </text>
            <text className="scatter-axis-name" x={PLOT.left + PLOT.size} y={VIEW_H - 6} textAnchor="end">
              x₁
            </text>
          </g>
        </svg>

        {tip && (tipPoint || showRegion) && (
          <div className="plot-tip" style={{ left: tip.left, top: tip.top }} role="presentation">
            {tipPoint && pointInspection ? (
              <>
                <p className="plot-tip-title">
                  <span
                    className={`legend-dot legend-dot--class${tipPoint.sample.label}`}
                    aria-hidden="true"
                  />
                  {tipPoint.split === 'train' ? 'Train' : 'Test'} point #{tipPoint.index}
                </p>
                <dl className="plot-tip-rows">
                  <div>
                    <dt>True class</dt>
                    <dd className="mono">{tipPoint.sample.label}</dd>
                  </div>
                  <div>
                    <dt>x₁, x₂</dt>
                    <dd className="mono">
                      {formatSigned(tipPoint.sample.x, 2)}, {formatSigned(tipPoint.sample.y, 2)}
                    </dd>
                  </div>
                  <div>
                    <dt>Predicted class</dt>
                    <dd className="mono">{pointInspection.predictedClass}</dd>
                  </div>
                  <div>
                    <dt>P(class 1)</dt>
                    <dd className="mono">{pointInspection.probability.toFixed(3)}</dd>
                  </div>
                </dl>
                <p
                  className={`plot-tip-verdict ${pointInspection.correct ? 'is-correct' : 'is-wrong'}`}
                >
                  {pointInspection.correct ? 'Correct prediction' : 'Incorrect prediction'}
                </p>
              </>
            ) : showRegion && region && regionProbability !== null ? (
              <>
                <p className="plot-tip-title">
                  Predicted region: Class {classFromProbability(regionProbability)}
                </p>
                <dl className="plot-tip-rows">
                  <div>
                    <dt>x₁, x₂</dt>
                    <dd className="mono">
                      {formatSigned(region.x, 2)}, {formatSigned(region.y, 2)}
                    </dd>
                  </div>
                  <div>
                    <dt>P(class 1)</dt>
                    <dd className="mono">{regionProbability.toFixed(3)}</dd>
                  </div>
                </dl>
                <p className="plot-tip-note">From the current model</p>
              </>
            ) : null}
          </div>
        )}
      </div>

      <div className="decision-inspector">
        <div className="inspector-main">
          {probe && probeInspection ? (
            <>
              <span className="inspector-probe">Probe</span>
              <span className="inspector-tag">
                <span
                  className={`legend-dot legend-dot--class${probe.sample.label}`}
                  aria-hidden="true"
                />
                Class {probe.sample.label} · {probe.split === 'train' ? 'Train' : 'Test'} #{probe.index}
                {pinnedProbe?.key === probe.key && <span className="inspector-pin">pinned</span>}
              </span>
              <span className="inspector-detail">
                x₁ <span className="mono">{formatSigned(probe.sample.x, 2)}</span> · x₂{' '}
                <span className="mono">{formatSigned(probe.sample.y, 2)}</span>
              </span>
              <span className="inspector-detail">
                Model class <strong className="mono">{probeInspection.predictedClass}</strong> · P(class
                1) <span className="mono">{probeInspection.probability.toFixed(3)}</span>
              </span>
              <span
                className={`inspector-verdict ${probeInspection.correct ? 'is-correct' : 'is-wrong'}`}
              >
                {probeInspection.correct ? 'Correct' : 'Incorrect'}
              </span>
            </>
          ) : (
            <span className="inspector-detail">No samples in this dataset.</span>
          )}
        </div>
        <p className="inspector-hint">
          Hover a point to inspect it and feed the network probe, or click to pin it. Shading shows
          P(class 1) from the current model.
        </p>
      </div>
    </div>
  );
}
