import { useEffect, useId, useMemo, useRef } from 'react';
import type { DataSplit } from '../../engine';
import type { Network } from '../../engine';
import { useThemeVersion } from '../../hooks/useThemeVersion';
import {
  DECISION_GRID_RESOLUTION,
  FEATURE_EXTENT,
  computeDecisionField,
  extractBoundarySegments,
} from '../../visualization/decisionField';
import { paintDecisionHeatmap } from '../../visualization/heatmap';
import { readHeatmapPalette } from '../../visualization/palette';

const VIEW_W = 480;
const PLOT = { left: 30, top: 14, size: 420 };
const VIEW_H = PLOT.top + PLOT.size + 34;
const GRID_VALUES = [-1, -0.5, 0, 0.5, 1];
const TICK_VALUES = [-1, 0, 1];
/** One canvas pixel per decision-field vertex (65 for 64 × 64 cells). */
const FIELD_SIZE = DECISION_GRID_RESOLUTION + 1;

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

interface BoundaryPlotProps {
  /** "Model A" or "Model B". */
  label: string;
  mark: 'a' | 'b';
  signature: string;
  model: Network;
  split: DataSplit;
  testAccuracy: number;
  testLoss: number;
}

/**
 * Static decision map for one trained comparison model.
 *
 * The heatmap (P(class 1)), the P = 0.5 boundary, and the points are computed
 * from the trained network and the shared split with the same functions as
 * the Laboratory's decision map: 64 × 64 grid, marching squares, filled
 * training points, hollow test points.
 */
export function BoundaryPlot({
  label,
  mark,
  signature,
  model,
  split,
  testAccuracy,
  testLoss,
}: BoundaryPlotProps) {
  const rawId = useId();
  const clipId = `boundary-clip-${rawId.replace(/[^a-zA-Z0-9_-]/g, '')}`;
  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const themeVersion = useThemeVersion();

  const field = useMemo(
    () => computeDecisionField(model, DECISION_GRID_RESOLUTION, FEATURE_EXTENT),
    [model],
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

  // Repaint the canvas only when the field or the theme changes.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const context = canvas.getContext('2d');
    if (!context) return;
    const palette = readHeatmapPalette(stageRef.current);
    const pixels = paintDecisionHeatmap(field, palette);
    const image = context.createImageData(field.size, field.size);
    image.data.set(pixels);
    context.putImageData(image, 0, 0);
  }, [field, themeVersion]);

  const points = useMemo(
    () => [
      ...split.train.map((sample, index) => ({
        sample,
        split: 'train' as const,
        key: `train-${index + 1}`,
      })),
      ...split.test.map((sample, index) => ({
        sample,
        split: 'test' as const,
        key: `test-${index + 1}`,
      })),
    ],
    [split],
  );

  const ariaLabel = `${label} decision boundary for the ${signature} network. At the final epoch, test accuracy is ${(testAccuracy * 100).toFixed(1)}% and test loss is ${testLoss.toFixed(4)}. Shading shows P(class 1); the line is P = 0.5; filled circles are training points and hollow rings are test points.`;

  return (
    <figure className="boundary-figure panel">
      <div className="boundary-head">
        <figcaption className="boundary-title">
          <span className={`compare-mark compare-mark--${mark}`} aria-hidden="true" />
          {label}
          <span className="mono boundary-signature">{signature}</span>
        </figcaption>
        <span className="boundary-counts">
          {split.train.length} train · {split.test.length} test
        </span>
      </div>

      <div className="boundary-stage" ref={stageRef}>
        <canvas
          ref={canvasRef}
          className="decision-canvas"
          width={FIELD_SIZE}
          height={FIELD_SIZE}
          style={CANVAS_STYLE}
          aria-hidden="true"
        />
        <svg
          className="scatter boundary-svg"
          viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
          role="img"
          aria-label={ariaLabel}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={PLOT.left} y={PLOT.top} width={PLOT.size} height={PLOT.size} rx="8" />
            </clipPath>
          </defs>

          <rect
            className="scatter-field"
            x={PLOT.left}
            y={PLOT.top}
            width={PLOT.size}
            height={PLOT.size}
            rx="8"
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

            <g className="scatter-points">
              {points.map((point) => (
                <circle
                  key={point.key}
                  className={`plot-point plot-point--class${point.sample.label} plot-point--${point.split}`}
                  cx={toX(point.sample.x)}
                  cy={toY(point.sample.y)}
                  r={point.split === 'train' ? 3.8 : 4.2}
                />
              ))}
            </g>
          </g>

          <g className="scatter-ticks" aria-hidden="true">
            {TICK_VALUES.map((value) => (
              <g key={value}>
                <text x={toX(value)} y={PLOT.top + PLOT.size + 17} textAnchor="middle">
                  {tickLabel(value)}
                </text>
                <text x={PLOT.left - 7} y={toY(value) + 3.2} textAnchor="end">
                  {tickLabel(value)}
                </text>
              </g>
            ))}
            <text className="scatter-axis-name" x={PLOT.left} y={11} textAnchor="start">
              x₂
            </text>
            <text
              className="scatter-axis-name"
              x={PLOT.left + PLOT.size}
              y={VIEW_H - 4}
              textAnchor="end"
            >
              x₁
            </text>
          </g>
        </svg>
      </div>

      <p className="boundary-legend" aria-hidden="true">
        <span className="legend-item">
          <span className="legend-dot legend-dot--class0" /> Class 0
        </span>
        <span className="legend-item">
          <span className="legend-dot legend-dot--class1" /> Class 1
        </span>
        <span className="legend-item">
          <span className="legend-shape legend-shape--train" /> Train
        </span>
        <span className="legend-item">
          <span className="legend-shape legend-shape--test" /> Test
        </span>
        <span className="legend-item">
          <span className="legend-boundary" /> Boundary P = 0.5
        </span>
      </p>
    </figure>
  );
}
