import { useId, useMemo } from 'react';
import type { DatasetSample } from '../../datasets';
import { predictProbability } from '../../engine';
import { useTraining } from '../../state/labState';

const VIEW_W = 400;
const VIEW_H = 408;
const PLOT = { left: 36, top: 20, size: 352 };
const GRID_VALUES = [-1, -0.5, 0, 0.5, 1];
const TICK_VALUES = [-1, 0, 1];
/** Resolution of the model's decision-boundary shading (24 × 24 cells). */
const BOUNDARY_GRID = 24;

function toX(value: number): number {
  return PLOT.left + ((value + 1) / 2) * PLOT.size;
}

function toY(value: number): number {
  return PLOT.top + ((1 - value) / 2) * PLOT.size;
}

function tickLabel(value: number): string {
  return value === -1 ? '−1' : String(value);
}

interface DatasetPlotProps {
  samples: DatasetSample[];
  datasetName: string;
  /** Changing this key replays the short fade-in for the point cloud. */
  animationKey: string;
}

interface BoundaryCell {
  key: number;
  x: number;
  y: number;
  className: string;
  opacity: number;
}

export function DatasetPlot({ samples, datasetName, animationKey }: DatasetPlotProps) {
  const rawId = useId();
  const clipId = `scatter-clip-${rawId.replace(/[^a-zA-Z0-9_-]/g, '')}`;
  const { model, snapshot } = useTraining();
  const showBoundary = snapshot.epoch > 0;
  const cellSize = PLOT.size / BOUNDARY_GRID;

  /**
   * Shade each cell by the model's current P(class = 1) at the cell centre.
   * Opacity grows with confidence, so the boundary sits where the two colours
   * are faintest. Recomputed whenever the model completes another epoch.
   */
  const boundary = useMemo<BoundaryCell[] | null>(() => {
    if (!showBoundary) {
      return null;
    }
    const cells: BoundaryCell[] = [];
    for (let row = 0; row < BOUNDARY_GRID; row += 1) {
      const y = 1 - ((row + 0.5) / BOUNDARY_GRID) * 2;
      for (let col = 0; col < BOUNDARY_GRID; col += 1) {
        const x = -1 + ((col + 0.5) / BOUNDARY_GRID) * 2;
        const probability = predictProbability(model, [x, y]);
        if (!Number.isFinite(probability)) {
          continue;
        }
        const confidence = Math.min(1, Math.abs(probability - 0.5) * 2);
        cells.push({
          key: row * BOUNDARY_GRID + col,
          x: PLOT.left + col * cellSize,
          y: PLOT.top + row * cellSize,
          className:
            probability >= 0.5
              ? 'boundary-cell boundary-cell--1'
              : 'boundary-cell boundary-cell--0',
          opacity: Number((0.04 + 0.26 * confidence).toFixed(3)),
        });
      }
    }
    return cells;
    // snapshot.epoch changes on every published epoch, which is when weights change.
  }, [model, snapshot.epoch, showBoundary, cellSize]);

  const zeroCount = samples.reduce((count, sample) => count + (sample.label === 0 ? 1 : 0), 0);
  const boundaryNote = showBoundary
    ? ` Background shading shows the model's predicted class after epoch ${snapshot.epoch}.`
    : '';
  const ariaLabel = `${datasetName} scatter plot with ${samples.length} samples: ${zeroCount} in class 0 and ${samples.length - zeroCount} in class 1.${boundaryNote}`;

  return (
    <svg className="scatter" viewBox={`0 0 ${VIEW_W} ${VIEW_H}`} role="img" aria-label={ariaLabel}>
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

        {boundary && (
          <g className="boundary-layer" shapeRendering="crispEdges">
            {boundary.map((cell) => (
              <rect
                key={cell.key}
                className={cell.className}
                x={cell.x}
                y={cell.y}
                width={cellSize + 0.4}
                height={cellSize + 0.4}
                fillOpacity={cell.opacity}
              />
            ))}
          </g>
        )}

        <g key={animationKey} className="scatter-points">
          {samples.map((sample, index) => (
            <circle
              key={index}
              className={
                sample.label === 0 ? 'scatter-point scatter-point--0' : 'scatter-point scatter-point--1'
              }
              cx={toX(sample.x)}
              cy={toY(sample.y)}
              r={3.7}
            />
          ))}
        </g>
      </g>

      <g className="scatter-ticks" aria-hidden="true">
        {TICK_VALUES.map((value) => (
          <g key={value}>
            <text x={toX(value)} y={PLOT.top + PLOT.size + 16} textAnchor="middle">
              {tickLabel(value)}
            </text>
            <text x={PLOT.left - 8} y={toY(value) + 3.2} textAnchor="end">
              {tickLabel(value)}
            </text>
          </g>
        ))}
        <text className="scatter-axis-name" x={PLOT.left} y={12} textAnchor="start">
          x₂
        </text>
        <text className="scatter-axis-name" x={PLOT.left + PLOT.size} y={VIEW_H - 6} textAnchor="end">
          x₁
        </text>
      </g>
    </svg>
  );
}
