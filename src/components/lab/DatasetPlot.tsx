import { useId } from 'react';
import type { DatasetSample } from '../../datasets';

const VIEW_W = 400;
const VIEW_H = 408;
const PLOT = { left: 36, top: 20, size: 352 };
const GRID_VALUES = [-1, -0.5, 0, 0.5, 1];
const TICK_VALUES = [-1, 0, 1];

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

export function DatasetPlot({ samples, datasetName, animationKey }: DatasetPlotProps) {
  const rawId = useId();
  const clipId = `scatter-clip-${rawId.replace(/[^a-zA-Z0-9_-]/g, '')}`;
  const zeroCount = samples.reduce((count, sample) => count + (sample.label === 0 ? 1 : 0), 0);
  const ariaLabel = `${datasetName} scatter plot with ${samples.length} samples: ${zeroCount} in class 0 and ${samples.length - zeroCount} in class 1.`;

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
