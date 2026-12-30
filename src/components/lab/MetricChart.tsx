import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import type { MetricPoint } from '../../state/labState';
import {
  ACCURACY_SCALE,
  downsampleHistory,
  nearestSampleIndex,
  niceScale,
  type ChartScale,
} from '../../visualization/chartData';
import { Icon } from '../icons/Icon';

const VIEW_W = 640;
const VIEW_H = 224;
const PAD = { left: 48, right: 18, top: 16, bottom: 42 };
const PLOT_LEFT = PAD.left;
const PLOT_RIGHT = VIEW_W - PAD.right;
const PLOT_TOP = PAD.top;
const PLOT_BOTTOM = VIEW_H - PAD.bottom;

export interface ChartSeries {
  key: 'trainLoss' | 'testLoss' | 'trainAccuracy' | 'testAccuracy';
  /** Short legend and tooltip label: "Train" or "Test". */
  label: string;
  tone: 'train' | 'test';
}

interface MetricChartProps {
  title: string;
  subtitle: string;
  history: MetricPoint[];
  series: readonly [ChartSeries, ChartSeries];
  /** Loss uses a rounded automatic upper bound; accuracy always spans 0–100%. */
  scaleKind: 'loss' | 'accuracy';
  formatValue: (value: number) => string;
  formatTick: (value: number) => string;
  emptyCopy: string;
}

/**
 * Interactive metric chart with one training series (solid blue) and one test
 * series (dashed violet). Hovering or dragging across the plot snaps to the
 * nearest recorded epoch and shows both values in a tooltip.
 */
export function MetricChart({
  title,
  subtitle,
  history,
  series,
  scaleKind,
  formatValue,
  formatTick,
  emptyCopy,
}: MetricChartProps) {
  const sampled = useMemo(() => downsampleHistory(history), [history]);
  const scale = useMemo<ChartScale | null>(() => {
    if (sampled.length === 0) return null;
    if (scaleKind === 'accuracy') return ACCURACY_SCALE;
    let maxValue = 0;
    for (const point of sampled) {
      for (const item of series) {
        maxValue = Math.max(maxValue, point[item.key]);
      }
    }
    return niceScale(maxValue);
  }, [sampled, scaleKind, series]);

  // Hover is keyed by epoch, not array index, so downsampling and history
  // replacement can never move the tooltip to a different recorded point.
  const [hoveredEpoch, setHoveredEpoch] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);

  // A cleared or reset run releases any hovered epoch.
  useEffect(() => {
    if (history.length === 0) setHoveredEpoch(null);
  }, [history.length]);

  const geometry = useMemo(() => {
    if (sampled.length === 0 || scale === null) return null;
    const first = sampled[0].epoch;
    const last = sampled[sampled.length - 1].epoch;
    const span = last - first;
    const xFor = (epoch: number): number =>
      span <= 0
        ? PLOT_LEFT + (PLOT_RIGHT - PLOT_LEFT) / 2
        : PLOT_LEFT + ((epoch - first) / span) * (PLOT_RIGHT - PLOT_LEFT);
    const yFor = (value: number): number => {
      const safe = Number.isFinite(value) ? value : 0;
      const clamped = Math.min(scale.max, Math.max(0, safe));
      return PLOT_BOTTOM - (clamped / scale.max) * (PLOT_BOTTOM - PLOT_TOP);
    };
    const paths = series.map((item) => ({
      key: item.key,
      tone: item.tone,
      d: sampled
        .map(
          (point, index) =>
            `${index === 0 ? 'M' : 'L'} ${xFor(point.epoch).toFixed(2)} ${yFor(point[item.key]).toFixed(2)}`,
        )
        .join(' '),
    }));
    return { first, last, span, xFor, yFor, paths };
  }, [sampled, scale, series]);

  const hoveredPoint =
    hoveredEpoch === null ? null : (sampled.find((point) => point.epoch === hoveredEpoch) ?? null);
  const lastPoint = sampled.length > 0 ? sampled[sampled.length - 1] : null;

  const xTicks = useMemo(() => {
    if (!geometry) return [];
    if (geometry.span <= 0) return [geometry.first];
    return Array.from(
      new Set([geometry.first, Math.round((geometry.first + geometry.last) / 2), geometry.last]),
    );
  }, [geometry]);

  const updateHover = (clientX: number) => {
    const svg = svgRef.current;
    if (!svg || !geometry) return;
    const rect = svg.getBoundingClientRect();
    if (rect.width === 0) return;
    const vx = ((clientX - rect.left) / rect.width) * VIEW_W;
    let epoch = geometry.first;
    if (geometry.span > 0) {
      const clamped = Math.min(PLOT_RIGHT, Math.max(PLOT_LEFT, vx));
      epoch = geometry.first + ((clamped - PLOT_LEFT) / (PLOT_RIGHT - PLOT_LEFT)) * geometry.span;
    }
    const index = nearestSampleIndex(sampled, epoch);
    if (index >= 0) setHoveredEpoch(sampled[index].epoch);
  };

  const handlePointerMove = (event: ReactPointerEvent<SVGSVGElement>) => {
    if (event.pointerType === 'touch') return;
    updateHover(event.clientX);
  };

  const handlePointerDown = (event: ReactPointerEvent<SVGSVGElement>) => {
    updateHover(event.clientX);
  };

  const handlePointerLeave = (event: ReactPointerEvent<SVGSVGElement>) => {
    // Touch taps keep their tooltip; a mouse leaving the chart clears it.
    if (event.pointerType !== 'touch') setHoveredEpoch(null);
  };

  const yAxisName = scaleKind === 'loss' ? 'Loss' : 'Accuracy';
  const ariaLabel =
    lastPoint === null
      ? `${title} chart. No training data yet.`
      : `${title} chart. At epoch ${lastPoint.epoch}, ${series[0].label.toLowerCase()} is ${formatValue(lastPoint[series[0].key])} and ${series[1].label.toLowerCase()} is ${formatValue(lastPoint[series[1].key])}.`;

  const tipPercent =
    hoveredPoint && geometry ? (geometry.xFor(hoveredPoint.epoch) / VIEW_W) * 100 : 50;

  return (
    <div className="chart-card metric-chart">
      <div className="chart-head">
        <div>
          <p className="chart-title">{title}</p>
          <p className="chart-sub">{subtitle}</p>
        </div>
        <div className="chart-legend">
          {series.map((item) => (
            <span key={item.key} className="legend-item">
              <span className={`legend-swatch legend-swatch--${item.tone}`} aria-hidden="true" />
              {item.label}
              <span className="legend-value">{lastPoint ? formatValue(lastPoint[item.key]) : '—'}</span>
            </span>
          ))}
        </div>
      </div>

      <div className="loss-chart">
        {scale && geometry ? (
          <>
            <svg
              ref={svgRef}
              className="loss-chart-svg is-interactive"
              viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
              role="img"
              aria-label={ariaLabel}
              onPointerMove={handlePointerMove}
              onPointerDown={handlePointerDown}
              onPointerLeave={handlePointerLeave}
              onPointerCancel={() => setHoveredEpoch(null)}
            >
              <g aria-hidden="true">
                {scale.ticks.map((tick, index) => {
                  const y = geometry.yFor(tick);
                  // On narrow screens alternate labels are hidden so ticks never collide.
                  const minor = index % 2 === 1 && scale.ticks.length > 3;
                  return (
                    <g key={`y-${tick}`} className={minor ? 'loss-tick-group--minor' : undefined}>
                      {tick > 0 && <line className="loss-grid" x1={PLOT_LEFT} y1={y} x2={PLOT_RIGHT} y2={y} />}
                      <text className="loss-tick" x={PLOT_LEFT - 8} y={y + 3.2} textAnchor="end">
                        {formatTick(tick)}
                      </text>
                    </g>
                  );
                })}

                {xTicks.map((epoch) => {
                  const x = geometry.xFor(epoch);
                  return (
                    <g key={`x-${epoch}`}>
                      <line className="loss-grid" x1={x} y1={PLOT_TOP} x2={x} y2={PLOT_BOTTOM} />
                      <text className="loss-tick" x={x} y={PLOT_BOTTOM + 16} textAnchor="middle">
                        {epoch}
                      </text>
                    </g>
                  );
                })}

                <line className="loss-axis" x1={PLOT_LEFT} y1={PLOT_BOTTOM} x2={PLOT_RIGHT} y2={PLOT_BOTTOM} />
                <line className="loss-axis" x1={PLOT_LEFT} y1={PLOT_TOP} x2={PLOT_LEFT} y2={PLOT_BOTTOM} />
                <text
                  className="loss-axis-label loss-axis-label--y"
                  x={12}
                  y={(PLOT_TOP + PLOT_BOTTOM) / 2}
                  textAnchor="middle"
                  transform={`rotate(-90 12 ${(PLOT_TOP + PLOT_BOTTOM) / 2})`}
                >
                  {yAxisName}
                </text>
                <text className="loss-axis-label" x={PLOT_RIGHT} y={VIEW_H - 6} textAnchor="end">
                  Epoch
                </text>

                {lastPoint && (
                  <>
                    {geometry.paths.map((path) => (
                      <path
                        key={path.key}
                        className={`loss-line loss-line--${path.tone}`}
                        d={path.d}
                      />
                    ))}
                    {series.map((item) => (
                      <circle
                        key={item.key}
                        className={`loss-dot loss-dot--${item.tone}`}
                        cx={geometry.xFor(lastPoint.epoch)}
                        cy={geometry.yFor(lastPoint[item.key])}
                        r={3.2}
                      />
                    ))}
                  </>
                )}

                {hoveredPoint && (
                  <>
                    <line
                      className="chart-crosshair"
                      x1={geometry.xFor(hoveredPoint.epoch)}
                      y1={PLOT_TOP}
                      x2={geometry.xFor(hoveredPoint.epoch)}
                      y2={PLOT_BOTTOM}
                    />
                    {series.map((item) => (
                      <circle
                        key={item.key}
                        className={`loss-dot loss-dot--${item.tone} loss-dot--active`}
                        cx={geometry.xFor(hoveredPoint.epoch)}
                        cy={geometry.yFor(hoveredPoint[item.key])}
                        r={4.3}
                      />
                    ))}
                  </>
                )}
              </g>
            </svg>

            {hoveredPoint && (
              <div
                className="chart-tip"
                style={{ ['--tip-x' as string]: `${tipPercent}%` }}
                role="presentation"
              >
                <span className="chart-tip-epoch">Epoch {hoveredPoint.epoch}</span>
                {series.map((item) => (
                  <span key={item.key} className="chart-tip-row">
                    <span className={`chart-tip-mark chart-tip-mark--${item.tone}`} aria-hidden="true" />
                    <span className="chart-tip-label">{item.label}</span>
                    <span className="chart-tip-value">{formatValue(hoveredPoint[item.key])}</span>
                  </span>
                ))}
              </div>
            )}
          </>
        ) : (
          <div className="loss-empty">
            <span className="loss-empty-icon" aria-hidden="true">
              <Icon name="activity" size={18} />
            </span>
            <p className="loss-empty-title">No training run yet</p>
            <p className="loss-empty-copy">{emptyCopy}</p>
          </div>
        )}
      </div>
    </div>
  );
}
