import { useMemo } from 'react';
import type { MetricPoint } from '../../state/labState';
import { Icon } from '../icons/Icon';

const VIEW_W = 640;
const VIEW_H = 224;
const PAD = { left: 48, right: 18, top: 16, bottom: 42 };
const PLOT_LEFT = PAD.left;
const PLOT_RIGHT = VIEW_W - PAD.right;
const PLOT_TOP = PAD.top;
const PLOT_BOTTOM = VIEW_H - PAD.bottom;
const MAX_POINTS = 400;

type LossKey = 'trainLoss' | 'testLoss';

interface Scale {
  max: number;
  ticks: number[];
}

const EMPTY_SCALE: Scale = { max: 1, ticks: [0, 0.25, 0.5, 0.75, 1] };

/** Round the upper bound up to 1, 2, 2.5, or 5 times a power of ten. */
function niceScale(maxValue: number): Scale {
  const target = Math.max(Number.isFinite(maxValue) ? maxValue : 0, 0.05) * 1.03;
  const rawStep = target / 4;
  const magnitude = 10 ** Math.floor(Math.log10(rawStep));
  const residual = rawStep / magnitude;
  const stepFactor = residual <= 1 ? 1 : residual <= 2 ? 2 : residual <= 2.5 ? 2.5 : residual <= 5 ? 5 : 10;
  const step = stepFactor * magnitude;
  const max = Math.ceil(target / step) * step;
  const ticks: number[] = [];
  for (let value = 0; value <= max + step / 2; value += step) {
    ticks.push(Number(value.toFixed(6)));
  }
  return { max, ticks };
}

function formatTick(value: number): string {
  return String(Number(value.toFixed(3)));
}

/** Keep charts fast by sampling at most MAX_POINTS points, always keeping the last epoch. */
function downsample(history: MetricPoint[]): MetricPoint[] {
  if (history.length <= MAX_POINTS) {
    return history;
  }
  const stride = Math.ceil(history.length / MAX_POINTS);
  const sampled: MetricPoint[] = [];
  for (let index = 0; index < history.length; index += stride) {
    sampled.push(history[index]);
  }
  const last = history[history.length - 1];
  if (sampled[sampled.length - 1] !== last) {
    sampled.push(last);
  }
  return sampled;
}

export function LossChart({ history }: { history: MetricPoint[] }) {
  const hasData = history.length > 0;
  const sampled = useMemo(() => downsample(history), [history]);
  const scale = useMemo(() => {
    if (sampled.length === 0) {
      return EMPTY_SCALE;
    }
    let maxLoss = 0;
    for (const point of sampled) {
      maxLoss = Math.max(maxLoss, point.trainLoss, point.testLoss);
    }
    return niceScale(maxLoss);
  }, [sampled]);

  const firstEpoch = sampled.length > 0 ? sampled[0].epoch : 0;
  const lastPoint = sampled.length > 0 ? sampled[sampled.length - 1] : null;
  const lastEpoch = lastPoint ? lastPoint.epoch : 0;
  const xSpan = lastEpoch - firstEpoch;

  const xOf = (epoch: number): number => {
    if (xSpan <= 0) {
      return PLOT_LEFT + (PLOT_RIGHT - PLOT_LEFT) / 2;
    }
    return PLOT_LEFT + ((epoch - firstEpoch) / xSpan) * (PLOT_RIGHT - PLOT_LEFT);
  };

  const yOf = (loss: number): number => {
    const safe = Number.isFinite(loss) ? loss : 0;
    const clamped = Math.min(scale.max, Math.max(0, safe));
    return PLOT_BOTTOM - (clamped / scale.max) * (PLOT_BOTTOM - PLOT_TOP);
  };

  const pathFor = (key: LossKey): string =>
    sampled
      .map((point, index) => `${index === 0 ? 'M' : 'L'} ${xOf(point.epoch).toFixed(2)} ${yOf(point[key]).toFixed(2)}`)
      .join(' ');

  const xTicks = useMemo(() => {
    if (sampled.length === 0) {
      return [];
    }
    if (firstEpoch === lastEpoch) {
      return [firstEpoch];
    }
    const middle = Math.round((firstEpoch + lastEpoch) / 2);
    return Array.from(new Set([firstEpoch, middle, lastEpoch]));
  }, [sampled.length, firstEpoch, lastEpoch]);

  const ariaLabel =
    lastPoint === null
      ? 'Loss chart. No training data yet.'
      : `Loss chart. At epoch ${lastPoint.epoch}, train loss is ${lastPoint.trainLoss.toFixed(3)} and test loss is ${lastPoint.testLoss.toFixed(3)}.`;

  return (
    <div className="loss-chart">
      <svg
        className="loss-chart-svg"
        viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
        role="img"
        aria-label={ariaLabel}
      >
        <g aria-hidden="true">
          {scale.ticks.map((tick) => {
            const y = yOf(tick);
            return (
              <g key={`y-${tick}`}>
                {tick > 0 && (
                  <line className="loss-grid" x1={PLOT_LEFT} y1={y} x2={PLOT_RIGHT} y2={y} />
                )}
                <text className="loss-tick" x={PLOT_LEFT - 8} y={y + 3.2} textAnchor="end">
                  {formatTick(tick)}
                </text>
              </g>
            );
          })}

          {xTicks.map((epoch) => {
            const x = xOf(epoch);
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
            Loss
          </text>
          <text className="loss-axis-label" x={PLOT_RIGHT} y={VIEW_H - 6} textAnchor="end">
            Epoch
          </text>

          {lastPoint && (
            <>
              <path className="loss-line loss-line--train" d={pathFor('trainLoss')} />
              <path className="loss-line loss-line--test" d={pathFor('testLoss')} />
              {/* The end dot is enough when there is one point; the path covers the rest. */}
              <circle
                className="loss-dot loss-dot--train"
                cx={xOf(lastPoint.epoch)}
                cy={yOf(lastPoint.trainLoss)}
                r={3.2}
              />
              <circle
                className="loss-dot loss-dot--test"
                cx={xOf(lastPoint.epoch)}
                cy={yOf(lastPoint.testLoss)}
                r={3.2}
              />
            </>
          )}
        </g>
      </svg>

      {!hasData && (
        <div className="loss-empty">
          <span className="loss-empty-icon" aria-hidden="true">
            <Icon name="activity" size={18} />
          </span>
          <p className="loss-empty-title">No training run yet</p>
          <p className="loss-empty-copy">
            Start training to plot real train and test loss at every epoch.
          </p>
        </div>
      )}
    </div>
  );
}
