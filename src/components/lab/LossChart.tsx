import { Icon } from '../icons/Icon';

const VIEW_W = 640;
const VIEW_H = 216;
const PAD = { left: 44, right: 16, top: 14, bottom: 30 };
const PLOT_LEFT = PAD.left;
const PLOT_RIGHT = VIEW_W - PAD.right;
const PLOT_TOP = PAD.top;
const PLOT_BOTTOM = VIEW_H - PAD.bottom;
const H_GRID = [0.25, 0.5, 0.75, 1];
const V_GRID = [0, 0.25, 0.5, 0.75, 1];

/**
 * Empty loss chart for Phase 1. It renders only the coordinate frame and an
 * honest empty state — no curves are drawn until real training data exists.
 */
export function LossChart() {
  return (
    <div className="loss-chart">
      <svg
        className="loss-chart-svg"
        viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
        role="img"
        aria-label="Loss chart. No training data yet."
      >
        <g aria-hidden="true">
          {V_GRID.map((fraction) => {
            const x = PLOT_LEFT + fraction * (PLOT_RIGHT - PLOT_LEFT);
            return (
              <line
                key={`v-${fraction}`}
                className="loss-grid"
                x1={x}
                y1={PLOT_TOP}
                x2={x}
                y2={PLOT_BOTTOM}
              />
            );
          })}
          {H_GRID.map((fraction) => {
            const y = PLOT_BOTTOM - fraction * (PLOT_BOTTOM - PLOT_TOP);
            return (
              <line
                key={`h-${fraction}`}
                className="loss-grid"
                x1={PLOT_LEFT}
                y1={y}
                x2={PLOT_RIGHT}
                y2={y}
              />
            );
          })}
          <line className="loss-axis" x1={PLOT_LEFT} y1={PLOT_BOTTOM} x2={PLOT_RIGHT} y2={PLOT_BOTTOM} />
          <line className="loss-axis" x1={PLOT_LEFT} y1={PLOT_TOP} x2={PLOT_LEFT} y2={PLOT_BOTTOM} />
          <text className="loss-axis-label" x={PLOT_LEFT} y={VIEW_H - 8} textAnchor="start">
            Epoch →
          </text>
          <text className="loss-axis-label" x={PLOT_LEFT - 10} y={PLOT_TOP + 4} textAnchor="end">
            Loss
          </text>
        </g>
      </svg>

      <div className="loss-empty">
        <span className="loss-empty-icon" aria-hidden="true">
          <Icon name="activity" size={18} />
        </span>
        <p className="loss-empty-title">No training run yet</p>
        <p className="loss-empty-copy">Training and test loss will be plotted here at every epoch.</p>
      </div>
    </div>
  );
}
