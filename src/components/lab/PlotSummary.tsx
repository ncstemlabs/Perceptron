import { usePlot } from '../../state/labState';

/**
 * Point counts and the train/test split. It reads PlotContext, so it never
 * re-renders while training runs.
 */
export function PlotSummary() {
  const { points } = usePlot();
  let train = 0;
  let test = 0;
  let zero = 0;
  for (const point of points) {
    if (point.split === 'train') train += 1;
    else test += 1;
    if (point.sample.label === 0) zero += 1;
  }
  return (
    <span className="plot-count">
      {zero} + {points.length - zero} pts · {train} train · {test} test
    </span>
  );
}
