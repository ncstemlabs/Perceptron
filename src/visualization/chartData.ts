/**
 * Pure helpers behind the metric charts: axis scaling, history downsampling,
 * and hover snapping. No React or DOM dependencies.
 */

import type { MetricPoint } from '../state/trainingController';

/** Most points drawn per series; longer runs are sampled evenly. */
export const MAX_CHART_POINTS = 400;

export interface ChartScale {
  max: number;
  ticks: number[];
}

/** Accuracy always spans 0–100% with quarter ticks. */
export const ACCURACY_SCALE: ChartScale = { max: 1, ticks: [0, 0.25, 0.5, 0.75, 1] };

/**
 * Round the upper bound up to 1, 2, 2.5, or 5 times a power of ten, with
 * about four intervals. Non-finite or tiny values fall back to the 0.05
 * baseline so an axis is never collapsed to zero height.
 */
export function niceScale(maxValue: number): ChartScale {
  const target = Math.max(Number.isFinite(maxValue) ? maxValue : 0, 0.05) * 1.03;
  const rawStep = target / 4;
  const magnitude = 10 ** Math.floor(Math.log10(rawStep));
  const residual = rawStep / magnitude;
  const stepFactor =
    residual <= 1 ? 1 : residual <= 2 ? 2 : residual <= 2.5 ? 2.5 : residual <= 5 ? 5 : 10;
  const step = stepFactor * magnitude;
  const max = Math.ceil(target / step) * step;
  const ticks: number[] = [];
  for (let value = 0; value <= max + step / 2; value += step) {
    ticks.push(Number(value.toFixed(6)));
  }
  return { max, ticks };
}

/**
 * Keep charts fast by sampling at most `maxPoints` points, always keeping the
 * first epoch and the last epoch. Every returned point is an unmodified entry
 * from `history`; when the history is short enough it is returned as is.
 */
export function downsampleHistory(
  history: MetricPoint[],
  maxPoints: number = MAX_CHART_POINTS,
): MetricPoint[] {
  const limit = Math.max(1, Math.floor(maxPoints));
  if (history.length <= limit) {
    return history;
  }
  const stride = Math.ceil(history.length / limit);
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

/**
 * Index of the sampled point whose epoch is nearest to `epoch`.
 * Returns -1 for an empty history; ties resolve to the earlier point.
 */
export function nearestSampleIndex(sampled: readonly MetricPoint[], epoch: number): number {
  if (sampled.length === 0) return -1;
  let bestIndex = 0;
  let bestDistance = Number.POSITIVE_INFINITY;
  for (let index = 0; index < sampled.length; index += 1) {
    const distance = Math.abs(sampled[index].epoch - epoch);
    if (distance < bestDistance) {
      bestDistance = distance;
      bestIndex = index;
    }
  }
  return bestIndex;
}
