import { describe, expect, it } from 'vitest';
import type { MetricPoint } from '../state/trainingController';
import {
  ACCURACY_SCALE,
  MAX_CHART_POINTS,
  downsampleHistory,
  nearestSampleIndex,
  niceScale,
} from './chartData';

function makeHistory(length: number): MetricPoint[] {
  return Array.from({ length }, (_, index) => {
    const epoch = index + 1;
    return {
      epoch,
      trainLoss: 1 / (epoch + 1),
      testLoss: 1 / (epoch + 2),
      trainAccuracy: Math.min(1, epoch / 100),
      testAccuracy: Math.min(1, epoch / 120),
    };
  });
}

describe('niceScale', () => {
  it('uses a 0.05 baseline for zero, tiny, and non-finite maxima', () => {
    const expected = { max: 0.06, ticks: [0, 0.02, 0.04, 0.06] };
    expect(niceScale(0)).toEqual(expected);
    expect(niceScale(-3)).toEqual(expected);
    expect(niceScale(0.0227)).toEqual(expected);
    expect(niceScale(Number.NaN)).toEqual(expected);
    expect(niceScale(Number.POSITIVE_INFINITY)).toEqual(expected);
  });

  it('rounds losses up to clean 1, 2, 2.5, or 5 steps', () => {
    expect(niceScale(0.07)).toEqual({ max: 0.08, ticks: [0, 0.02, 0.04, 0.06, 0.08] });
    expect(niceScale(0.3)).toEqual({ max: 0.4, ticks: [0, 0.1, 0.2, 0.3, 0.4] });
    expect(niceScale(1)).toEqual({ max: 1.5, ticks: [0, 0.5, 1, 1.5] });
  });

  it('scales large losses without floating-point noise', () => {
    expect(niceScale(1_000_000)).toEqual({
      max: 1_500_000,
      ticks: [0, 500_000, 1_000_000, 1_500_000],
    });
    expect(niceScale(7.5)).toEqual({ max: 8, ticks: [0, 2, 4, 6, 8] });
  });

  it('always gives a bounded axis above the data with evenly spaced ticks', () => {
    for (const value of [0.0037, 0.011, 0.17, 0.6, 0.999, 2.4, 13.7, 250.5, 12345.6]) {
      const scale = niceScale(value);
      expect(scale.max).toBeGreaterThan(value);
      expect(scale.ticks[0]).toBe(0);
      expect(scale.ticks[scale.ticks.length - 1]).toBeCloseTo(scale.max, 9);
      expect(scale.ticks.length).toBeGreaterThanOrEqual(2);
      expect(scale.ticks.length).toBeLessThanOrEqual(8);
      const step = scale.ticks[1] - scale.ticks[0];
      for (let index = 1; index < scale.ticks.length; index += 1) {
        expect(scale.ticks[index] - scale.ticks[index - 1]).toBeCloseTo(step, 6);
        expect(scale.ticks[index]).toBeGreaterThan(scale.ticks[index - 1]);
      }
    }
  });

  it('keeps the accuracy scale fixed at 0–100%', () => {
    expect(ACCURACY_SCALE).toEqual({ max: 1, ticks: [0, 0.25, 0.5, 0.75, 1] });
  });
});

describe('downsampleHistory', () => {
  it('returns the same array when the history fits within the limit', () => {
    const history = makeHistory(MAX_CHART_POINTS);
    expect(downsampleHistory(history)).toBe(history);
    const short = makeHistory(12);
    expect(downsampleHistory(short)).toBe(short);
  });

  it('keeps the first and last real epoch and every point unchanged for long runs', () => {
    for (const length of [401, 500, 1000, 2345]) {
      const history = makeHistory(length);
      const sampled = downsampleHistory(history);
      expect(sampled.length).toBeLessThanOrEqual(MAX_CHART_POINTS + 1);
      expect(sampled[0]).toBe(history[0]);
      expect(sampled[sampled.length - 1]).toBe(history[history.length - 1]);
      for (let index = 0; index < sampled.length; index += 1) {
        expect(history).toContain(sampled[index]);
        if (index > 0) {
          expect(sampled[index].epoch).toBeGreaterThan(sampled[index - 1].epoch);
        }
      }
    }
  });

  it('spaces samples evenly with a stride that covers the whole run', () => {
    const history = makeHistory(1000);
    const sampled = downsampleHistory(history);
    expect(sampled.map((point) => point.epoch)).toEqual([
      ...Array.from({ length: 333 }, (_, index) => index * 3 + 1),
      1000,
    ]);
  });

  it('honours a custom limit and clamps invalid limits to one point', () => {
    const history = makeHistory(10);
    expect(downsampleHistory(history, 5).map((point) => point.epoch)).toEqual([1, 3, 5, 7, 9, 10]);
    expect(downsampleHistory(history, 0).map((point) => point.epoch)).toEqual([1, 10]);
    expect(history).toHaveLength(10);
  });
});

describe('nearestSampleIndex', () => {
  const sampled = makeHistory(9).filter((point) => point.epoch % 2 === 1); // epochs 1, 3, 5, 7, 9

  it('returns -1 for an empty history', () => {
    expect(nearestSampleIndex([], 5)).toBe(-1);
  });

  it('snaps to the nearest recorded epoch on either side', () => {
    expect(nearestSampleIndex(sampled, 1)).toBe(0);
    expect(nearestSampleIndex(sampled, 2)).toBe(0);
    expect(nearestSampleIndex(sampled, 4)).toBe(1);
    expect(nearestSampleIndex(sampled, 5.8)).toBe(2);
    expect(nearestSampleIndex(sampled, 6.2)).toBe(3);
    expect(nearestSampleIndex(sampled, 8)).toBe(3);
    expect(nearestSampleIndex(sampled, 9)).toBe(4);
  });

  it('clamps positions before the first and after the last epoch and resolves ties earlier', () => {
    expect(nearestSampleIndex(sampled, -10)).toBe(0);
    expect(nearestSampleIndex(sampled, 100)).toBe(4);
    expect(nearestSampleIndex(sampled, 4)).toBe(1);
    expect(nearestSampleIndex(sampled, 2)).toBe(0);
  });

  it('always returns a valid index for a non-empty history', () => {
    for (const epoch of [Number.NaN, 0, 0.5, 3.5, 6, 7.5, 1000]) {
      const index = nearestSampleIndex(sampled, epoch);
      expect(index).toBeGreaterThanOrEqual(0);
      expect(index).toBeLessThan(sampled.length);
    }
  });
});
