import { describe, expect, it } from 'vitest';
import { DATASETS, generateDataset, SAMPLE_LIMITS, countByClass } from './index';
import type { DatasetId, DatasetSample } from './types';

const DATASET_IDS = DATASETS.map((dataset) => dataset.id);

/** Average squared distance from each class's own centroid. */
function withinClassVariance(samples: DatasetSample[]): number {
  const variances: number[] = [];
  for (const label of [0, 1] as const) {
    const points = samples.filter((point) => point.label === label);
    const meanX = points.reduce((sum, point) => sum + point.x, 0) / points.length;
    const meanY = points.reduce((sum, point) => sum + point.y, 0) / points.length;
    const variance =
      points.reduce((sum, point) => sum + (point.x - meanX) ** 2 + (point.y - meanY) ** 2, 0) /
      points.length;
    variances.push(variance);
  }
  return (variances[0] + variances[1]) / 2;
}

describe('dataset catalogue', () => {
  it('lists the four initial binary classification datasets', () => {
    expect(DATASET_IDS).toEqual(['gaussians', 'xor', 'circles', 'spiral']);
  });
});

describe('generateDataset', () => {
  it.each(DATASET_IDS)('%s is deterministic for a fixed seed, sample count and noise', (id) => {
    const config = { samples: 120, noise: 0.15, seed: 4821 };
    expect(generateDataset(id, config)).toEqual(generateDataset(id, config));
  });

  it.each(DATASET_IDS)('%s produces finite points inside the feature square', (id) => {
    const samples = generateDataset(id, { samples: 240, noise: 0.2, seed: 99 });
    expect(samples).toHaveLength(240);
    for (const point of samples) {
      expect(Number.isFinite(point.x)).toBe(true);
      expect(Number.isFinite(point.y)).toBe(true);
      expect(Math.abs(point.x)).toBeLessThanOrEqual(1);
      expect(Math.abs(point.y)).toBeLessThanOrEqual(1);
      expect(point.label === 0 || point.label === 1).toBe(true);
    }
  });

  it.each(DATASET_IDS)('%s balances the two classes for even sample counts', (id) => {
    const samples = generateDataset(id, {
      samples: SAMPLE_LIMITS.default,
      noise: 0.1,
      seed: 7,
    });
    const counts = countByClass(samples);
    expect(counts.zero + counts.one).toBe(SAMPLE_LIMITS.default);
    expect(counts.zero).toBe(SAMPLE_LIMITS.default / 2);
  });

  it('uses every supported sample count from the slider range', () => {
    const samples = generateDataset('gaussians', { samples: 400, noise: 0.1, seed: 5 });
    expect(samples).toHaveLength(400);
  });

  it('changes coordinates when the seed changes', () => {
    const a = generateDataset('gaussians', { samples: 80, noise: 0.16, seed: 1 });
    const b = generateDataset('gaussians', { samples: 80, noise: 0.16, seed: 2 });
    expect(a).toEqual(generateDataset('gaussians', { samples: 80, noise: 0.16, seed: 1 }));
    expect(a).not.toEqual(b);
  });

  it.each(DATASET_IDS)('%s spreads points further as noise increases', (id) => {
    const clean = generateDataset(id as DatasetId, { samples: 300, noise: 0, seed: 42 });
    const noisy = generateDataset(id as DatasetId, { samples: 300, noise: 0.4, seed: 42 });
    expect(withinClassVariance(noisy)).toBeGreaterThan(withinClassVariance(clean));
  });

  it('keeps XOR labels tied to the quadrant signs at zero noise', () => {
    const samples = generateDataset('xor', { samples: 200, noise: 0, seed: 11 });
    for (const { x, y, label } of samples) {
      const sameSign = x * y > 0;
      expect(sameSign).toBe(label === 0);
    }
  });

  it('keeps class 0 inside class 1 for concentric circles', () => {
    const samples = generateDataset('circles', { samples: 200, noise: 0.05, seed: 3 });
    const meanRadius = (label: 0 | 1) => {
      const points = samples.filter((point) => point.label === label);
      return points.reduce((sum, point) => sum + Math.hypot(point.x, point.y), 0) / points.length;
    };
    expect(meanRadius(0)).toBeLessThan(0.45);
    expect(meanRadius(1)).toBeGreaterThan(0.6);
  });

  it('places Gaussian clusters on opposite sides of the origin', () => {
    const samples = generateDataset('gaussians', { samples: 200, noise: 0.1, seed: 3 });
    const meanX = (label: 0 | 1) => {
      const points = samples.filter((point) => point.label === label);
      return points.reduce((sum, point) => sum + point.x, 0) / points.length;
    };
    expect(meanX(0)).toBeLessThan(-0.3);
    expect(meanX(1)).toBeGreaterThan(0.3);
  });

  it('rejects an unknown dataset id', () => {
    expect(() =>
      generateDataset('unknown' as DatasetId, { samples: 60, noise: 0.1, seed: 1 }),
    ).toThrow(/Unknown dataset/);
  });
});
