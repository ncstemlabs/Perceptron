import { createRng, gaussian, uniform, type Rng } from './rng';
import type { DatasetConfig, DatasetId, DatasetSample } from './types';

export const SAMPLE_LIMITS = { min: 60, max: 400, step: 20, default: 160 } as const;
export const NOISE_LIMITS = { min: 0, max: 0.5, step: 0.01 } as const;

/** Samples are clamped just inside the visible [-1, 1] feature square. */
const AXIS_LIMIT = 0.98;

type RawPoint = { x: number; y: number };
type PointBuilder = (rng: Rng, label: 0 | 1, index: number, noise: number) => RawPoint;

/**
 * Each builder draws exactly one balanced class assignment (label = index % 2)
 * and places the point using the seeded generator. Bigger noise widens the
 * spread around the ideal geometry; zero noise leaves clean structure.
 */
const BUILDERS: Record<DatasetId, PointBuilder> = {
  gaussians(rng, label, _index, noise) {
    const spread = 0.09 + 0.62 * noise;
    const centre = label === 0 ? { x: -0.48, y: -0.38 } : { x: 0.48, y: 0.38 };
    return {
      x: centre.x + gaussian(rng) * spread,
      y: centre.y + gaussian(rng) * spread,
    };
  },

  xor(rng, label, index, noise) {
    const spread = 0.06 + 0.68 * noise;
    const jitterX = gaussian(rng) * spread;
    const jitterY = gaussian(rng) * spread;
    const pick = Math.floor(index / 2) % 2;
    if (label === 0) {
      // Class 0 sits where x and y have the same sign: top-right and bottom-left.
      const sign = pick === 0 ? 1 : -1;
      return { x: sign * 0.5 + jitterX, y: sign * 0.5 + jitterY };
    }
    // Class 1 sits where x and y have opposite signs: top-left and bottom-right.
    const signX = pick === 0 ? -1 : 1;
    return { x: signX * 0.5 + jitterX, y: -signX * 0.5 + jitterY };
  },

  circles(rng, label, _index, noise) {
    const targetRadius = label === 0 ? 0.3 : 0.76;
    const radialSpread = 0.012 + 0.28 * noise;
    const radius = Math.max(0, targetRadius + gaussian(rng) * radialSpread);
    const angle = uniform(rng, 0, Math.PI * 2);
    return { x: radius * Math.cos(angle), y: radius * Math.sin(angle) };
  },

  spiral(rng, label, _index, noise) {
    const progress = uniform(rng, 0.08, 1);
    const radius = 0.1 + 0.82 * progress;
    const angularSpread = 0.05 + 1.3 * noise;
    const angle = 2.4 * Math.PI * progress + label * Math.PI + gaussian(rng) * angularSpread;
    return { x: radius * Math.cos(angle), y: radius * Math.sin(angle) };
  },
};

function clampFeature(value: number): number {
  return Math.max(-AXIS_LIMIT, Math.min(AXIS_LIMIT, value));
}

function cleanSamples(samples: number): number {
  if (!Number.isFinite(samples)) {
    return SAMPLE_LIMITS.default;
  }
  return Math.max(2, Math.round(samples));
}

function cleanNoise(noise: number): number {
  if (!Number.isFinite(noise)) {
    return NOISE_LIMITS.min;
  }
  return Math.max(NOISE_LIMITS.min, Math.min(NOISE_LIMITS.max, noise));
}

export function generateDataset(id: DatasetId, config: DatasetConfig): DatasetSample[] {
  const builder = BUILDERS[id];
  if (!builder) {
    throw new Error(`Unknown dataset: ${String(id)}`);
  }

  const count = cleanSamples(config.samples);
  const noise = cleanNoise(config.noise);
  const rng = createRng(config.seed);
  const samples: DatasetSample[] = [];

  for (let index = 0; index < count; index += 1) {
    const label = (index % 2) as 0 | 1;
    const point = builder(rng, label, index, noise);
    samples.push({
      x: clampFeature(point.x),
      y: clampFeature(point.y),
      label,
    });
  }

  return samples;
}

export function countByClass(samples: readonly DatasetSample[]): { zero: number; one: number } {
  let zero = 0;
  for (const sample of samples) {
    if (sample.label === 0) {
      zero += 1;
    }
  }
  return { zero, one: samples.length - zero };
}
