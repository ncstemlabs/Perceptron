export type DatasetId = 'gaussians' | 'xor' | 'circles' | 'spiral';

/** One 2D point with a binary label. Coordinates live in [-1, 1]. */
export interface DatasetSample {
  x: number;
  y: number;
  label: 0 | 1;
}

export interface DatasetConfig {
  /** Total number of samples to generate. */
  samples: number;
  /** Noise level inside the generator's supported range. */
  noise: number;
  /** Seed for the deterministic random number generator. */
  seed: number;
}

export interface DatasetInfo {
  id: DatasetId;
  name: string;
  /** One-sentence description of the geometric pattern. */
  description: string;
  /** What a classifier must be able to do to solve the pattern. */
  property: string;
  /** Noise level that gives a clear but realistic preview. */
  defaultNoise: number;
}
