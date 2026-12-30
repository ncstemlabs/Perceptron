export type { DatasetConfig, DatasetId, DatasetInfo, DatasetSample } from './types';
export { DATASETS, getDatasetInfo } from './catalog';
export { NOISE_LIMITS, SAMPLE_LIMITS, countByClass, generateDataset } from './generate';
export { createRng, gaussian, uniform } from './rng';
export type { Rng } from './rng';
