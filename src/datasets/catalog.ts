import type { DatasetId, DatasetInfo } from './types';

export const DATASETS: readonly DatasetInfo[] = [
  {
    id: 'gaussians',
    name: 'Gaussian clusters',
    description: 'Two compact clouds with a straight boundary between them.',
    property: 'Linearly separable',
    defaultNoise: 0.16,
  },
  {
    id: 'xor',
    name: 'XOR',
    description: 'Alternating quadrants, labelled by the sign of x₁ · x₂.',
    property: 'Not linearly separable',
    defaultNoise: 0.16,
  },
  {
    id: 'circles',
    name: 'Concentric circles',
    description: 'A small inner ring nested inside a larger outer ring.',
    property: 'Needs a closed boundary',
    defaultNoise: 0.14,
  },
  {
    id: 'spiral',
    name: 'Spiral',
    description: 'Two interleaved arms winding outward from the centre.',
    property: 'Interleaved classes',
    defaultNoise: 0.12,
  },
];

export function getDatasetInfo(id: DatasetId): DatasetInfo {
  const info = DATASETS.find((dataset) => dataset.id === id);
  if (!info) {
    throw new Error(`Unknown dataset: ${String(id)}`);
  }
  return info;
}
