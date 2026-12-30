import type { LabPreset } from '../state/labReducer';

export interface Experiment {
  index: string;
  title: string;
  variable: string;
  summary: string;
  focus: string;
  preset: LabPreset;
}

/**
 * Guided studies. Each preset uses the same Laboratory controls, with values
 * that converge under the real engine (see presets.test.ts).
 */
export const EXPERIMENTS: readonly Experiment[] = [
  {
    index: '01',
    title: 'The shape of a boundary',
    variable: 'Hidden layers',
    summary:
      'Train a small network on two clouds of points and inspect the boundary it draws between them.',
    focus: 'How architecture shapes the decision boundary.',
    preset: {
      datasetId: 'gaussians',
      samples: 160,
      architecture: { inputSize: 2, hiddenLayers: [8, 8], outputSize: 1 },
      activation: 'relu',
      learningRateIndex: 6,
      batchSizeIndex: 3,
      epochs: 200,
    },
  },
  {
    index: '02',
    title: 'XOR: one layer, then two',
    variable: 'Depth',
    summary:
      'Train XOR with a single hidden layer. Then add a second layer, retrain, and compare the boundary and the test score.',
    focus: 'Why non-linearity matters and how depth changes the boundary.',
    preset: {
      datasetId: 'xor',
      samples: 160,
      architecture: { inputSize: 2, hiddenLayers: [8], outputSize: 1 },
      activation: 'relu',
      learningRateIndex: 7,
      batchSizeIndex: 3,
      epochs: 200,
    },
  },
  {
    index: '03',
    title: 'Rings and network width',
    variable: 'Neurons per layer',
    summary:
      'Start with four neurons per layer, reduce or raise the width, and retrain to see when the network can wrap around the inner ring.',
    focus: 'Width as a measure of capacity.',
    preset: {
      datasetId: 'circles',
      samples: 200,
      architecture: { inputSize: 2, hiddenLayers: [4, 4], outputSize: 1 },
      activation: 'relu',
      learningRateIndex: 8,
      batchSizeIndex: 3,
      epochs: 200,
    },
  },
  {
    index: '04',
    title: 'Spiral under noise',
    variable: 'Noise level',
    summary:
      'Raise the noise and compare training accuracy with test accuracy as the task gets harder.',
    focus: 'Overfitting, seen through the train–test gap.',
    preset: {
      datasetId: 'spiral',
      samples: 200,
      noise: 0.2,
      architecture: { inputSize: 2, hiddenLayers: [16, 16], outputSize: 1 },
      activation: 'relu',
      learningRateIndex: 8,
      batchSizeIndex: 3,
      epochs: 300,
    },
  },
];
