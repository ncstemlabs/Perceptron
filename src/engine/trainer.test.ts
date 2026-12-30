import { describe, expect, it } from 'vitest';
import { DATASETS, generateDataset, type DatasetSample } from '../datasets';
import { createRng } from '../datasets/rng';
import {
  accumulateGradients,
  applyGradients,
  binaryCrossEntropyFromLogit,
  createGradients,
  createNetwork,
  evaluateNetwork,
  flattenParameters,
  parametersAreFinite,
  shuffleInPlace,
  splitTrainTest,
  stableSigmoid,
  trainEpoch,
  type EpochMetrics,
  type Network,
  type NetworkArchitecture,
} from './index';

const ARCH: NetworkArchitecture = { inputSize: 2, hiddenLayers: [8, 8], outputSize: 1 };

function trainRun(
  options: {
    datasetId?: 'gaussians' | 'xor' | 'circles' | 'spiral';
    samples?: number;
    noise?: number;
    hidden?: number[];
    activation?: 'relu' | 'tanh' | 'sigmoid';
    learningRate?: number;
    batchSize?: number;
    epochs?: number;
    weightSeed?: number;
    shuffleSeed?: number;
  } = {},
) {
  const datasetId = options.datasetId ?? 'gaussians';
  const defaultNoise = DATASETS.find((item) => item.id === datasetId)?.defaultNoise ?? 0.16;
  const data = generateDataset(datasetId, {
    samples: options.samples ?? 160,
    noise: options.noise ?? defaultNoise,
    seed: 4821,
  });
  const split = splitTrainTest(data, { seed: 4821 });
  const network = createNetwork(
    { inputSize: 2, hiddenLayers: options.hidden ?? [8, 8], outputSize: 1 },
    options.activation ?? 'relu',
    options.weightSeed ?? 9001,
  );
  const rng = createRng(options.shuffleSeed ?? 777);
  const history: EpochMetrics[] = [];
  const epochs = options.epochs ?? 200;
  for (let epoch = 1; epoch <= epochs; epoch += 1) {
    history.push(
      trainEpoch(network, split.train, split.test, {
        learningRate: options.learningRate ?? 0.03,
        batchSize: options.batchSize ?? 16,
        rng,
      }),
    );
  }
  return { network, split, data, history, last: history[history.length - 1] };
}

describe('splitTrainTest', () => {
  it('is deterministic for a given seed and changes with another seed', () => {
    const data = generateDataset('gaussians', { samples: 160, noise: 0.16, seed: 4821 });
    const a = splitTrainTest(data, { seed: 4821 });
    const b = splitTrainTest(data, { seed: 4821 });
    const c = splitTrainTest(data, { seed: 99 });
    expect(a).toEqual(b);
    expect(a.test).not.toEqual(c.test);
    expect(a.train).toHaveLength(128);
    expect(a.test).toHaveLength(32);
  });

  it.each(DATASETS.map((dataset) => dataset.id))(
    'keeps train and test disjoint, complete, and balanced for %s',
    (datasetId) => {
      const data = generateDataset(datasetId, { samples: 160, noise: 0.16, seed: 17 });
      const { train, test } = splitTrainTest(data, { testFraction: 0.2, seed: 17 });

      expect(train.length + test.length).toBe(data.length);
      expect(new Set([...train, ...test]).size).toBe(data.length);
      const overlap = test.filter((sample) => train.includes(sample));
      expect(overlap).toHaveLength(0);

      const countLabel = (set: DatasetSample[], label: 0 | 1) =>
        set.filter((sample) => sample.label === label).length;
      expect(countLabel(test, 0)).toBe(16);
      expect(countLabel(test, 1)).toBe(16);
      expect(countLabel(train, 0)).toBe(64);
      expect(countLabel(train, 1)).toBe(64);
    },
  );

  it('holds out one fifth of the generated points by default', () => {
    const data = generateDataset('spiral', { samples: 200, noise: 0.14, seed: 3 });
    const { train, test } = splitTrainTest(data, { seed: 3 });
    expect(test.length).toBe(40);
    expect(train.length).toBe(160);
  });

  it('keeps both sets non-empty for a tiny dataset', () => {
    const data = generateDataset('xor', { samples: 4, noise: 0.1, seed: 1 });
    const { train, test } = splitTrainTest(data, { seed: 1 });
    expect(train.length).toBeGreaterThan(0);
    expect(test.length).toBeGreaterThan(0);
  });

  it('clamps extreme test fractions to the supported range', () => {
    const data = generateDataset('gaussians', { samples: 60, noise: 0.1, seed: 5 });
    const tiny = splitTrainTest(data, { testFraction: -5, seed: 5 });
    expect(tiny.test.length).toBe(4); // 5% minimum: two classes × round(30 × 0.05) = 4
    const huge = splitTrainTest(data, { testFraction: 99, seed: 5 });
    expect(huge.train.length).toBe(30); // half held out at most
  });
});

describe('evaluateNetwork', () => {
  // Hidden output is ReLU(1) = 1 for every point, so the output logit is always 0.7 + 1 = 1.7.
  const network: Network = {
    architecture: { inputSize: 2, hiddenLayers: [1], outputSize: 1 },
    activation: 'relu',
    layers: [
      { weights: [[0, 0]], biases: [1] },
      { weights: [[1]], biases: [0.7] },
    ],
  };

  it('computes loss from logits and accuracy from thresholded predictions', () => {
    expect(stableSigmoid(1.7)).toBeGreaterThan(0.5);
    const samples: DatasetSample[] = [
      { x: 0, y: 0, label: 1 },
      { x: 0.5, y: -0.2, label: 0 },
    ];
    const result = evaluateNetwork(network, samples);
    const expectedLoss =
      (binaryCrossEntropyFromLogit(1.7, 1) + binaryCrossEntropyFromLogit(1.7, 0)) / 2;
    expect(result.loss).toBeCloseTo(expectedLoss, 12);
    expect(result.accuracy).toBe(0.5);
  });

  it('reports perfect accuracy when predictions match labels', () => {
    const samples: DatasetSample[] = [
      { x: 0, y: 0, label: 1 },
      { x: 0, y: 0, label: 1 },
    ];
    expect(evaluateNetwork(network, samples).accuracy).toBe(1);
  });

  it('throws on an empty set instead of returning a fake score', () => {
    expect(() => evaluateNetwork(network, [])).toThrow(RangeError);
  });
});

describe('real training', () => {
  it('learns Gaussian cluster classification and reports real train and test metrics', () => {
    const { last, network, split, history } = trainRun({
      datasetId: 'gaussians',
      epochs: 200,
      learningRate: 0.03,
      batchSize: 16,
    });
    expect(history).toHaveLength(200);
    expect(last.trainAccuracy).toBeGreaterThanOrEqual(0.98);
    expect(last.testAccuracy).toBeGreaterThanOrEqual(0.95);
    expect(last.testLoss).toBeLessThan(0.1);
    expect(last.testLoss).toBeLessThan(history[0].testLoss);

    // Metrics match an independent evaluation of the final weights on each split.
    const trainCheck = evaluateNetwork(network, split.train);
    const testCheck = evaluateNetwork(network, split.test);
    expect(last.trainAccuracy).toBeCloseTo(trainCheck.accuracy, 12);
    expect(last.testAccuracy).toBeCloseTo(testCheck.accuracy, 12);
    expect(last.trainLoss).toBeCloseTo(trainCheck.loss, 12);
    expect(last.testLoss).toBeCloseTo(testCheck.loss, 12);
  });

  it('learns XOR with hidden neurons (2 → 8 → 8 → 1)', () => {
    const { last, history, network } = trainRun({
      datasetId: 'xor',
      epochs: 300,
      learningRate: 0.05,
      batchSize: 16,
    });
    expect(last.trainAccuracy).toBeGreaterThanOrEqual(0.95);
    expect(last.testAccuracy).toBeGreaterThanOrEqual(0.9);
    expect(last.trainLoss).toBeLessThan(0.15);
    expect(last.testLoss).toBeLessThan(0.2);
    expect(last.trainLoss).toBeLessThan(history[0].trainLoss);
    expect(parametersAreFinite(network)).toBe(true);
  });

  it('learns XOR with a single hidden layer of 8 ReLU neurons', () => {
    const { last } = trainRun({
      datasetId: 'xor',
      hidden: [8],
      epochs: 200,
      learningRate: 0.05,
      batchSize: 16,
    });
    expect(last.trainAccuracy).toBeGreaterThanOrEqual(0.95);
    expect(last.testAccuracy).toBeGreaterThanOrEqual(0.95);
  });

  it('learns concentric circles with ReLU', () => {
    const { last } = trainRun({
      datasetId: 'circles',
      samples: 200,
      epochs: 200,
      learningRate: 0.1,
      batchSize: 16,
    });
    expect(last.trainAccuracy).toBeGreaterThanOrEqual(0.95);
    expect(last.testAccuracy).toBeGreaterThanOrEqual(0.95);
  });

  it('trains with Tanh and Sigmoid hidden activations too', () => {
    const tanhRun = trainRun({
      datasetId: 'gaussians',
      activation: 'tanh',
      epochs: 100,
      learningRate: 0.1,
      batchSize: 16,
    });
    expect(tanhRun.last.testAccuracy).toBeGreaterThanOrEqual(0.95);

    const sigmoidRun = trainRun({
      datasetId: 'gaussians',
      activation: 'sigmoid',
      epochs: 150,
      learningRate: 0.3,
      batchSize: 16,
    });
    expect(sigmoidRun.last.testAccuracy).toBeGreaterThanOrEqual(0.95);
  });

  it('is deterministic for fixed seeds and differs for another weight seed', () => {
    const a = trainRun({ datasetId: 'gaussians', epochs: 15 });
    const b = trainRun({ datasetId: 'gaussians', epochs: 15 });
    const c = trainRun({ datasetId: 'gaussians', epochs: 15, weightSeed: 9002 });
    expect(a.history).toEqual(b.history);
    expect(a.last).not.toEqual(c.last);
  });

  it('changes batches when the batch size changes', () => {
    const full = trainRun({ datasetId: 'gaussians', epochs: 10, batchSize: 128 });
    const small = trainRun({ datasetId: 'gaussians', epochs: 10, batchSize: 1 });
    expect(full.history[0].trainLoss).not.toBeCloseTo(small.history[0].trainLoss, 6);
    expect(full.last.trainLoss).toBeGreaterThan(0);
    expect(small.last.trainLoss).toBeGreaterThan(0);
  });

  it('clamps a batch size larger than the training set', () => {
    const { last } = trainRun({ datasetId: 'gaussians', epochs: 5, batchSize: 100000 });
    expect(Number.isFinite(last.trainLoss)).toBe(true);
    expect(last.trainAccuracy).toBeGreaterThanOrEqual(0);
    expect(last.trainAccuracy).toBeLessThanOrEqual(1);
  });

  it('keeps every metric and parameter finite at the highest learning rate', () => {
    const { network, history } = trainRun({
      datasetId: 'xor',
      activation: 'relu',
      epochs: 60,
      learningRate: 0.5,
      batchSize: 16,
    });
    expect(parametersAreFinite(network)).toBe(true);
    for (const point of history) {
      for (const key of ['trainLoss', 'testLoss', 'trainAccuracy', 'testAccuracy'] as const) {
        expect(Number.isFinite(point[key])).toBe(true);
      }
      expect(point.trainLoss).toBeGreaterThanOrEqual(0);
      expect(point.trainAccuracy).toBeGreaterThanOrEqual(0);
      expect(point.trainAccuracy).toBeLessThanOrEqual(1);
      expect(point.testAccuracy).toBeGreaterThanOrEqual(0);
      expect(point.testAccuracy).toBeLessThanOrEqual(1);
    }
  });

  it('rejects an empty training set', () => {
    const network = createNetwork(ARCH, 'relu', 1);
    const sample = generateDataset('gaussians', { samples: 2, noise: 0, seed: 1 });
    expect(() =>
      trainEpoch(network, [], sample, { learningRate: 0.1, batchSize: 4, rng: createRng(1) }),
    ).toThrow(RangeError);
  });

  it('shuffleInPlace produces a deterministic permutation', () => {
    const items = Array.from({ length: 20 }, (_, index) => index);
    const first = [...items];
    const second = [...items];
    shuffleInPlace(first, createRng(42));
    shuffleInPlace(second, createRng(42));
    expect(first).toEqual(second);
    expect([...first].sort((a, b) => a - b)).toEqual(items);
    expect(first).not.toEqual(items);
  });
});

describe('full-batch gradient descent sanity check', () => {
  it('one step on the mean loss lowers the loss and changes parameters', () => {
    const data = generateDataset('gaussians', { samples: 40, noise: 0.1, seed: 6 });
    const network = createNetwork({ inputSize: 2, hiddenLayers: [4], outputSize: 1 }, 'sigmoid', 44);
    const before = evaluateNetwork(network, data).loss;
    const paramsBefore = flattenParameters(network);
    const grads = createGradients(network);
    accumulateGradients(network, data, grads);
    applyGradients(network, grads, 0.5, 1 / data.length);
    const after = evaluateNetwork(network, data).loss;
    expect(flattenParameters(network)).not.toEqual(paramsBefore);
    expect(after).toBeLessThan(before);
  });
});
