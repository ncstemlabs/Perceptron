/**
 * Mini-batch training, evaluation and the train/test split.
 *
 * Nothing here invents a metric: loss is the mean binary cross-entropy over
 * the given samples, and accuracy counts thresholded predictions (p ≥ 0.5)
 * that match the label.
 */

import type { DatasetSample } from '../datasets';
import { createRng, type Rng } from '../datasets/rng';
import { binaryCrossEntropyFromLogit, classFromProbability } from './loss';
import {
  applyGradients,
  backwardPass,
  createForwardCache,
  createGradients,
  forwardPass,
  zeroGradients,
  type Network,
} from './network';

/** Fraction of the generated data held out for testing. */
export const DEFAULT_TEST_FRACTION = 0.2;

export interface DataSplit {
  train: DatasetSample[];
  test: DatasetSample[];
}

export interface Evaluation {
  loss: number;
  accuracy: number;
}

export interface EpochMetrics {
  trainLoss: number;
  testLoss: number;
  trainAccuracy: number;
  testAccuracy: number;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** In-place Fisher–Yates shuffle. */
export function shuffleInPlace<T>(items: T[], rng: Rng): void {
  for (let i = items.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    const swap = items[i];
    items[i] = items[j];
    items[j] = swap;
  }
}

/**
 * Stratified train/test split, deterministic for a given (samples, seed).
 *
 * Each class is shuffled with its own seeded generator and the same fraction
 * of points is held out, so both classes appear in both sets. Training never
 * touches the test samples, and test metrics are always computed on held-out
 * samples only.
 */
export function splitTrainTest(
  samples: readonly DatasetSample[],
  options: { testFraction?: number; seed?: number } = {},
): DataSplit {
  const rawFraction = options.testFraction ?? DEFAULT_TEST_FRACTION;
  const fraction = Number.isFinite(rawFraction) ? clamp(rawFraction, 0.05, 0.5) : DEFAULT_TEST_FRACTION;
  const seed = options.seed ?? 4821;
  const rng = createRng((seed ^ 0x5bd1e995) >>> 0);
  const train: DatasetSample[] = [];
  const test: DatasetSample[] = [];

  for (const label of [0, 1] as const) {
    const group = samples.filter((sample) => sample.label === label);
    const order = group.map((_, index) => index);
    shuffleInPlace(order, rng);
    let testCount = Math.round(group.length * fraction);
    if (group.length >= 2) {
      testCount = clamp(testCount, 1, group.length - 1);
    } else {
      testCount = 0;
    }
    const testSlots = new Set(order.slice(0, testCount));
    group.forEach((sample, index) => {
      (testSlots.has(index) ? test : train).push(sample);
    });
  }

  return { train, test };
}

/**
 * Mean loss and accuracy of `network` on `samples`.
 * Loss is computed from output logits with the numerically stable formula.
 */
export function evaluateNetwork(network: Network, samples: readonly DatasetSample[]): Evaluation {
  if (samples.length === 0) {
    throw new RangeError('Cannot evaluate on an empty dataset.');
  }
  const cache = createForwardCache(network);
  const last = network.layers.length - 1;
  let totalLoss = 0;
  let correct = 0;

  for (const sample of samples) {
    const output = forwardPass(network, [sample.x, sample.y], cache);
    const logit = cache.preActivations[last][0];
    totalLoss += binaryCrossEntropyFromLogit(logit, sample.label);
    if (classFromProbability(output[0]) === sample.label) {
      correct += 1;
    }
  }

  return { loss: totalLoss / samples.length, accuracy: correct / samples.length };
}

export interface TrainEpochOptions {
  learningRate: number;
  batchSize: number;
  /** Seeded generator used to reshuffle the training set before the epoch. */
  rng: Rng;
}

/**
 * Run one epoch of mini-batch gradient descent.
 *
 * 1. Shuffle the training indices.
 * 2. For each mini-batch: zero the gradients, backpropagate every sample in
 *    the batch, then update every weight and bias once with the batch mean.
 * 3. Evaluate the updated network on the full train and test sets.
 */
export function trainEpoch(
  network: Network,
  trainData: readonly DatasetSample[],
  testData: readonly DatasetSample[],
  options: TrainEpochOptions,
): EpochMetrics {
  const count = trainData.length;
  if (count === 0) {
    throw new RangeError('Training needs at least one sample.');
  }
  const batchSize = Math.max(1, Math.min(count, Math.floor(options.batchSize) || 1));
  const order = Array.from({ length: count }, (_, index) => index);
  shuffleInPlace(order, options.rng);

  const grads = createGradients(network);
  const cache = createForwardCache(network);

  for (let start = 0; start < count; start += batchSize) {
    const end = Math.min(start + batchSize, count);
    zeroGradients(grads);
    for (let position = start; position < end; position += 1) {
      const sample = trainData[order[position]];
      backwardPass(network, [sample.x, sample.y], sample.label, grads, cache);
    }
    applyGradients(network, grads, options.learningRate, 1 / (end - start));
  }

  const train = evaluateNetwork(network, trainData);
  const test = evaluateNetwork(network, testData);
  return {
    trainLoss: train.loss,
    testLoss: test.loss,
    trainAccuracy: train.accuracy,
    testAccuracy: test.accuracy,
  };
}
