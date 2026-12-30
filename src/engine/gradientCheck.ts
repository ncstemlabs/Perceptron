/**
 * Numerical gradient checking with central finite differences.
 *
 * For every parameter θ the numerical estimate is
 *
 *     ∂L/∂θ ≈ (L(θ + ε) − L(θ − ε)) / (2ε)
 *
 * Comparing it with the value produced by backpropagation is the strongest
 * check that the analytical gradients are correct.
 */

import type { DatasetSample } from '../datasets';
import { binaryCrossEntropyFromLogit } from './loss';
import {
  accumulateGradients,
  cloneNetwork,
  createForwardCache,
  createGradients,
  flattenParameters,
  forwardPass,
  unflattenParameters,
  zeroGradients,
  type Gradients,
  type Network,
} from './network';

export interface GradientCheckResult {
  parameterCount: number;
  maxAbsError: number;
  maxRelativeError: number;
  passed: boolean;
}

/** Mean binary cross-entropy over samples, computed from output logits. */
export function datasetLossFromLogits(network: Network, samples: readonly DatasetSample[]): number {
  if (samples.length === 0) {
    throw new RangeError('Loss needs at least one sample.');
  }
  const cache = createForwardCache(network);
  const last = network.layers.length - 1;
  let total = 0;
  for (const sample of samples) {
    forwardPass(network, [sample.x, sample.y], cache);
    total += binaryCrossEntropyFromLogit(cache.preActivations[last][0], sample.label);
  }
  return total / samples.length;
}

/** Finite-difference estimate of the mean-loss gradient for every parameter. */
export function numericalGradients(
  network: Network,
  samples: readonly DatasetSample[],
  epsilon = 1e-5,
): Gradients {
  if (!(epsilon > 0) || !Number.isFinite(epsilon)) {
    throw new RangeError(`Epsilon must be a positive number, received ${String(epsilon)}.`);
  }
  const probe = cloneNetwork(network);
  const vector = flattenParameters(probe);
  const grads = createGradients(probe);
  let index = 0;

  const difference = (): number => {
    const base = vector[index];
    vector[index] = base + epsilon;
    unflattenParameters(probe, vector);
    const plus = datasetLossFromLogits(probe, samples);
    vector[index] = base - epsilon;
    unflattenParameters(probe, vector);
    const minus = datasetLossFromLogits(probe, samples);
    vector[index] = base;
    unflattenParameters(probe, vector);
    return (plus - minus) / (2 * epsilon);
  };

  for (let layerIndex = 0; layerIndex < probe.layers.length; layerIndex += 1) {
    const layer = probe.layers[layerIndex];
    for (let j = 0; j < layer.biases.length; j += 1) {
      for (let i = 0; i < layer.weights[j].length; i += 1) {
        grads.weights[layerIndex][j][i] = difference();
        index += 1;
      }
    }
    for (let j = 0; j < layer.biases.length; j += 1) {
      grads.biases[layerIndex][j] = difference();
      index += 1;
    }
  }

  return grads;
}

/**
 * Compare analytical gradients from backpropagation with finite differences.
 * `tolerance` is the largest absolute error accepted for a pass.
 */
export function gradientCheck(
  network: Network,
  samples: readonly DatasetSample[],
  options: { epsilon?: number; tolerance?: number } = {},
): GradientCheckResult {
  const epsilon = options.epsilon ?? 1e-5;
  const tolerance = options.tolerance ?? 1e-5;
  const numerical = numericalGradients(network, samples, epsilon);
  const probe = cloneNetwork(network);
  const analytical = createGradients(probe);
  zeroGradients(analytical);
  accumulateGradients(probe, samples, analytical);

  const count = samples.length;
  let maxAbsError = 0;
  let maxRelativeError = 0;
  let parameterCount = 0;

  const compare = (analytic: number, numeric: number): void => {
    const a = analytic / count;
    const absError = Math.abs(a - numeric);
    const denominator = Math.max(1, Math.abs(a), Math.abs(numeric));
    const relativeError = absError / denominator;
    if (absError > maxAbsError) maxAbsError = absError;
    if (relativeError > maxRelativeError) maxRelativeError = relativeError;
    parameterCount += 1;
  };

  for (let layerIndex = 0; layerIndex < probe.layers.length; layerIndex += 1) {
    const layer = probe.layers[layerIndex];
    for (let j = 0; j < layer.biases.length; j += 1) {
      for (let i = 0; i < layer.weights[j].length; i += 1) {
        compare(analytical.weights[layerIndex][j][i], numerical.weights[layerIndex][j][i]);
      }
    }
    for (let j = 0; j < layer.biases.length; j += 1) {
      compare(analytical.biases[layerIndex][j], numerical.biases[layerIndex][j]);
    }
  }

  return {
    parameterCount,
    maxAbsError,
    maxRelativeError,
    passed: maxAbsError <= tolerance,
  };
}
