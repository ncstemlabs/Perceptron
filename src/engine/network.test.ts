import { describe, expect, it } from 'vitest';
import { generateDataset, type DatasetId } from '../datasets';
import { countTrainableParameters } from './architecture';
import {
  accumulateGradients,
  applyGradients,
  backwardPass,
  cloneNetwork,
  createForwardCache,
  createGradients,
  createNetwork,
  flattenParameters,
  forwardPass,
  gradientCheck,
  initialisationStdDev,
  parametersAreFinite,
  predictProbability,
  stableSigmoid,
  unflattenParameters,
  zeroGradients,
  type Network,
  type NetworkArchitecture,
} from './index';

const XOR_ARCH: NetworkArchitecture = {
  inputSize: 2,
  hiddenLayers: [8, 8],
  outputSize: 1,
};

/** Mean and sample standard deviation of a flat list. */
function meanAndStd(values: number[]): { mean: number; std: number } {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  const variance =
    values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (values.length - 1);
  return { mean, std: Math.sqrt(variance) };
}

describe('weight initialisation', () => {
  it('uses He standard deviation for ReLU and Xavier for tanh/sigmoid', () => {
    expect(initialisationStdDev('relu', 8, 16)).toBeCloseTo(Math.sqrt(2 / 8), 12);
    expect(initialisationStdDev('tanh', 8, 16)).toBeCloseTo(Math.sqrt(2 / 24), 12);
    expect(initialisationStdDev('sigmoid', 8, 16)).toBeCloseTo(Math.sqrt(2 / 24), 12);
  });

  it('produces the same weights for the same seed and different weights for another seed', () => {
    const first = createNetwork(XOR_ARCH, 'relu', 9001);
    const second = createNetwork(XOR_ARCH, 'relu', 9001);
    const other = createNetwork(XOR_ARCH, 'relu', 9002);
    expect(flattenParameters(first)).toEqual(flattenParameters(second));
    expect(flattenParameters(first)).not.toEqual(flattenParameters(other));
  });

  it('creates one layer per transition with the right shapes and zero biases', () => {
    const network = createNetwork({ inputSize: 2, hiddenLayers: [4, 3], outputSize: 1 }, 'tanh', 11);
    expect(network.layers).toHaveLength(3);
    expect(network.layers[0].weights).toHaveLength(4);
    expect(network.layers[0].weights[0]).toHaveLength(2);
    expect(network.layers[0].biases).toEqual([0, 0, 0, 0]);
    expect(network.layers[1].weights).toHaveLength(3);
    expect(network.layers[1].weights[0]).toHaveLength(4);
    expect(network.layers[2].weights).toHaveLength(1);
    expect(network.layers[2].weights[0]).toHaveLength(3);
    expect(flattenParameters(network)).toHaveLength(countTrainableParameters(network.architecture));
  });

  it('matches the expected standard deviation across many weights', () => {
    const deep: NetworkArchitecture = {
      inputSize: 2,
      hiddenLayers: [64, 64, 64, 64, 64, 64],
      outputSize: 1,
    };
    const reluNet = createNetwork(deep, 'relu', 7);
    const tanhNet = createNetwork(deep, 'tanh', 7);
    const reluWeights = reluNet.layers[1].weights.flat();
    const tanhWeights = tanhNet.layers[1].weights.flat();
    expect(meanAndStd(reluWeights).std).toBeCloseTo(Math.sqrt(2 / 64), 1);
    expect(meanAndStd(tanhWeights).std).toBeCloseTo(Math.sqrt(2 / 128), 1);
    expect(Math.abs(meanAndStd(reluWeights).std - Math.sqrt(2 / 64)) / Math.sqrt(2 / 64)).toBeLessThan(0.08);
    expect(Math.abs(meanAndStd(tanhWeights).std - Math.sqrt(2 / 128)) / Math.sqrt(2 / 128)).toBeLessThan(0.08);
    // The output layer is sigmoid, so even a ReLU network initialises it with Xavier.
    expect(reluNet.layers[5].weights[0]).toHaveLength(64);
  });

  it('rejects unknown activations and invalid sizes', () => {
    expect(() => createNetwork(XOR_ARCH, 'gelu' as never, 1)).toThrow(RangeError);
    expect(() =>
      createNetwork({ inputSize: 2, hiddenLayers: [0], outputSize: 1 }, 'relu', 1),
    ).toThrow(RangeError);
  });

  it('builds a linear classifier when there are no hidden layers', () => {
    // 2 → 1: one sigmoid output neuron, so the decision boundary is a straight line.
    const linear = createNetwork({ inputSize: 2, hiddenLayers: [], outputSize: 1 }, 'relu', 4821);
    expect(linear.layers).toHaveLength(1);
    expect(linear.layers[0].weights).toHaveLength(1);
    expect(linear.layers[0].weights[0]).toHaveLength(2);
    expect(countTrainableParameters(linear.architecture)).toBe(3);
    expect(linear.layers[0].biases).toEqual([0]);

    // Forward pass: p = σ(w₁x₁ + w₂x₂ + b).
    linear.layers[0].weights = [[0.5, -0.25]];
    linear.layers[0].biases = [0.1];
    const expected = stableSigmoid(0.5 * 1 - 0.25 * -1 + 0.1);
    expect(predictProbability(linear, [1, -1])).toBeCloseTo(expected, 12);
    expect(predictProbability(linear, [0, 0])).toBeCloseTo(stableSigmoid(0.1), 12);
  });
});

describe('forward propagation', () => {
  it('matches a hand-computed example', () => {
    const network: Network = {
      architecture: { inputSize: 2, hiddenLayers: [2], outputSize: 1 },
      activation: 'relu',
      layers: [
        {
          weights: [
            [0.5, -0.5],
            [0.25, 0.75],
          ],
          biases: [0.1, -0.2],
        },
        { weights: [[1.5, -1.0]], biases: [0.05] },
      ],
    };
    // Hidden pre-activations: z0 = 0.5 + 0.5 + 0.1 = 1.1 → ReLU 1.1; z1 = 0.25 − 0.75 − 0.2 = −0.7 → 0.
    // Output pre-activation: z = 1.5 × 1.1 + (−1) × 0 + 0.05 = 1.7.
    const expected = stableSigmoid(1.7);
    const cache = createForwardCache(network);
    const output = forwardPass(network, [1, -1], cache);
    expect(output).toEqual([expected]);
    expect(predictProbability(network, [1, -1])).toBe(expected);
    expect(cache.preActivations[0][0]).toBeCloseTo(1.1, 12);
    expect(cache.preActivations[0][1]).toBeCloseTo(-0.7, 12);
    expect(cache.activations[1][0]).toBeCloseTo(1.1, 12);
    expect(cache.activations[1][1]).toBe(0);
    expect(cache.preActivations[1][0]).toBeCloseTo(1.7, 12);
    expect(predictProbability(network, [1, -1])).toBeGreaterThan(0.5);
  });

  it.each(['relu', 'tanh', 'sigmoid'] as const)(
    'returns finite probabilities inside (0, 1) with %s hidden layers',
    (activation) => {
      const network = createNetwork(XOR_ARCH, activation, 31);
      const ids: DatasetId[] = ['gaussians', 'xor', 'circles', 'spiral'];
      for (const id of ids) {
        const samples = generateDataset(id, { samples: 40, noise: 0.3, seed: 12 });
        for (const sample of samples) {
          const probability = predictProbability(network, [sample.x, sample.y]);
          expect(Number.isFinite(probability)).toBe(true);
          expect(probability).toBeGreaterThan(0);
          expect(probability).toBeLessThan(1);
        }
      }
    },
  );

  it('rejects an input with the wrong number of features', () => {
    const network = createNetwork(XOR_ARCH, 'relu', 1);
    expect(() => forwardPass(network, [0.5])).toThrow(RangeError);
  });
});

describe('backpropagation', () => {
  it('matches hand-computed gradients on the worked example', () => {
    const network: Network = {
      architecture: { inputSize: 2, hiddenLayers: [2], outputSize: 1 },
      activation: 'relu',
      layers: [
        {
          weights: [
            [0.5, -0.5],
            [0.25, 0.75],
          ],
          biases: [0.1, -0.2],
        },
        { weights: [[1.5, -1.0]], biases: [0.05] },
      ],
    };
    const grads = createGradients(network);
    backwardPass(network, [1, -1], 1, grads);

    const delta = stableSigmoid(1.7) - 1; // p − y
    const hiddenDelta = 1.5 * delta; // only neuron 0 was active (z = 1.1)
    expect(grads.weights[1][0][0]).toBeCloseTo(delta * 1.1, 12);
    expect(grads.weights[1][0][1]).toBeCloseTo(0, 12);
    expect(grads.biases[1][0]).toBeCloseTo(delta, 12);
    expect(grads.weights[0][0][0]).toBeCloseTo(hiddenDelta * 1, 12);
    expect(grads.weights[0][0][1]).toBeCloseTo(hiddenDelta * -1, 12);
    expect(grads.weights[0][1][0]).toBeCloseTo(0, 12);
    expect(grads.biases[0][0]).toBeCloseTo(hiddenDelta, 12);
    expect(grads.biases[0][1]).toBeCloseTo(0, 12);
  });

  it.each([
    { name: 'relu 2→4→1', activation: 'relu' as const, hidden: [4], seed: 123 },
    { name: 'relu 2→3→2→1 (kink-free seed)', activation: 'relu' as const, hidden: [3, 2], seed: 6 },
    { name: 'tanh 2→3→2→1', activation: 'tanh' as const, hidden: [3, 2], seed: 123 },
    { name: 'tanh 2→4→3→2→1', activation: 'tanh' as const, hidden: [4, 3, 2], seed: 42 },
    { name: 'sigmoid 2→3→2→1', activation: 'sigmoid' as const, hidden: [3, 2], seed: 123 },
    { name: 'sigmoid 2→5→1', activation: 'sigmoid' as const, hidden: [5], seed: 77 },
  ])('analytical gradients match finite differences: $name', ({ activation, hidden, seed }) => {
    const samples = generateDataset('xor', { samples: 12, noise: 0.1, seed: 5 });
    const network = createNetwork(
      { inputSize: 2, hiddenLayers: hidden, outputSize: 1 },
      activation,
      seed,
    );
    const result = gradientCheck(network, samples, { epsilon: 1e-5, tolerance: 1e-6 });
    expect(result.parameterCount).toBe(countTrainableParameters(network.architecture));
    expect(result.maxAbsError).toBeLessThan(1e-6);
    expect(result.passed).toBe(true);
  });

  it('accumulates gradients linearly over samples', () => {
    const samples = generateDataset('gaussians', { samples: 6, noise: 0.1, seed: 3 });
    const network = createNetwork({ inputSize: 2, hiddenLayers: [4], outputSize: 1 }, 'tanh', 55);
    const combined = createGradients(network);
    accumulateGradients(network, samples, combined);
    const firstHalf = createGradients(network);
    const secondHalf = createGradients(network);
    accumulateGradients(network, samples.slice(0, 3), firstHalf);
    accumulateGradients(network, samples.slice(3), secondHalf);
    const flatCombined = flattenGradients(network, combined);
    const flatFirst = flattenGradients(network, firstHalf);
    const flatSecond = flattenGradients(network, secondHalf);
    flatCombined.forEach((value, index) =>
      expect(value).toBeCloseTo(flatFirst[index] + flatSecond[index], 12),
    );
  });

  it('zeroGradients clears every accumulated value', () => {
    const network = createNetwork(XOR_ARCH, 'relu', 5);
    const samples = generateDataset('xor', { samples: 8, noise: 0.1, seed: 5 });
    const grads = createGradients(network);
    accumulateGradients(network, samples, grads);
    expect(flattenGradients(network, grads).some((value) => value !== 0)).toBe(true);
    zeroGradients(grads);
    expect(flattenGradients(network, grads).every((value) => value === 0)).toBe(true);
  });
});

function flattenGradients(network: Network, grads: ReturnType<typeof createGradients>): number[] {
  const flat: number[] = [];
  for (let layerIndex = 0; layerIndex < network.layers.length; layerIndex += 1) {
    for (const row of grads.weights[layerIndex]) flat.push(...row);
    flat.push(...grads.biases[layerIndex]);
  }
  return flat;
}

describe('gradient descent updates', () => {
  it('changes weights and biases and lowers the loss on a real batch', () => {
    const data = generateDataset('gaussians', { samples: 24, noise: 0.12, seed: 4 });
    const network = createNetwork({ inputSize: 2, hiddenLayers: [4], outputSize: 1 }, 'tanh', 21);
    const before = flattenParameters(network);
    const lossBefore = meanLoss(network, data);

    const grads = createGradients(network);
    accumulateGradients(network, data, grads);
    const result = applyGradients(network, grads, 0.2, 1 / data.length);
    const after = flattenParameters(network);

    expect(result.skipped).toBe(0);
    expect(result.updated).toBe(before.length);
    expect(after).not.toEqual(before);
    const lossAfter = meanLoss(network, data);
    expect(lossAfter).toBeLessThan(lossBefore);
  });

  it('performs the exact update w ← w − learningRate · scale · gradient', () => {
    const network = createNetwork({ inputSize: 2, hiddenLayers: [2], outputSize: 1 }, 'tanh', 3);
    const grads = createGradients(network);
    const samples = generateDataset('gaussians', { samples: 2, noise: 0.1, seed: 2 });
    accumulateGradients(network, samples, grads);
    const weightsBefore = network.layers[0].weights.map((row) => row.slice());
    const gradW = grads.weights[0].map((row) => row.slice());
    applyGradients(network, grads, 0.1, 0.5);
    for (let j = 0; j < weightsBefore.length; j += 1) {
      for (let i = 0; i < weightsBefore[j].length; i += 1) {
        expect(network.layers[0].weights[j][i]).toBeCloseTo(
          weightsBefore[j][i] - 0.1 * 0.5 * gradW[j][i],
          12,
        );
      }
    }
  });

  it('skips non-finite updates so weights never become NaN or Infinity', () => {
    const network = createNetwork(XOR_ARCH, 'relu', 9);
    const grads = createGradients(network);
    const before = flattenParameters(network);
    grads.weights[0][0][0] = Number.NaN;
    grads.weights[0][1][0] = Number.POSITIVE_INFINITY;
    grads.biases[1][0] = Number.NaN;
    const result = applyGradients(network, grads, 0.1, 1);
    expect(result.skipped).toBe(3);
    expect(result.updated).toBe(before.length - 3);
    expect(parametersAreFinite(network)).toBe(true);
    expect(network.layers[0].weights[0][0]).toBe(before[0]);
    expect(Number.isFinite(predictProbability(network, [0.2, -0.4]))).toBe(true);
  });

  it('skips every parameter when the learning rate is not finite', () => {
    const network = createNetwork({ inputSize: 2, hiddenLayers: [2], outputSize: 1 }, 'relu', 2);
    const grads = createGradients(network);
    accumulateGradients(network, generateDataset('xor', { samples: 4, noise: 0.1, seed: 2 }), grads);
    const before = flattenParameters(network);
    const result = applyGradients(network, grads, Number.NaN, 1);
    expect(result.updated).toBe(0);
    expect(result.skipped).toBe(before.length);
    expect(flattenParameters(network)).toEqual(before);
  });
});

function meanLoss(network: Network, samples: readonly { x: number; y: number; label: 0 | 1 }[]): number {
  const cache = createForwardCache(network);
  const last = network.layers.length - 1;
  let total = 0;
  for (const sample of samples) {
    forwardPass(network, [sample.x, sample.y], cache);
    const logit = cache.preActivations[last][0];
    total += Math.max(logit, 0) - logit * sample.label + Math.log1p(Math.exp(-Math.abs(logit)));
  }
  return total / samples.length;
}

describe('parameter vectors, cloning and reset', () => {
  it('round-trips parameters through flatten and unflatten', () => {
    const network = createNetwork({ inputSize: 2, hiddenLayers: [3, 2], outputSize: 1 }, 'relu', 8);
    const flat = flattenParameters(network);
    const clone = createNetwork({ inputSize: 2, hiddenLayers: [3, 2], outputSize: 1 }, 'relu', 8);
    unflattenParameters(clone, flat.map((value) => value * 2));
    expect(flattenParameters(clone)).toEqual(flat.map((value) => value * 2));
    expect(() => unflattenParameters(clone, flat.slice(1))).toThrow(RangeError);
  });

  it('cloneNetwork is an independent deep copy', () => {
    const original = createNetwork({ inputSize: 2, hiddenLayers: [2], outputSize: 1 }, 'tanh', 5);
    const copy = cloneNetwork(original);
    copy.layers[0].weights[0][0] = 999;
    copy.layers[0].biases[0] = 999;
    copy.architecture.hiddenLayers[0] = 7;
    expect(original.layers[0].weights[0][0]).not.toBe(999);
    expect(original.layers[0].biases[0]).toBe(0);
    expect(original.architecture.hiddenLayers).toEqual([2]);
  });

  it('re-creating a network with the same seed restores the exact starting parameters', () => {
    const network = createNetwork(XOR_ARCH, 'relu', 9001);
    const initial = flattenParameters(network);
    const grads = createGradients(network);
    const samples = generateDataset('gaussians', { samples: 30, noise: 0.2, seed: 1 });
    for (let step = 0; step < 5; step += 1) {
      zeroGradients(grads);
      accumulateGradients(network, samples, grads);
      applyGradients(network, grads, 0.1, 1 / samples.length);
    }
    expect(flattenParameters(network)).not.toEqual(initial);
    const restored = createNetwork(XOR_ARCH, 'relu', 9001);
    expect(flattenParameters(restored)).toEqual(initial);
  });
});
