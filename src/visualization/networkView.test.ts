import { describe, expect, it } from 'vitest';
import {
  createForwardCache,
  createNetwork,
  forwardPass,
  predictProbability,
  type Network,
} from '../engine';
import {
  MAX_EDGE_WIDTH,
  MIN_EDGE_WIDTH,
  activationStrength,
  computeActivationSnapshot,
  edgeOpacity,
  edgeStrokeWidth,
  inspectSample,
  maxAbsWeight,
  weightMagnitude,
  weightTone,
} from './networkView';

const ARCH = { inputSize: 2, hiddenLayers: [4, 3], outputSize: 1 };

/** A tiny hand-written network so weight assertions are exact. */
const HAND_NETWORK: Network = {
  architecture: { inputSize: 2, hiddenLayers: [1], outputSize: 1 },
  activation: 'relu',
  layers: [
    { weights: [[0.2, -1.5]], biases: [0.1] },
    { weights: [[0.7]], biases: [-0.2] },
  ],
};

describe('activation snapshot', () => {
  it('copies the real forward pass values for every layer', () => {
    const network = createNetwork(ARCH, 'tanh', 23);
    const input = [0.6, -0.35];
    const cache = createForwardCache(network);
    const output = forwardPass(network, input, cache);
    const snapshot = computeActivationSnapshot(network, input);

    expect(snapshot.input).toEqual(input);
    expect(snapshot.hidden).toHaveLength(2);
    expect(snapshot.hidden[0]).toEqual(cache.activations[1]);
    expect(snapshot.hidden[1]).toEqual(cache.activations[2]);
    expect(snapshot.hiddenPre[0]).toEqual(cache.preActivations[0]);
    expect(snapshot.hiddenPre[1]).toEqual(cache.preActivations[1]);
    expect(snapshot.output).toBe(output[0]);
    expect(snapshot.outputPre).toBe(cache.preActivations[2][0]);
  });

  it('returns copies that do not share buffers with the cache', () => {
    const network = createNetwork(ARCH, 'relu', 4);
    const snapshot = computeActivationSnapshot(network, [0.2, 0.9]);
    const before = snapshot.hidden[0].slice();
    snapshot.hidden[0][0] += 100;
    const again = computeActivationSnapshot(network, [0.2, 0.9]);
    expect(again.hidden[0]).toEqual(before);
  });

  it('keeps ReLU hidden activations non-negative and the output inside (0, 1)', () => {
    const network = createNetwork({ inputSize: 2, hiddenLayers: [3], outputSize: 1 }, 'relu', 11);
    const snapshot = computeActivationSnapshot(network, [-0.7, 0.4]);
    for (const value of snapshot.hidden[0]) {
      expect(value).toBeGreaterThanOrEqual(0);
      expect(Number.isFinite(value)).toBe(true);
    }
    expect(snapshot.output).toBe(predictProbability(network, [-0.7, 0.4]));
    expect(snapshot.output).toBeGreaterThan(0);
    expect(snapshot.output).toBeLessThan(1);
  });

  it('supports deep architectures with several hidden layers', () => {
    const network = createNetwork(
      { inputSize: 2, hiddenLayers: [2, 1, 2, 1], outputSize: 1 },
      'sigmoid',
      8,
    );
    const snapshot = computeActivationSnapshot(network, [0.1, -0.1]);
    expect(snapshot.hidden.map((layer) => layer.length)).toEqual([2, 1, 2, 1]);
    expect(snapshot.hiddenPre.map((layer) => layer.length)).toEqual([2, 1, 2, 1]);
  });
});

describe('sample inspection', () => {
  it('returns the real probability, thresholded class, and correctness', () => {
    const network = createNetwork(ARCH, 'tanh', 31);
    const point = { x: 0.4, y: -0.2 };
    const probability = predictProbability(network, [point.x, point.y]);
    const expectedClass = probability >= 0.5 ? 1 : 0;

    const calledOne = inspectSample(network, { ...point, label: 1 });
    expect(calledOne.probability).toBeCloseTo(probability, 12);
    expect(calledOne.predictedClass).toBe(expectedClass);
    expect(calledOne.correct).toBe(expectedClass === 1);

    const calledZero = inspectSample(network, { ...point, label: 0 });
    expect(calledZero.correct).toBe(expectedClass === 0);
  });

  it('reports a wrong prediction when the label disagrees with the output', () => {
    // At (0, 0): hidden ReLU is relu(0.1) = 0.1, so the output logit is 0.7·0.1 − 0.2 = −0.13 < 0 → class 0.
    const point = { x: 0, y: 0 };
    const inspection = inspectSample(HAND_NETWORK, { ...point, label: 1 });
    expect(inspection.predictedClass).toBe(0);
    expect(inspection.correct).toBe(false);
    expect(inspection.probability).toBeLessThan(0.5);
  });
});

describe('activation strength encoding', () => {
  it('maps input features by magnitude, clamped to [0, 1]', () => {
    expect(activationStrength('input', 'relu', 0.6)).toBeCloseTo(0.6, 12);
    expect(activationStrength('input', 'relu', -0.8)).toBeCloseTo(0.8, 12);
    expect(activationStrength('input', 'relu', 2)).toBe(1);
    expect(activationStrength('input', 'relu', Number.NaN)).toBe(0);
  });

  it('maps the output probability directly', () => {
    expect(activationStrength('output', 'relu', 0.75)).toBe(0.75);
    expect(activationStrength('output', 'relu', 1)).toBe(1);
    expect(activationStrength('output', 'relu', 0)).toBe(0);
    expect(activationStrength('output', 'relu', -0.3)).toBe(0);
    expect(activationStrength('output', 'relu', 1.4)).toBe(1);
  });

  it('normalises ReLU hidden activations by the layer peak', () => {
    expect(activationStrength('hidden', 'relu', 2, 4)).toBe(0.5);
    expect(activationStrength('hidden', 'relu', 4, 4)).toBe(1);
    expect(activationStrength('hidden', 'relu', 0, 4)).toBe(0);
    expect(activationStrength('hidden', 'relu', 1, 0)).toBe(0);
    expect(activationStrength('hidden', 'relu', -1, 4)).toBe(0);
  });

  it('maps Tanh hidden activations by absolute value and Sigmoid by distance from 0.5', () => {
    expect(activationStrength('hidden', 'tanh', -0.6)).toBeCloseTo(0.6, 12);
    expect(activationStrength('hidden', 'tanh', 0.3)).toBeCloseTo(0.3, 12);
    expect(activationStrength('hidden', 'tanh', 1.4)).toBe(1);
    expect(activationStrength('hidden', 'sigmoid', 0.5)).toBe(0);
    expect(activationStrength('hidden', 'sigmoid', 0.75)).toBeCloseTo(0.5, 12);
    expect(activationStrength('hidden', 'sigmoid', 1)).toBe(1);
    expect(activationStrength('hidden', 'sigmoid', 0)).toBe(1);
  });
});

describe('weight encodings', () => {
  it('finds the largest absolute weight in a network', () => {
    expect(maxAbsWeight(HAND_NETWORK)).toBeCloseTo(1.5, 12);
    const empty: Network = {
      architecture: { inputSize: 2, hiddenLayers: [1], outputSize: 1 },
      activation: 'relu',
      layers: [{ weights: [[0, 0]], biases: [0] }],
    };
    expect(maxAbsWeight(empty)).toBe(0);
  });

  it('normalises weight magnitude and guards zero or invalid scales', () => {
    expect(weightMagnitude(0, 1.5)).toBe(0);
    expect(weightMagnitude(0.75, 1.5)).toBeCloseTo(0.5, 12);
    expect(weightMagnitude(-1.5, 1.5)).toBe(1);
    expect(weightMagnitude(3, 1.5)).toBe(1);
    expect(weightMagnitude(0.5, 0)).toBe(0);
    expect(weightMagnitude(Number.NaN, 1.5)).toBe(0);
  });

  it('makes line thickness grow monotonically with weight magnitude', () => {
    expect(edgeStrokeWidth(0, 1.5)).toBeCloseTo(MIN_EDGE_WIDTH, 12);
    expect(edgeStrokeWidth(1.5, 1.5)).toBeCloseTo(MAX_EDGE_WIDTH, 12);
    expect(edgeStrokeWidth(-1.5, 1.5)).toBeCloseTo(MAX_EDGE_WIDTH, 12);
    expect(edgeStrokeWidth(0.75, 1.5)).toBeCloseTo((MIN_EDGE_WIDTH + MAX_EDGE_WIDTH) / 2, 12);
    expect(edgeStrokeWidth(0.2, 1.5)).toBeLessThan(edgeStrokeWidth(0.9, 1.5));
    expect(edgeStrokeWidth(0.5, 0)).toBeCloseTo(MIN_EDGE_WIDTH, 12);
    expect(Number.isFinite(edgeStrokeWidth(0.5, 1.5))).toBe(true);
  });

  it('raises opacity with magnitude but keeps it faint for small weights', () => {
    expect(edgeOpacity(0, 1.5)).toBeCloseTo(0.1, 12);
    expect(edgeOpacity(1.5, 1.5)).toBeCloseTo(0.6, 12);
    expect(edgeOpacity(0.2, 1.5)).toBeLessThan(edgeOpacity(0.9, 1.5));
    expect(edgeOpacity(0.5, 0)).toBeCloseTo(0.1, 12);
  });

  it('separates negative weights from positive and zero weights', () => {
    expect(weightTone(-0.001)).toBe('neg');
    expect(weightTone(-2)).toBe('neg');
    expect(weightTone(0)).toBe('pos');
    expect(weightTone(0.4)).toBe('pos');
  });
});
