import { describe, expect, it } from 'vitest';
import {
  ACTIVATIONS,
  activate,
  activationDerivative,
  binaryCrossEntropy,
  binaryCrossEntropyFromLogit,
  clampProbability,
  classFromProbability,
  stableSigmoid,
} from './index';
import { dot, zerosMatrix } from './linalg';

/** Central finite-difference derivative of a scalar function. */
function numericDerivative(fn: (x: number) => number, x: number, h = 1e-6): number {
  return (fn(x + h) - fn(x - h)) / (2 * h);
}

describe('stable sigmoid', () => {
  it('is exactly 0.5 at zero and matches the textbook formula near zero', () => {
    expect(stableSigmoid(0)).toBe(0.5);
    for (const z of [-20, -5, -1, 0.25, 2, 7, 20]) {
      expect(stableSigmoid(z)).toBeCloseTo(1 / (1 + Math.exp(-z)), 12);
    }
  });

  it('does not overflow for extreme inputs', () => {
    expect(stableSigmoid(1000)).toBe(1);
    expect(stableSigmoid(-1000)).toBe(0);
    expect(stableSigmoid(1e6)).toBe(1);
    expect(stableSigmoid(-1e6)).toBe(0);
    for (const z of [-1e6, -800, -50, 0, 50, 800, 1e6]) {
      const value = stableSigmoid(z);
      expect(Number.isFinite(value)).toBe(true);
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThanOrEqual(1);
    }
  });

  it('stays strictly between 0 and 1 for moderate inputs and is monotonic', () => {
    let previous = 0;
    for (let z = -25; z <= 25; z += 0.25) {
      const value = stableSigmoid(z);
      expect(value).toBeGreaterThan(0);
      expect(value).toBeLessThan(1);
      expect(value).toBeGreaterThanOrEqual(previous);
      previous = value;
    }
  });
});

describe('activation functions', () => {
  it('lists ReLU, Tanh, and Sigmoid with their initialisation pairings', () => {
    expect(ACTIVATIONS.map((item) => item.id)).toEqual(['relu', 'tanh', 'sigmoid']);
    expect(ACTIVATIONS.find((item) => item.id === 'relu')?.initialisation).toBe('He');
    expect(ACTIVATIONS.find((item) => item.id === 'tanh')?.initialisation).toBe('Xavier');
    expect(ACTIVATIONS.find((item) => item.id === 'sigmoid')?.initialisation).toBe('Xavier');
  });

  it('computes ReLU and its derivative', () => {
    expect(activate('relu', -3)).toBe(0);
    expect(activate('relu', 0)).toBe(0);
    expect(activate('relu', 2.5)).toBe(2.5);
    expect(activationDerivative('relu', 2.5)).toBe(1);
    expect(activationDerivative('relu', -0.01)).toBe(0);
    expect(activationDerivative('relu', 0)).toBe(0);
  });

  it('computes Tanh and Sigmoid outputs and derivatives', () => {
    expect(activate('tanh', 0.4)).toBeCloseTo(Math.tanh(0.4), 12);
    expect(activate('sigmoid', 0.4)).toBe(stableSigmoid(0.4));
    expect(activationDerivative('tanh', 0.4)).toBeCloseTo(1 - Math.tanh(0.4) ** 2, 12);
    expect(activationDerivative('sigmoid', 0.4)).toBeCloseTo(
      stableSigmoid(0.4) * (1 - stableSigmoid(0.4)),
      12,
    );
  });

  it.each(['relu', 'tanh', 'sigmoid'] as const)(
    '%s derivatives match finite differences',
    (name) => {
      const probePoints = name === 'relu' ? [-2.5, -0.4, 0.4, 1.3, 3.1] : [-3, -1, -0.25, 0.6, 2.2];
      for (const z of probePoints) {
        const analytical = activationDerivative(name, z);
        const numerical = numericDerivative((x) => activate(name, x), z);
        expect(analytical).toBeCloseTo(numerical, 5);
      }
    },
  );

  it('uses the supplied activation output for the derivative when given', () => {
    const z = 0.9;
    const a = activate('tanh', z);
    expect(activationDerivative('tanh', z, a)).toBeCloseTo(1 - a * a, 12);
  });
});

describe('binary cross-entropy loss', () => {
  it('equals ln 2 for a 0.5 prediction, from probability or logit', () => {
    expect(binaryCrossEntropy(0.5, 0)).toBeCloseTo(Math.LN2, 12);
    expect(binaryCrossEntropy(0.5, 1)).toBeCloseTo(Math.LN2, 12);
    expect(binaryCrossEntropyFromLogit(0, 0)).toBeCloseTo(Math.LN2, 12);
    expect(binaryCrossEntropyFromLogit(0, 1)).toBeCloseTo(Math.LN2, 12);
  });

  it('agrees with the probability form across a range of logits', () => {
    for (let z = -12; z <= 12; z += 0.75) {
      const p = stableSigmoid(z);
      for (const y of [0, 1]) {
        expect(binaryCrossEntropyFromLogit(z, y)).toBeCloseTo(binaryCrossEntropy(p, y), 9);
      }
    }
  });

  it('decreases as the prediction for the true class improves', () => {
    const confidentRight = binaryCrossEntropyFromLogit(4, 1);
    const unsure = binaryCrossEntropyFromLogit(0, 1);
    const confidentWrong = binaryCrossEntropyFromLogit(-4, 1);
    expect(confidentRight).toBeLessThan(unsure);
    expect(unsure).toBeLessThan(confidentWrong);
    expect(binaryCrossEntropyFromLogit(4, 1)).toBeCloseTo(binaryCrossEntropyFromLogit(-4, 0), 12);
  });

  it('stays finite for extreme logits on both sides', () => {
    for (const z of [-1e6, -1000, -100, 100, 1000, 1e6]) {
      for (const y of [0, 1]) {
        expect(Number.isFinite(binaryCrossEntropyFromLogit(z, y))).toBe(true);
        expect(binaryCrossEntropyFromLogit(z, y)).toBeGreaterThanOrEqual(0);
      }
    }
    expect(binaryCrossEntropyFromLogit(1000, 1)).toBe(0);
    expect(binaryCrossEntropyFromLogit(-1000, 0)).toBe(0);
    expect(binaryCrossEntropyFromLogit(1000, 0)).toBe(1000);
    expect(binaryCrossEntropyFromLogit(-1000, 1)).toBe(1000);
  });

  it('clamps probabilities away from 0 and 1 before taking logarithms', () => {
    expect(clampProbability(0)).toBeGreaterThan(0);
    expect(clampProbability(1)).toBeLessThan(1);
    expect(Number.isFinite(binaryCrossEntropy(0, 1))).toBe(true);
    expect(Number.isFinite(binaryCrossEntropy(1, 0))).toBe(true);
    expect(binaryCrossEntropy(0, 1)).toBeGreaterThan(20);
  });

  it('predicts class 1 at probability 0.5 and above', () => {
    expect(classFromProbability(0.5)).toBe(1);
    expect(classFromProbability(0.5001)).toBe(1);
    expect(classFromProbability(0.4999)).toBe(0);
    expect(classFromProbability(0)).toBe(0);
  });
});

describe('vector and matrix helpers', () => {
  it('allocates zero matrices with independent rows', () => {
    const matrix = zerosMatrix(2, 3);
    matrix[0][1] = 5;
    expect(matrix).toEqual([
      [0, 5, 0],
      [0, 0, 0],
    ]);
  });

  it('computes dot products', () => {
    expect(dot([1, 2, 3], [4, -5, 6])).toBe(12);
    expect(dot([], [])).toBe(0);
  });
});
