/**
 * Activation functions and their derivatives.
 *
 * Hidden layers can use ReLU, Tanh, or Sigmoid. The output layer always uses
 * the sigmoid function so its value can be read as P(class = 1).
 */

export type ActivationName = 'relu' | 'tanh' | 'sigmoid';

export interface ActivationInfo {
  id: ActivationName;
  name: string;
  /** Weight initialisation paired with this activation. */
  initialisation: 'He' | 'Xavier';
  /** Short formula shown in tooltips. */
  formula: string;
}

export const ACTIVATIONS: readonly ActivationInfo[] = [
  { id: 'relu', name: 'ReLU', initialisation: 'He', formula: 'max(0, z)' },
  { id: 'tanh', name: 'Tanh', initialisation: 'Xavier', formula: 'tanh(z)' },
  { id: 'sigmoid', name: 'Sigmoid', initialisation: 'Xavier', formula: '1 / (1 + e^−z)' },
];

export const DEFAULT_ACTIVATION: ActivationName = 'relu';

export function isActivationName(value: unknown): value is ActivationName {
  return value === 'relu' || value === 'tanh' || value === 'sigmoid';
}

/**
 * Numerically stable logistic sigmoid.
 *
 * For large positive z, e^−z underflows to 0 and the result is 1. For large
 * negative z, e^z underflows to 0 and the result is 0. Neither branch
 * overflows, so σ(z) stays finite for every finite z.
 */
export function stableSigmoid(z: number): number {
  if (z >= 0) {
    return 1 / (1 + Math.exp(-z));
  }
  const exp = Math.exp(z);
  return exp / (1 + exp);
}

/** Apply a hidden-layer activation to a pre-activation value z. */
export function activate(name: ActivationName, z: number): number {
  switch (name) {
    case 'relu':
      return z > 0 ? z : 0;
    case 'tanh':
      return Math.tanh(z);
    case 'sigmoid':
      return stableSigmoid(z);
  }
}

/**
 * Derivative of an activation with respect to its pre-activation z.
 *
 * `output` is the activation value a = f(z) when it is already known; it
 * saves a second evaluation for tanh and sigmoid.
 */
export function activationDerivative(
  name: ActivationName,
  z: number,
  output: number = activate(name, z),
): number {
  switch (name) {
    case 'relu':
      return z > 0 ? 1 : 0;
    case 'tanh':
      return 1 - output * output;
    case 'sigmoid':
      return output * (1 - output);
  }
}
