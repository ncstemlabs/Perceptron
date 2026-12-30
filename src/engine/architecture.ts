/**
 * Architecture maths for a fully connected feed-forward network.
 *
 * This module is pure TypeScript with no React or DOM dependencies so it can
 * be tested on its own. The training engine lives beside it in this folder;
 * the visualisation maths lives in src/visualization behind the same rule.
 */

export interface NetworkArchitecture {
  /** Number of input features (2 for every 2D dataset). */
  inputSize: number;
  /**
   * Neuron count for each hidden layer, in order. Empty means no hidden
   * layer: a linear classifier (used by the model comparison tool).
   */
  hiddenLayers: number[];
  /** Number of output neurons (1 for binary classification). */
  outputSize: number;
}

export const ARCHITECTURE_LIMITS = {
  hiddenLayers: { min: 1, max: 4 },
  neuronsPerLayer: { min: 1, max: 16 },
} as const;

export const DEFAULT_HIDDEN_LAYERS: readonly number[] = [8, 8];

function assertLayerSize(value: number, role: string): void {
  if (!Number.isInteger(value) || value < 1) {
    throw new RangeError(`${role} must be a positive integer, received ${String(value)}.`);
  }
}

/**
 * Trainable parameters for one fully connected transition:
 * one weight per connection (n_in × n_out) plus one bias per neuron (n_out).
 */
export function countLayerParameters(inputs: number, outputs: number): number {
  assertLayerSize(inputs, 'Input size');
  assertLayerSize(outputs, 'Output size');
  return inputs * outputs + outputs;
}

/** Ordered layer sizes from input to output, e.g. [2, 8, 8, 1]. */
export function layerSizes(architecture: NetworkArchitecture): number[] {
  return [architecture.inputSize, ...architecture.hiddenLayers, architecture.outputSize];
}

/** Trainable parameters for every layer transition, in order. */
export function layerParameterCounts(architecture: NetworkArchitecture): number[] {
  const sizes = layerSizes(architecture);
  const counts: number[] = [];
  for (let index = 1; index < sizes.length; index += 1) {
    counts.push(countLayerParameters(sizes[index - 1], sizes[index]));
  }
  return counts;
}

/** Total number of weights and biases in the network. */
export function countTrainableParameters(architecture: NetworkArchitecture): number {
  return layerParameterCounts(architecture).reduce((total, count) => total + count, 0);
}

/** Compact, human-readable layer sequence such as "2 → 8 → 8 → 1". */
export function architectureSignature(architecture: NetworkArchitecture): string {
  return layerSizes(architecture).join(' → ');
}
