/**
 * Fully connected feed-forward network: initialisation, forward pass,
 * backpropagation and gradient-descent parameter updates.
 *
 * Every operation here is plain TypeScript and works on one network at a time,
 * so the engine has no React or DOM dependency and can be verified in tests.
 *
 * Layout of one layer:
 *   weights[j][i]  weight from input neuron i to neuron j   (fanOut × fanIn)
 *   biases[j]      bias of neuron j                         (fanOut)
 */

import { createRng, gaussian } from '../datasets/rng';
import { layerSizes, type NetworkArchitecture } from './architecture';
import {
  activate,
  activationDerivative,
  isActivationName,
  stableSigmoid,
  type ActivationName,
} from './activations';
import { cloneMatrix, cloneVector, dot, outerAdd, zeros, zerosMatrix, type Matrix, type Vector } from './linalg';

export interface Layer {
  weights: Matrix;
  biases: Vector;
}

export interface Network {
  architecture: NetworkArchitecture;
  /** Activation used by every hidden layer. The output layer always uses sigmoid. */
  activation: ActivationName;
  layers: Layer[];
}

/** Gradients of the mean loss with respect to every weight and bias. */
export interface Gradients {
  weights: Matrix[];
  biases: Vector[];
}

/** Per-neuron values kept during one forward pass so backprop can reuse them. */
export interface ForwardCache {
  /** activations[0] is the input; activations[l + 1] is the output of layer l. */
  activations: Vector[];
  /** preActivations[l] holds z = W·a_prev + b for layer l. */
  preActivations: Vector[];
}

export interface GradientUpdateResult {
  updated: number;
  skipped: number;
}

function cloneArchitecture(architecture: NetworkArchitecture): NetworkArchitecture {
  return {
    inputSize: architecture.inputSize,
    hiddenLayers: [...architecture.hiddenLayers],
    outputSize: architecture.outputSize,
  };
}

/**
 * Standard deviation for weight initialisation.
 *
 * ReLU layers use He normal initialisation, σ = √(2 / fanIn), which keeps the
 * variance of activations steady through rectified layers. Tanh and sigmoid
 * layers use Xavier (Glorot) normal initialisation, σ = √(2 / (fanIn + fanOut)).
 * The output layer is always sigmoid, so it always uses Xavier.
 */
export function initialisationStdDev(
  activation: ActivationName,
  fanIn: number,
  fanOut: number,
): number {
  if (activation === 'relu') {
    return Math.sqrt(2 / fanIn);
  }
  return Math.sqrt(2 / (fanIn + fanOut));
}

/**
 * Build a network with seeded random weights and zero biases.
 * The same (architecture, activation, seed) always gives the same weights.
 *
 * `hiddenLayers` may be empty. Such a network has a single sigmoid output
 * layer and is a linear classifier (logistic regression). The Laboratory
 * requires at least one hidden layer; the comparison tool uses a linear
 * model as a baseline for studies such as XOR.
 */
export function createNetwork(
  architecture: NetworkArchitecture,
  activation: ActivationName,
  seed: number,
): Network {
  if (!isActivationName(activation)) {
    throw new RangeError(`Unknown activation: ${String(activation)}.`);
  }
  const sizes = layerSizes(architecture);
  for (const size of sizes) {
    if (!Number.isInteger(size) || size < 1) {
      throw new RangeError(`Layer sizes must be positive integers, received ${String(size)}.`);
    }
  }

  const rng = createRng(seed);
  const layers: Layer[] = [];
  for (let index = 0; index < sizes.length - 1; index += 1) {
    const fanIn = sizes[index];
    const fanOut = sizes[index + 1];
    const isOutput = index === sizes.length - 2;
    const std = initialisationStdDev(isOutput ? 'sigmoid' : activation, fanIn, fanOut);
    // A network without hidden layers only ever uses the sigmoid output.
    const weights: Matrix = Array.from({ length: fanOut }, () =>
      Array.from({ length: fanIn }, () => gaussian(rng) * std),
    );
    layers.push({ weights, biases: zeros(fanOut) });
  }

  return { architecture: cloneArchitecture(architecture), activation, layers };
}

/** Deep copy, including every matrix and vector. */
export function cloneNetwork(network: Network): Network {
  return {
    architecture: cloneArchitecture(network.architecture),
    activation: network.activation,
    layers: network.layers.map((layer) => ({
      weights: cloneMatrix(layer.weights),
      biases: cloneVector(layer.biases),
    })),
  };
}

/** True when every weight and bias is a finite number. */
export function parametersAreFinite(network: Network): boolean {
  for (const layer of network.layers) {
    for (const row of layer.weights) {
      for (const value of row) {
        if (!Number.isFinite(value)) return false;
      }
    }
    for (const value of layer.biases) {
      if (!Number.isFinite(value)) return false;
    }
  }
  return true;
}

/** Allocate the buffers used by one forward pass. */
export function createForwardCache(network: Network): ForwardCache {
  const sizes = layerSizes(network.architecture);
  return {
    activations: sizes.map((size) => zeros(size)),
    preActivations: network.layers.map((layer) => zeros(layer.biases.length)),
  };
}

/**
 * Forward propagation for one sample.
 *
 * Hidden layers apply `network.activation`; the final layer applies the
 * stable sigmoid, so the returned vector holds P(class = 1) as its only value.
 * When `cache` is supplied it is filled with the intermediate values used by
 * backpropagation.
 */
export function forwardPass(
  network: Network,
  input: ArrayLike<number>,
  cache?: ForwardCache,
): Vector {
  const layerCount = network.layers.length;
  if (layerCount === 0) {
    throw new Error('Network has no layers.');
  }
  const inputSize = network.architecture.inputSize;
  if (input.length !== inputSize) {
    throw new RangeError(`Expected ${inputSize} input features, received ${input.length}.`);
  }

  let current: Vector;
  if (cache) {
    const slot = cache.activations[0];
    if (slot.length !== inputSize) {
      throw new RangeError('Forward cache does not match the input size.');
    }
    for (let i = 0; i < inputSize; i += 1) {
      slot[i] = input[i];
    }
    current = slot;
  } else {
    current = Array.from(input);
  }

  for (let layerIndex = 0; layerIndex < layerCount; layerIndex += 1) {
    const layer = network.layers[layerIndex];
    const outputs = layer.biases.length;
    const isOutput = layerIndex === layerCount - 1;
    const next: Vector = cache ? cache.activations[layerIndex + 1] : zeros(outputs);

    for (let j = 0; j < outputs; j += 1) {
      const row = layer.weights[j];
      const z = layer.biases[j] + dot(row, current);
      if (cache) {
        cache.preActivations[layerIndex][j] = z;
      }
      next[j] = isOutput ? stableSigmoid(z) : activate(network.activation, z);
    }
    current = next;
  }

  return current.slice();
}

/** P(class = 1) for one sample. Always within [0, 1] for finite inputs. */
export function predictProbability(network: Network, input: ArrayLike<number>): number {
  return forwardPass(network, input)[0];
}

/** Buffers for one full set of gradients, initialised to zero. */
export function createGradients(network: Network): Gradients {
  return {
    weights: network.layers.map((layer) => zerosMatrix(layer.biases.length, layer.weights[0]?.length ?? 0)),
    biases: network.layers.map((layer) => zeros(layer.biases.length)),
  };
}

export function zeroGradients(grads: Gradients): void {
  for (const matrix of grads.weights) {
    for (const row of matrix) {
      row.fill(0);
    }
  }
  for (const vector of grads.biases) {
    vector.fill(0);
  }
}

/**
 * Backpropagation for one sample: adds this sample's loss gradient to `grads`.
 *
 * With sigmoid output and binary cross-entropy, the output error is simply
 * δ = a − y. Each earlier layer receives δ_prev = (Wᵀ δ) ⊙ f′(z), and the
 * parameter gradients are ∂L/∂W = δ · a_prevᵀ and ∂L/∂b = δ.
 */
export function backwardPass(
  network: Network,
  input: ArrayLike<number>,
  target: number,
  grads: Gradients,
  cache: ForwardCache = createForwardCache(network),
): void {
  forwardPass(network, input, cache);
  const layerCount = network.layers.length;
  let delta: Vector = [cache.activations[layerCount][0] - target];

  for (let layerIndex = layerCount - 1; layerIndex >= 0; layerIndex -= 1) {
    const layer = network.layers[layerIndex];
    const previous = cache.activations[layerIndex];
    const weightGrad = grads.weights[layerIndex];
    const biasGrad = grads.biases[layerIndex];
    const outputs = layer.biases.length;

    for (let j = 0; j < outputs; j += 1) {
      biasGrad[j] += delta[j];
    }
    outerAdd(weightGrad, delta, previous);

    if (layerIndex > 0) {
      const previousDelta = zeros(previous.length);
      for (let j = 0; j < outputs; j += 1) {
        const error = delta[j];
        if (error === 0) continue;
        const row = layer.weights[j];
        for (let i = 0; i < previous.length; i += 1) {
          previousDelta[i] += row[i] * error;
        }
      }
      const zPrevious = cache.preActivations[layerIndex - 1];
      for (let i = 0; i < previous.length; i += 1) {
        previousDelta[i] *= activationDerivative(
          network.activation,
          zPrevious[i],
          previous[i],
        );
      }
      delta = previousDelta;
    }
  }
}

/** Sum the per-sample gradients of every sample in `samples` into `grads`. */
export function accumulateGradients(
  network: Network,
  samples: readonly { x: number; y: number; label: number }[],
  grads: Gradients,
  cache: ForwardCache = createForwardCache(network),
): void {
  for (const sample of samples) {
    backwardPass(network, [sample.x, sample.y], sample.label, grads, cache);
  }
}

/**
 * Gradient-descent step: w ← w − learningRate · scale · ∂L/∂w.
 *
 * `scale` is 1 / batchSize when `grads` holds summed mini-batch gradients.
 * Any update that would store NaN or ±Infinity is skipped, which keeps the
 * model finite even if a learning rate is too aggressive.
 */
export function applyGradients(
  network: Network,
  grads: Gradients,
  learningRate: number,
  scale = 1,
): GradientUpdateResult {
  let updated = 0;
  let skipped = 0;
  const validStep = Number.isFinite(learningRate) && Number.isFinite(scale);

  for (let layerIndex = 0; layerIndex < network.layers.length; layerIndex += 1) {
    const layer = network.layers[layerIndex];
    const weightGrad = grads.weights[layerIndex];
    const biasGrad = grads.biases[layerIndex];
    for (let j = 0; j < layer.biases.length; j += 1) {
      const row = layer.weights[j];
      const gradRow = weightGrad[j];
      for (let i = 0; i < row.length; i += 1) {
        const candidate = validStep ? row[i] - learningRate * scale * gradRow[i] : Number.NaN;
        if (Number.isFinite(candidate)) {
          row[i] = candidate;
          updated += 1;
        } else {
          skipped += 1;
        }
      }
      const biasCandidate = validStep
        ? layer.biases[j] - learningRate * scale * biasGrad[j]
        : Number.NaN;
      if (Number.isFinite(biasCandidate)) {
        layer.biases[j] = biasCandidate;
        updated += 1;
      } else {
        skipped += 1;
      }
    }
  }

  return { updated, skipped };
}

/** Flatten all weights and biases into one vector, layer by layer. */
export function flattenParameters(network: Network): Vector {
  const flat: Vector = [];
  for (const layer of network.layers) {
    for (let j = 0; j < layer.biases.length; j += 1) {
      const row = layer.weights[j];
      for (let i = 0; i < row.length; i += 1) {
        flat.push(row[i]);
      }
    }
    for (let j = 0; j < layer.biases.length; j += 1) {
      flat.push(layer.biases[j]);
    }
  }
  return flat;
}

/** Write a flat parameter vector back into a network (inverse of flattenParameters). */
export function unflattenParameters(network: Network, values: ArrayLike<number>): void {
  let index = 0;
  for (const layer of network.layers) {
    for (let j = 0; j < layer.biases.length; j += 1) {
      const row = layer.weights[j];
      for (let i = 0; i < row.length; i += 1) {
        row[i] = values[index];
        index += 1;
      }
    }
    for (let j = 0; j < layer.biases.length; j += 1) {
      layer.biases[j] = values[index];
      index += 1;
    }
  }
  if (index !== values.length) {
    throw new RangeError(`Expected ${index} parameter values, received ${values.length}.`);
  }
}
