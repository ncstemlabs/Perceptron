/**
 * Values behind the network visualisation: the activation of every neuron for
 * one probe input, the pre-activations and biases shown in tooltips, and the
 * encodings that map activation size to brightness and weight size to line
 * thickness.
 */

import type { DatasetSample } from '../datasets';
import {
  classFromProbability,
  createForwardCache,
  forwardPass,
  type ActivationName,
  type Network,
} from '../engine';

export type LayerKind = 'input' | 'hidden' | 'output';

/** Forward-pass values for one input: every hidden layer plus the output. */
export interface ActivationSnapshot {
  input: number[];
  /** hidden[layer][neuron] = a for hidden layer `layer`. */
  hidden: number[][];
  /** hiddenPre[layer][neuron] = z for hidden layer `layer`. */
  hiddenPre: number[][];
  /** Output probability P(class = 1). */
  output: number;
  /** Output pre-activation (logit). */
  outputPre: number;
}

export interface SampleInspection {
  probability: number;
  predictedClass: 0 | 1;
  correct: boolean;
}

/** Forward values for one probe input, copied out of the engine's scratch buffers. */
export function computeActivationSnapshot(network: Network, input: ArrayLike<number>): ActivationSnapshot {
  const cache = createForwardCache(network);
  forwardPass(network, input, cache);
  const lastLayer = network.layers.length - 1;
  return {
    input: Array.from(input),
    hidden: network.architecture.hiddenLayers.map((_, layer) => cache.activations[layer + 1].slice()),
    hiddenPre: network.architecture.hiddenLayers.map((_, layer) => cache.preActivations[layer].slice()),
    output: cache.activations[lastLayer + 1][0],
    outputPre: cache.preActivations[lastLayer][0],
  };
}

/** Real prediction for one point, with its correctness against the true label. */
export function inspectSample(network: Network, sample: DatasetSample): SampleInspection {
  const cache = createForwardCache(network);
  forwardPass(network, [sample.x, sample.y], cache);
  const probability = cache.activations[network.layers.length][0];
  const predictedClass = classFromProbability(probability);
  return {
    probability,
    predictedClass,
    correct: predictedClass === sample.label,
  };
}

/**
 * Activation → visual strength in [0, 1]. Each layer type uses its natural
 * range so brightness stays comparable between layers:
 *   input   |x| (features live in [−1, 1])
 *   output  P(class = 1)
 *   hidden  ReLU: activation / largest activation in that layer
 *           Tanh: |a|, which already lies in [0, 1]
 *           Sigmoid: |2a − 1|, distance from the neutral 0.5 value
 */
export function activationStrength(
  kind: LayerKind,
  activation: ActivationName,
  value: number,
  layerPeak = 0,
): number {
  if (!Number.isFinite(value)) return 0;
  let strength: number;
  if (kind === 'input') {
    strength = Math.abs(value);
  } else if (kind === 'output') {
    strength = value;
  } else if (activation === 'relu') {
    strength = layerPeak > 0 ? value / layerPeak : 0;
  } else if (activation === 'tanh') {
    strength = Math.abs(value);
  } else {
    strength = Math.abs(value - 0.5) * 2;
  }
  return Math.min(1, Math.max(0, strength));
}

/** Largest absolute weight in the network (the scale for edge thickness). */
export function maxAbsWeight(network: Network): number {
  let max = 0;
  for (const layer of network.layers) {
    for (const row of layer.weights) {
      for (const weight of row) {
        const magnitude = Math.abs(weight);
        if (Number.isFinite(magnitude) && magnitude > max) {
          max = magnitude;
        }
      }
    }
  }
  return max;
}

/** |weight| relative to the network's largest |weight|, in [0, 1]. */
export function weightMagnitude(weight: number, maxAbs: number): number {
  if (!Number.isFinite(weight) || !Number.isFinite(maxAbs) || maxAbs <= 0) return 0;
  return Math.min(1, Math.abs(weight) / maxAbs);
}

/** Stroke widths in CSS pixels (edges use non-scaling strokes). */
export const MIN_EDGE_WIDTH = 0.6;
export const MAX_EDGE_WIDTH = 3.6;

/** Connection thickness grows linearly with weight magnitude. */
export function edgeStrokeWidth(weight: number, maxAbs: number): number {
  return MIN_EDGE_WIDTH + (MAX_EDGE_WIDTH - MIN_EDGE_WIDTH) * weightMagnitude(weight, maxAbs);
}

/** Opacity grows with the square root of weight magnitude so small weights stay faint. */
export function edgeOpacity(weight: number, maxAbs: number): number {
  return 0.1 + 0.5 * Math.sqrt(weightMagnitude(weight, maxAbs));
}

/** Sign of a weight: negative edges and positive (or zero) edges get different colours. */
export function weightTone(weight: number): 'pos' | 'neg' {
  return weight < 0 ? 'neg' : 'pos';
}
