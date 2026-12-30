import { describe, expect, it } from 'vitest';
import {
  architectureSignature,
  countLayerParameters,
  countTrainableParameters,
  layerParameterCounts,
} from './architecture';

describe('countLayerParameters', () => {
  it('counts one weight per connection plus one bias per neuron', () => {
    expect(countLayerParameters(2, 1)).toBe(3);
    expect(countLayerParameters(8, 8)).toBe(72);
  });

  it('rejects invalid layer sizes', () => {
    expect(() => countLayerParameters(0, 4)).toThrow(RangeError);
    expect(() => countLayerParameters(2, 1.5)).toThrow(RangeError);
  });
});

describe('countTrainableParameters', () => {
  it('matches the default architecture 2 → 8 → 8 → 1', () => {
    const architecture = { inputSize: 2, hiddenLayers: [8, 8], outputSize: 1 };
    expect(layerParameterCounts(architecture)).toEqual([24, 72, 9]);
    expect(countTrainableParameters(architecture)).toBe(105);
  });

  it('matches a single hidden layer example', () => {
    expect(countTrainableParameters({ inputSize: 2, hiddenLayers: [4], outputSize: 1 })).toBe(17);
  });

  it('sums the per-layer breakdown for deeper networks', () => {
    const architecture = { inputSize: 2, hiddenLayers: [4, 3, 2], outputSize: 1 };
    const counts = layerParameterCounts(architecture);
    expect(counts).toEqual([12, 15, 8, 3]);
    expect(counts.reduce((total, count) => total + count, 0)).toBe(countTrainableParameters(architecture));
  });

  it('produces a readable layer signature', () => {
    expect(architectureSignature({ inputSize: 2, hiddenLayers: [8, 8], outputSize: 1 })).toBe('2 → 8 → 8 → 1');
  });
});
