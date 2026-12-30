import { describe, expect, it } from 'vitest';
import {
  BATCH_SIZE_OPTIONS,
  EPOCH_LIMITS,
  LEARNING_RATE_OPTIONS,
  createInitialLabState,
  labReducer,
  type LabPreset,
  type LabState,
} from './labReducer';

describe('labReducer', () => {
  it('starts with the documented defaults', () => {
    const state = createInitialLabState();
    expect(state.datasetId).toBe('gaussians');
    expect(state.samples).toBe(160);
    expect(state.noise).toBe(0.16);
    expect(state.seed).toBe(4821);
    expect(state.architecture).toEqual({ inputSize: 2, hiddenLayers: [8, 8], outputSize: 1 });
    expect(LEARNING_RATE_OPTIONS[state.learningRateIndex]).toBe(0.03);
    expect(BATCH_SIZE_OPTIONS[state.batchSizeIndex]).toBe(16);
    expect(state.epochs).toBe(200);
    expect(state.activation).toBe('relu');
  });

  it('selects a dataset and adopts its default noise', () => {
    const start = createInitialLabState();
    const next = labReducer(start, { type: 'selectDataset', datasetId: 'spiral' });
    expect(next.datasetId).toBe('spiral');
    expect(next.noise).toBe(0.12);
    expect(labReducer(next, { type: 'selectDataset', datasetId: 'spiral' })).toBe(next);
  });

  it('snaps sample counts to the slider range and step', () => {
    const start = createInitialLabState();
    const set = (samples: number) => labReducer(start, { type: 'setSamples', samples }).samples;
    expect(set(215)).toBe(220);
    expect(set(5)).toBe(60);
    expect(set(9999)).toBe(400);
    expect(set(Number.NaN)).toBe(160);
  });

  it('rounds noise to the slider step and clamps it to [0, 0.5]', () => {
    const start = createInitialLabState();
    const set = (noise: number) => labReducer(start, { type: 'setNoise', noise }).noise;
    expect(set(0.234)).toBe(0.23);
    expect(set(-1)).toBe(0);
    expect(set(2)).toBe(0.5);
  });

  it('advances to a new 4-digit seed on every regenerate', () => {
    const start = createInitialLabState();
    const first = labReducer(start, { type: 'regenerate' });
    const second = labReducer(first, { type: 'regenerate' });
    expect(first.seed).not.toBe(start.seed);
    expect(first.seed).toBeGreaterThanOrEqual(1000);
    expect(first.seed).toBeLessThanOrEqual(9999);
    expect(second.seed).not.toBe(first.seed);
  });

  it('adds hidden layers up to the limit and removes them down to one', () => {
    let state: LabState = createInitialLabState();
    state = labReducer(state, { type: 'addHiddenLayer' });
    state = labReducer(state, { type: 'addHiddenLayer' });
    expect(state.architecture.hiddenLayers).toEqual([8, 8, 8, 8]);
    expect(labReducer(state, { type: 'addHiddenLayer' })).toBe(state);

    state = labReducer(state, { type: 'removeHiddenLayer', index: 1 });
    expect(state.architecture.hiddenLayers).toEqual([8, 8, 8]);
    state = labReducer(state, { type: 'removeHiddenLayer', index: 0 });
    state = labReducer(state, { type: 'removeHiddenLayer', index: 0 });
    expect(state.architecture.hiddenLayers).toEqual([8]);
    expect(labReducer(state, { type: 'removeHiddenLayer', index: 0 })).toBe(state);
    expect(labReducer(state, { type: 'removeHiddenLayer', index: 7 })).toBe(state);
  });

  it('clamps neuron counts between 1 and 16 and ignores unknown layers', () => {
    const start = createInitialLabState();
    const hidden = (neurons: number, index = 0) =>
      labReducer(start, { type: 'setHiddenNeurons', neurons, index }).architecture.hiddenLayers;
    expect(hidden(0)).toEqual([1, 8]);
    expect(hidden(99)).toEqual([16, 8]);
    expect(labReducer(start, { type: 'setHiddenNeurons', index: 9, neurons: 4 })).toBe(start);
    expect(labReducer(start, { type: 'setHiddenNeurons', index: 1, neurons: 8 })).toBe(start);
  });

  it('clamps the learning-rate index', () => {
    const start = createInitialLabState();
    expect(labReducer(start, { type: 'setLearningRateIndex', index: 100 }).learningRateIndex).toBe(
      LEARNING_RATE_OPTIONS.length - 1,
    );
    expect(labReducer(start, { type: 'setLearningRateIndex', index: -3 }).learningRateIndex).toBe(0);
  });

  it('clamps the batch-size index', () => {
    const start = createInitialLabState();
    expect(labReducer(start, { type: 'setBatchSizeIndex', index: 99 }).batchSizeIndex).toBe(
      BATCH_SIZE_OPTIONS.length - 1,
    );
    expect(labReducer(start, { type: 'setBatchSizeIndex', index: -2 }).batchSizeIndex).toBe(0);
    expect(labReducer(start, { type: 'setBatchSizeIndex', index: 1 }).batchSizeIndex).toBe(1);
    expect(labReducer(start, { type: 'setBatchSizeIndex', index: 3 })).toBe(start);
  });

  it('snaps and clamps epochs to the supported range', () => {
    const start = createInitialLabState();
    const set = (epochs: number) => labReducer(start, { type: 'setEpochs', epochs }).epochs;
    expect(set(254)).toBe(250);
    expect(set(5)).toBe(EPOCH_LIMITS.min);
    expect(set(99999)).toBe(EPOCH_LIMITS.max);
    expect(set(Number.NaN)).toBe(EPOCH_LIMITS.default);
    expect(labReducer(start, { type: 'setEpochs', epochs: 500 }).epochs).toBe(500);
    expect(labReducer(start, { type: 'setEpochs', epochs: 200 })).toBe(start);
  });

  it('accepts only the three supported hidden activations', () => {
    const start = createInitialLabState();
    const tanh = labReducer(start, { type: 'setActivation', activation: 'tanh' });
    expect(tanh.activation).toBe('tanh');
    expect(labReducer(tanh, { type: 'setActivation', activation: 'sigmoid' }).activation).toBe(
      'sigmoid',
    );
    expect(labReducer(start, { type: 'setActivation', activation: 'relu' })).toBe(start);
    expect(
      labReducer(start, { type: 'setActivation', activation: 'gelu' as unknown as 'relu' }),
    ).toBe(start);
  });

  it('applies an experiment preset and normalises its values', () => {
    const start = createInitialLabState();
    const preset: LabPreset = {
      datasetId: 'xor',
      samples: 123,
      noise: 0.333,
      architecture: { inputSize: 2, hiddenLayers: [8, 4], outputSize: 1 },
      activation: 'tanh',
      learningRateIndex: 8,
      batchSizeIndex: 2,
      epochs: 300,
    };
    const next = labReducer(start, { type: 'applyPreset', preset });
    expect(next.datasetId).toBe('xor');
    expect(next.samples).toBe(120);
    expect(next.noise).toBe(0.33);
    expect(next.architecture).toEqual({ inputSize: 2, hiddenLayers: [8, 4], outputSize: 1 });
    expect(next.activation).toBe('tanh');
    expect(LEARNING_RATE_OPTIONS[next.learningRateIndex]).toBe(0.1);
    expect(BATCH_SIZE_OPTIONS[next.batchSizeIndex]).toBe(8);
    expect(next.epochs).toBe(300);
    expect(next.seed).toBe(start.seed);
  });

  it('ignores presets with an unknown dataset, activation, or no hidden layer', () => {
    const start = createInitialLabState();
    const base: LabPreset = {
      datasetId: 'gaussians',
      samples: 160,
      architecture: { inputSize: 2, hiddenLayers: [8], outputSize: 1 },
      activation: 'relu',
      learningRateIndex: 6,
      batchSizeIndex: 3,
      epochs: 200,
    };
    expect(
      labReducer(start, { type: 'applyPreset', preset: { ...base, datasetId: 'moons' as never } }),
    ).toBe(start);
    expect(
      labReducer(start, { type: 'applyPreset', preset: { ...base, activation: 'gelu' as never } }),
    ).toBe(start);
    expect(
      labReducer(start, {
        type: 'applyPreset',
        preset: { ...base, architecture: { inputSize: 2, hiddenLayers: [], outputSize: 1 } },
      }),
    ).toBe(start);
  });
});
