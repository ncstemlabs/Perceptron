import {
  ARCHITECTURE_LIMITS,
  DEFAULT_ACTIVATION,
  DEFAULT_HIDDEN_LAYERS,
  isActivationName,
  type ActivationName,
  type NetworkArchitecture,
} from '../engine';
import { DATASETS, NOISE_LIMITS, SAMPLE_LIMITS, getDatasetInfo, type DatasetId } from '../datasets';
import { nextSeed } from './seeds';

/** Log-spaced learning-rate presets, from cautious to aggressive. */
export const LEARNING_RATE_OPTIONS = [
  0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5,
] as const;

export const DEFAULT_LEARNING_RATE_INDEX = 6;

/** Mini-batch sizes offered in the Laboratory, from single-sample SGD to full batches. */
export const BATCH_SIZE_OPTIONS = [1, 4, 8, 16, 32, 64] as const;
export const DEFAULT_BATCH_SIZE_INDEX = 3;

/** Epoch budget for one training run. */
export const EPOCH_LIMITS = { min: 10, max: 1000, step: 10, default: 200 } as const;

export const DEFAULT_SEED = 4821;

/** A complete Laboratory configuration, used by the Experiments presets. */
export interface LabPreset {
  datasetId: DatasetId;
  samples: number;
  noise?: number;
  architecture: NetworkArchitecture;
  activation: ActivationName;
  learningRateIndex: number;
  batchSizeIndex: number;
  epochs: number;
}

export interface LabState {
  datasetId: DatasetId;
  samples: number;
  noise: number;
  seed: number;
  architecture: NetworkArchitecture;
  learningRateIndex: number;
  batchSizeIndex: number;
  epochs: number;
  activation: ActivationName;
}

export type LabAction =
  | { type: 'selectDataset'; datasetId: DatasetId }
  | { type: 'setSamples'; samples: number }
  | { type: 'setNoise'; noise: number }
  | { type: 'regenerate' }
  | { type: 'addHiddenLayer' }
  | { type: 'removeHiddenLayer'; index: number }
  | { type: 'setHiddenNeurons'; index: number; neurons: number }
  | { type: 'setLearningRateIndex'; index: number }
  | { type: 'setBatchSizeIndex'; index: number }
  | { type: 'setEpochs'; epochs: number }
  | { type: 'setActivation'; activation: ActivationName }
  | { type: 'applyPreset'; preset: LabPreset };

export function createInitialLabState(): LabState {
  return {
    datasetId: 'gaussians',
    samples: SAMPLE_LIMITS.default,
    noise: getDatasetInfo('gaussians').defaultNoise,
    seed: DEFAULT_SEED,
    architecture: {
      inputSize: 2,
      hiddenLayers: [...DEFAULT_HIDDEN_LAYERS],
      outputSize: 1,
    },
    learningRateIndex: DEFAULT_LEARNING_RATE_INDEX,
    batchSizeIndex: DEFAULT_BATCH_SIZE_INDEX,
    epochs: EPOCH_LIMITS.default,
    activation: DEFAULT_ACTIVATION,
  };
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function snapSamples(value: number): number {
  const { min, max, step } = SAMPLE_LIMITS;
  if (!Number.isFinite(value)) {
    return SAMPLE_LIMITS.default;
  }
  const snapped = Math.round((value - min) / step) * step + min;
  return clamp(snapped, min, max);
}

function snapNoise(value: number): number {
  const { min, max, step } = NOISE_LIMITS;
  if (!Number.isFinite(value)) {
    return min;
  }
  const snapped = Math.round(value / step) * step;
  return Number(clamp(snapped, min, max).toFixed(2));
}

function snapEpochs(value: number): number {
  const { min, max, step } = EPOCH_LIMITS;
  if (!Number.isFinite(value)) {
    return EPOCH_LIMITS.default;
  }
  const snapped = Math.round((value - min) / step) * step + min;
  return clamp(snapped, min, max);
}

export function labReducer(state: LabState, action: LabAction): LabState {
  switch (action.type) {
    case 'selectDataset': {
      if (action.datasetId === state.datasetId) {
        return state;
      }
      return {
        ...state,
        datasetId: action.datasetId,
        noise: getDatasetInfo(action.datasetId).defaultNoise,
      };
    }

    case 'setSamples': {
      const samples = snapSamples(action.samples);
      return samples === state.samples ? state : { ...state, samples };
    }

    case 'setNoise': {
      const noise = snapNoise(action.noise);
      return noise === state.noise ? state : { ...state, noise };
    }

    case 'regenerate': {
      return { ...state, seed: nextSeed(state.seed) };
    }

    case 'addHiddenLayer': {
      const { hiddenLayers } = state.architecture;
      if (hiddenLayers.length >= ARCHITECTURE_LIMITS.hiddenLayers.max) {
        return state;
      }
      const copyFrom = hiddenLayers[hiddenLayers.length - 1] ?? 8;
      return {
        ...state,
        architecture: { ...state.architecture, hiddenLayers: [...hiddenLayers, copyFrom] },
      };
    }

    case 'removeHiddenLayer': {
      const { hiddenLayers } = state.architecture;
      if (hiddenLayers.length <= ARCHITECTURE_LIMITS.hiddenLayers.min) {
        return state;
      }
      if (action.index < 0 || action.index >= hiddenLayers.length) {
        return state;
      }
      return {
        ...state,
        architecture: {
          ...state.architecture,
          hiddenLayers: hiddenLayers.filter((_, index) => index !== action.index),
        },
      };
    }

    case 'setHiddenNeurons': {
      const { hiddenLayers } = state.architecture;
      if (action.index < 0 || action.index >= hiddenLayers.length) {
        return state;
      }
      const { min, max } = ARCHITECTURE_LIMITS.neuronsPerLayer;
      const neurons = clamp(Math.round(action.neurons), min, max);
      if (neurons === hiddenLayers[action.index]) {
        return state;
      }
      return {
        ...state,
        architecture: {
          ...state.architecture,
          hiddenLayers: hiddenLayers.map((units, index) =>
            index === action.index ? neurons : units,
          ),
        },
      };
    }

    case 'setLearningRateIndex': {
      const index = clamp(Math.round(action.index), 0, LEARNING_RATE_OPTIONS.length - 1);
      return index === state.learningRateIndex ? state : { ...state, learningRateIndex: index };
    }

    case 'setBatchSizeIndex': {
      const index = clamp(Math.round(action.index), 0, BATCH_SIZE_OPTIONS.length - 1);
      return index === state.batchSizeIndex ? state : { ...state, batchSizeIndex: index };
    }

    case 'setEpochs': {
      const epochs = snapEpochs(action.epochs);
      return epochs === state.epochs ? state : { ...state, epochs };
    }

    case 'setActivation': {
      if (!isActivationName(action.activation) || action.activation === state.activation) {
        return state;
      }
      return { ...state, activation: action.activation };
    }

    case 'applyPreset': {
      return applyPreset(state, action.preset);
    }

    default:
      return state;
  }
}

function applyPreset(state: LabState, preset: LabPreset): LabState {
  if (!DATASETS.some((dataset) => dataset.id === preset.datasetId)) {
    return state;
  }
  if (!isActivationName(preset.activation)) {
    return state;
  }
  const { min: minLayers, max: maxLayers } = ARCHITECTURE_LIMITS.hiddenLayers;
  const { min: minNeurons, max: maxNeurons } = ARCHITECTURE_LIMITS.neuronsPerLayer;
  const hiddenLayers = preset.architecture.hiddenLayers
    .slice(0, maxLayers)
    .map((units) => clamp(Math.round(units), minNeurons, maxNeurons));
  if (hiddenLayers.length < minLayers) {
    return state;
  }
  return {
    ...state,
    datasetId: preset.datasetId,
    samples: snapSamples(preset.samples),
    noise: snapNoise(preset.noise ?? getDatasetInfo(preset.datasetId).defaultNoise),
    architecture: { inputSize: 2, hiddenLayers, outputSize: 1 },
    activation: preset.activation,
    learningRateIndex: clamp(
      Math.round(preset.learningRateIndex),
      0,
      LEARNING_RATE_OPTIONS.length - 1,
    ),
    batchSizeIndex: clamp(
      Math.round(preset.batchSizeIndex),
      0,
      BATCH_SIZE_OPTIONS.length - 1,
    ),
    epochs: snapEpochs(preset.epochs),
  };
}
