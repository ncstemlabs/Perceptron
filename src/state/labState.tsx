import {
  createContext,
  useContext,
  useMemo,
  useReducer,
  type Dispatch,
  type ReactNode,
} from 'react';
import { ARCHITECTURE_LIMITS, DEFAULT_HIDDEN_LAYERS, type NetworkArchitecture } from '../engine';
import {
  NOISE_LIMITS,
  SAMPLE_LIMITS,
  getDatasetInfo,
  type DatasetId,
} from '../datasets';

/** Log-spaced learning-rate presets, from cautious to aggressive. */
export const LEARNING_RATE_OPTIONS = [
  0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5,
] as const;

export const DEFAULT_LEARNING_RATE_INDEX = 6;
export const DEFAULT_SEED = 4821;

export interface LabState {
  datasetId: DatasetId;
  samples: number;
  noise: number;
  seed: number;
  architecture: NetworkArchitecture;
  learningRateIndex: number;
}

export type LabAction =
  | { type: 'selectDataset'; datasetId: DatasetId }
  | { type: 'setSamples'; samples: number }
  | { type: 'setNoise'; noise: number }
  | { type: 'regenerate' }
  | { type: 'addHiddenLayer' }
  | { type: 'removeHiddenLayer'; index: number }
  | { type: 'setHiddenNeurons'; index: number; neurons: number }
  | { type: 'setLearningRateIndex'; index: number };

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

/** Deterministic seed advance that always lands on a new 4-digit seed. */
function nextSeed(previous: number): number {
  const candidate = 1000 + ((previous * 7919 + 104729) % 9000);
  return candidate === previous ? 1000 + ((candidate - 1000 + 1) % 9000) : candidate;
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

    default:
      return state;
  }
}

interface LabContextValue {
  state: LabState;
  dispatch: Dispatch<LabAction>;
}

const LabContext = createContext<LabContextValue | null>(null);

export function LabProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(labReducer, null, createInitialLabState);
  const value = useMemo(() => ({ state, dispatch }), [state]);
  return <LabContext.Provider value={value}>{children}</LabContext.Provider>;
}

export function useLab(): LabContextValue {
  const value = useContext(LabContext);
  if (!value) {
    throw new Error('useLab must be used inside <LabProvider>.');
  }
  return value;
}
