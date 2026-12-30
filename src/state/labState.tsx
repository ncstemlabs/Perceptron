import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useReducer,
  useRef,
  useState,
  type Dispatch,
  type ReactNode,
} from 'react';
import { generateDataset, type DatasetSample } from '../datasets';
import { DEFAULT_TEST_FRACTION, splitTrainTest, type Network } from '../engine';
import { createInitialLabState, labReducer, type LabAction, type LabState } from './labReducer';
import {
  TrainingController,
  type TrainingSnapshot,
} from './trainingController';
import { toTrainingSetup } from './trainingSetup';

export {
  BATCH_SIZE_OPTIONS,
  EPOCH_LIMITS,
  LEARNING_RATE_OPTIONS,
  createInitialLabState,
  labReducer,
} from './labReducer';
export type { LabAction, LabPreset, LabState } from './labReducer';
export type { MetricPoint, TrainingSnapshot, TrainingStatus } from './trainingController';

interface LabContextValue {
  state: LabState;
  dispatch: Dispatch<LabAction>;
}

interface TrainingContextValue {
  snapshot: TrainingSnapshot;
  trainData: DatasetSample[];
  testData: DatasetSample[];
  /** Current network. Its weights are replaced on reset and restart. */
  model: Network;
  start: () => void;
  pause: () => void;
  resume: () => void;
  trainOneEpoch: () => void;
  resetModel: () => void;
  restartWithNewWeights: () => void;
}

const LabContext = createContext<LabContextValue | null>(null);
const TrainingContext = createContext<TrainingContextValue | null>(null);

/** Frames a full run is spread over, so fast networks stay visible and pausable. */
const RUN_FRAMES = 120;

/**
 * Holds the Laboratory configuration and the training session for the whole
 * app, so choices, weights, and metrics survive moving between Laboratory,
 * Experiments, and Learn.
 */
export function LabProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(labReducer, null, createInitialLabState);

  const setup = useMemo(() => toTrainingSetup(state), [state]);
  const dataset = useMemo(
    () =>
      generateDataset(state.datasetId, {
        samples: state.samples,
        noise: state.noise,
        seed: state.seed,
      }),
    [state.datasetId, state.samples, state.noise, state.seed],
  );
  const split = useMemo(
    () => splitTrainTest(dataset, { testFraction: DEFAULT_TEST_FRACTION, seed: state.seed }),
    [dataset, state.seed],
  );

  const controllerRef = useRef<TrainingController | null>(null);
  if (controllerRef.current === null) {
    controllerRef.current = new TrainingController(setup, split);
  }
  const controller = controllerRef.current;

  const [snapshot, setSnapshot] = useState<TrainingSnapshot>(() => controller.getSnapshot());
  const frameRef = useRef<number | null>(null);

  const publish = useCallback(() => {
    setSnapshot(controller.getSnapshot());
  }, [controller]);

  // Adopt configuration changes: data or architecture changes reset the model.
  useEffect(() => {
    if (controller.syncSetup(setup, split)) {
      setSnapshot(controller.getSnapshot());
    }
  }, [controller, setup, split]);

  const kick = useCallback(() => {
    if (frameRef.current !== null || typeof requestAnimationFrame !== 'function') {
      return;
    }
    const step = () => {
      frameRef.current = null;
      if (controller.getStatus() !== 'training') {
        return;
      }
      const remaining = Math.max(1, controller.getTargetEpoch() - controller.getEpoch());
      controller.advance(12, Math.max(1, Math.ceil(remaining / RUN_FRAMES)));
      setSnapshot(controller.getSnapshot());
      if (controller.getStatus() === 'training') {
        frameRef.current = requestAnimationFrame(step);
      }
    };
    frameRef.current = requestAnimationFrame(step);
  }, [controller]);

  useEffect(
    () => () => {
      if (frameRef.current !== null) {
        cancelAnimationFrame(frameRef.current);
        frameRef.current = null;
      }
    },
    [],
  );

  const start = useCallback(() => {
    controller.start();
    publish();
    kick();
  }, [controller, kick, publish]);

  const pause = useCallback(() => {
    controller.pause();
    publish();
  }, [controller, publish]);

  const resume = useCallback(() => {
    controller.resume();
    publish();
    kick();
  }, [controller, kick, publish]);

  const trainOneEpoch = useCallback(() => {
    controller.trainOneEpoch();
    publish();
  }, [controller, publish]);

  const resetModel = useCallback(() => {
    controller.reset();
    publish();
  }, [controller, publish]);

  const restartWithNewWeights = useCallback(() => {
    controller.restart();
    publish();
    kick();
  }, [controller, kick, publish]);

  const labValue = useMemo(() => ({ state, dispatch }), [state]);
  const trainingValue = useMemo<TrainingContextValue>(
    () => ({
      snapshot,
      trainData: split.train,
      testData: split.test,
      model: controller.getModel(),
      start,
      pause,
      resume,
      trainOneEpoch,
      resetModel,
      restartWithNewWeights,
    }),
    [
      snapshot,
      split,
      controller,
      start,
      pause,
      resume,
      trainOneEpoch,
      resetModel,
      restartWithNewWeights,
    ],
  );

  return (
    <LabContext.Provider value={labValue}>
      <TrainingContext.Provider value={trainingValue}>{children}</TrainingContext.Provider>
    </LabContext.Provider>
  );
}

export function useLab(): LabContextValue {
  const value = useContext(LabContext);
  if (!value) {
    throw new Error('useLab must be used inside <LabProvider>.');
  }
  return value;
}

export function useTraining(): TrainingContextValue {
  const value = useContext(TrainingContext);
  if (!value) {
    throw new Error('useTraining must be used inside <LabProvider>.');
  }
  return value;
}
