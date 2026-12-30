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
  type SetStateAction,
} from 'react';
import { generateDataset, type DatasetSample } from '../datasets';
import { DEFAULT_TEST_FRACTION, splitTrainTest, type Network } from '../engine';
import {
  createInitialLabState,
  labReducer,
  type LabAction,
  type LabPreset,
  type LabState,
} from './labReducer';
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

/** One plotted dataset point, tagged with its train/test split and position. */
export interface PlotPoint {
  sample: DatasetSample;
  split: 'train' | 'test';
  /** 1-based position within its split. */
  index: number;
  /** Stable identifier within the current dataset: `train-3`, `test-1`, … */
  key: string;
}

interface LabContextValue {
  state: LabState;
  dispatch: Dispatch<LabAction>;
  /**
   * Apply an experiment preset. With `{ start: true }`, training begins from
   * fresh initial weights as soon as the controller adopts the new setup, so
   * an experiment can go straight from the library to a real training run.
   */
  loadPreset: (preset: LabPreset, options?: { start?: boolean }) => void;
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

interface PlotContextValue {
  /** Every generated point with its split; stable while the dataset is unchanged. */
  points: PlotPoint[];
  /** First test point: the network probe when nothing is hovered or pinned. */
  defaultProbe: PlotPoint | null;
}

interface ProbeContextValue {
  /** Hovered point, else pinned point, else the default test point. */
  probe: PlotPoint | null;
  pinnedProbe: PlotPoint | null;
  hoverProbe: PlotPoint | null;
  setHoverProbe: Dispatch<SetStateAction<PlotPoint | null>>;
  setPinnedProbe: Dispatch<SetStateAction<PlotPoint | null>>;
}

const LabContext = createContext<LabContextValue | null>(null);
const TrainingContext = createContext<TrainingContextValue | null>(null);
const PlotContext = createContext<PlotContextValue | null>(null);
const ProbeContext = createContext<ProbeContextValue | null>(null);

/** Frames a full run is spread over, so fast networks stay visible and pausable. */
const RUN_FRAMES = 120;

/**
 * Holds the Laboratory configuration, training session, plot points, and
 * point probe for the whole app, so choices, weights, and metrics survive
 * moving between Laboratory, Experiments, and Learn.
 *
 * Contexts are split so presentational concerns stay cheap: hovering a point
 * only updates ProbeContext, plot points stay stable through training, and
 * training snapshots only re-render panels that show metrics.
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

  const pendingStartRef = useRef(false);
  const loadPreset = useCallback((preset: LabPreset, options?: { start?: boolean }) => {
    pendingStartRef.current = options?.start === true;
    dispatch({ type: 'applyPreset', preset });
  }, []);

  // Adopt configuration changes: data or architecture changes reset the model.
  // An experiment that asked to start begins after the new setup is adopted.
  useEffect(() => {
    const changed = controller.syncSetup(setup, split);
    if (pendingStartRef.current) {
      pendingStartRef.current = false;
      // Start from fresh initial weights even when the preset matches the
      // current configuration, so an earlier run cannot leak into the study.
      controller.reset();
      controller.start();
      setSnapshot(controller.getSnapshot());
      kick();
      return;
    }
    if (changed) {
      setSnapshot(controller.getSnapshot());
    }
  }, [controller, setup, split, kick]);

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

  // Plot points: training points first, then test points, all real split members.
  const points = useMemo<PlotPoint[]>(() => {
    const list: PlotPoint[] = [];
    split.train.forEach((sample, position) => {
      list.push({ sample, split: 'train', index: position + 1, key: `train-${position + 1}` });
    });
    split.test.forEach((sample, position) => {
      list.push({ sample, split: 'test', index: position + 1, key: `test-${position + 1}` });
    });
    return list;
  }, [split]);

  const defaultProbe = useMemo(
    () => points.find((point) => point.split === 'test') ?? points[0] ?? null,
    [points],
  );

  const [pinnedProbe, setPinnedProbe] = useState<PlotPoint | null>(null);
  const [hoverProbe, setHoverProbe] = useState<PlotPoint | null>(null);

  // A new dataset invalidates both hover and pin.
  useEffect(() => {
    setPinnedProbe(null);
    setHoverProbe(null);
  }, [points]);

  const labValue = useMemo(() => ({ state, dispatch, loadPreset }), [state, loadPreset]);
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
  const plotValue = useMemo<PlotContextValue>(
    () => ({ points, defaultProbe }),
    [points, defaultProbe],
  );

  // Ignore a hover or pin left over from the previous dataset for one render.
  const validPinned = pinnedProbe && points.includes(pinnedProbe) ? pinnedProbe : null;
  const validHover = hoverProbe && points.includes(hoverProbe) ? hoverProbe : null;
  const probe = validHover ?? validPinned ?? defaultProbe;
  const probeValue = useMemo<ProbeContextValue>(
    () => ({
      probe,
      pinnedProbe: validPinned,
      hoverProbe: validHover,
      setHoverProbe,
      setPinnedProbe,
    }),
    [probe, validPinned, validHover],
  );

  return (
    <LabContext.Provider value={labValue}>
      <TrainingContext.Provider value={trainingValue}>
        <PlotContext.Provider value={plotValue}>
          <ProbeContext.Provider value={probeValue}>{children}</ProbeContext.Provider>
        </PlotContext.Provider>
      </TrainingContext.Provider>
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

export function usePlot(): PlotContextValue {
  const value = useContext(PlotContext);
  if (!value) {
    throw new Error('usePlot must be used inside <LabProvider>.');
  }
  return value;
}

export function useProbe(): ProbeContextValue {
  const value = useContext(ProbeContext);
  if (!value) {
    throw new Error('useProbe must be used inside <LabProvider>.');
  }
  return value;
}
