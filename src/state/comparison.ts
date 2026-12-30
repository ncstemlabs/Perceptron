/**
 * Model comparison logic.
 *
 * Two model configurations are trained from the same generated dataset and
 * the same stratified train/test split. All values come from TrainingController
 * and the real engine; nothing here estimates or invents a metric.
 */

import { generateDataset, getDatasetInfo, type DatasetId, type DatasetSample } from '../datasets';
import {
  DEFAULT_TEST_FRACTION,
  architectureSignature,
  cloneNetwork,
  countTrainableParameters,
  isActivationName,
  splitTrainTest,
  type ActivationName,
  type DataSplit,
  type Network,
  type NetworkArchitecture,
} from '../engine';
import { BATCH_SIZE_OPTIONS, EPOCH_LIMITS, LEARNING_RATE_OPTIONS } from './labReducer';
import {
  DEFAULT_WEIGHT_SEED,
  TrainingController,
  type MetricPoint,
  type TrainingSetup,
  type TrainingSnapshot,
} from './trainingController';

/** Hidden layers allowed in a comparison model (0 = linear classifier). */
export const COMPARE_HIDDEN_LAYER_LIMITS = { min: 0, max: 4 } as const;
export const COMPARE_NEURON_LIMITS = { min: 1, max: 16 } as const;
export const COMPARE_SAMPLE_LIMITS = { min: 60, max: 400, step: 20, default: 160 } as const;
export const COMPARE_NOISE_LIMITS = { min: 0, max: 0.5, step: 0.01 } as const;
export const DEFAULT_COMPARE_SEED = 4821;
export const DEFAULT_COMPARE_WEIGHT_SEED = DEFAULT_WEIGHT_SEED;

export interface CompareDataConfig {
  datasetId: DatasetId;
  samples: number;
  noise: number;
  seed: number;
}

export interface CompareModelConfig {
  /** Hidden layer sizes in order. Empty means no hidden layer (linear model). */
  hiddenLayers: number[];
  activation: ActivationName;
  learningRateIndex: number;
  batchSizeIndex: number;
  epochs: number;
}

/** A complete starting point for the comparison page (defaults or an experiment). */
export interface ComparePrefill {
  data: CompareDataConfig;
  modelA: CompareModelConfig;
  modelB: CompareModelConfig;
  /** Index of the experiment this prefill comes from, e.g. "02". */
  source?: string;
}

export const DEFAULT_COMPARE_DATA: CompareDataConfig = {
  datasetId: 'spiral',
  samples: 200,
  noise: 0.12,
  seed: DEFAULT_COMPARE_SEED,
};

export const DEFAULT_COMPARE_MODEL_A: CompareModelConfig = {
  hiddenLayers: [4],
  activation: 'relu',
  learningRateIndex: 8,
  batchSizeIndex: 3,
  epochs: 300,
};

export const DEFAULT_COMPARE_MODEL_B: CompareModelConfig = {
  hiddenLayers: [8, 8],
  activation: 'relu',
  learningRateIndex: 8,
  batchSizeIndex: 3,
  epochs: 300,
};

export interface CompareSession {
  data: CompareDataConfig;
  modelA: CompareModelConfig;
  modelB: CompareModelConfig;
  dataset: DatasetSample[];
  split: DataSplit;
  setupA: TrainingSetup;
  setupB: TrainingSetup;
  weightSeed: number;
  controllerA: TrainingController;
  controllerB: TrainingController;
}

export interface CompareSideResult {
  config: CompareModelConfig;
  architecture: NetworkArchitecture;
  signature: string;
  parameterCount: number;
  activation: ActivationName;
  learningRate: number;
  batchSize: number;
  epochs: number;
  completedEpochs: number;
  history: MetricPoint[];
  latest: MetricPoint | null;
  weightSeed: number;
  warning: string | null;
  model: Network;
}

export interface ComparisonResult {
  data: CompareDataConfig;
  dataset: DatasetSample[];
  split: DataSplit;
  totalPoints: number;
  trainPoints: number;
  testPoints: number;
  a: CompareSideResult;
  b: CompareSideResult;
}

export type ComparisonSide = 'A' | 'B' | 'tie';

export interface ComparisonVerdict {
  testLeader: ComparisonSide;
  headline: string;
  explanation: string;
  /** Train accuracy minus test accuracy, in fraction units. */
  gapA: number;
  gapB: number;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function snapToStep(value: number, min: number, max: number, step: number, fallback: number): number {
  if (!Number.isFinite(value)) return fallback;
  const snapped = Math.round((value - min) / step) * step + min;
  return clamp(snapped, min, max);
}

export function normaliseCompareData(data: CompareDataConfig): CompareDataConfig {
  const datasetId: DatasetId = ['gaussians', 'xor', 'circles', 'spiral'].includes(data.datasetId)
    ? data.datasetId
    : 'gaussians';
  const samples = snapToStep(
    data.samples,
    COMPARE_SAMPLE_LIMITS.min,
    COMPARE_SAMPLE_LIMITS.max,
    COMPARE_SAMPLE_LIMITS.step,
    COMPARE_SAMPLE_LIMITS.default,
  );
  const noise = Number(
    snapToStep(
      data.noise,
      COMPARE_NOISE_LIMITS.min,
      COMPARE_NOISE_LIMITS.max,
      COMPARE_NOISE_LIMITS.step,
      getDatasetInfo(datasetId).defaultNoise,
    ).toFixed(2),
  );
  const seed = Number.isFinite(data.seed) ? Math.trunc(data.seed) >>> 0 : DEFAULT_COMPARE_SEED;
  return { datasetId, samples, noise, seed };
}

export function normaliseCompareModel(config: CompareModelConfig): CompareModelConfig {
  const layers = Array.isArray(config.hiddenLayers) ? config.hiddenLayers : [];
  const hiddenLayers = layers
    .slice(0, COMPARE_HIDDEN_LAYER_LIMITS.max)
    .map((units) =>
      clamp(
        Math.round(Number.isFinite(units) ? units : COMPARE_NEURON_LIMITS.min),
        COMPARE_NEURON_LIMITS.min,
        COMPARE_NEURON_LIMITS.max,
      ),
    );
  return {
    hiddenLayers,
    activation: isActivationName(config.activation) ? config.activation : 'relu',
    learningRateIndex: clamp(
      Math.round(Number.isFinite(config.learningRateIndex) ? config.learningRateIndex : 0),
      0,
      LEARNING_RATE_OPTIONS.length - 1,
    ),
    batchSizeIndex: clamp(
      Math.round(Number.isFinite(config.batchSizeIndex) ? config.batchSizeIndex : 0),
      0,
      BATCH_SIZE_OPTIONS.length - 1,
    ),
    epochs: snapToStep(
      config.epochs,
      EPOCH_LIMITS.min,
      EPOCH_LIMITS.max,
      EPOCH_LIMITS.step,
      EPOCH_LIMITS.default,
    ),
  };
}

export function compareArchitecture(config: CompareModelConfig): NetworkArchitecture {
  return { inputSize: 2, hiddenLayers: [...config.hiddenLayers], outputSize: 1 };
}

export function compareSignature(config: CompareModelConfig): string {
  return architectureSignature(compareArchitecture(config));
}

export function compareParameterCount(config: CompareModelConfig): number {
  return countTrainableParameters(compareArchitecture(config));
}

/** Convert a comparison model configuration into a TrainingSetup. */
export function toCompareSetup(data: CompareDataConfig, config: CompareModelConfig): TrainingSetup {
  const model = normaliseCompareModel(config);
  return {
    datasetId: data.datasetId,
    samples: data.samples,
    noise: data.noise,
    seed: data.seed,
    architecture: compareArchitecture(model),
    activation: model.activation,
    learningRate: LEARNING_RATE_OPTIONS[model.learningRateIndex],
    batchSize: BATCH_SIZE_OPTIONS[model.batchSizeIndex],
    epochs: model.epochs,
  };
}

/**
 * Build both controllers for one comparison. Both receive the very same
 * dataset array and the very same split object, so every training and test
 * metric is measured on identical points.
 */
export function createCompareSession(
  data: CompareDataConfig,
  modelA: CompareModelConfig,
  modelB: CompareModelConfig,
  weightSeed: number = DEFAULT_COMPARE_WEIGHT_SEED,
): CompareSession {
  const normData = normaliseCompareData(data);
  const normA = normaliseCompareModel(modelA);
  const normB = normaliseCompareModel(modelB);
  const dataset = generateDataset(normData.datasetId, {
    samples: normData.samples,
    noise: normData.noise,
    seed: normData.seed,
  });
  const split = splitTrainTest(dataset, {
    testFraction: DEFAULT_TEST_FRACTION,
    seed: normData.seed,
  });
  const setupA = toCompareSetup(normData, normA);
  const setupB = toCompareSetup(normData, normB);
  const seed = Number.isFinite(weightSeed) ? Math.trunc(weightSeed) : DEFAULT_COMPARE_WEIGHT_SEED;
  return {
    data: normData,
    modelA: normA,
    modelB: normB,
    dataset,
    split,
    setupA,
    setupB,
    weightSeed: seed,
    controllerA: new TrainingController(setupA, split, seed),
    controllerB: new TrainingController(setupB, split, seed),
  };
}

/** Snapshot a finished (or stopped) controller into a plain result record. */
export function collectCompareSide(
  session: CompareSession,
  side: 'A' | 'B',
  snapshot?: TrainingSnapshot,
): CompareSideResult {
  const controller = side === 'A' ? session.controllerA : session.controllerB;
  const config = side === 'A' ? session.modelA : session.modelB;
  const setup = side === 'A' ? session.setupA : session.setupB;
  const snap = snapshot ?? controller.getSnapshot();
  return {
    config,
    architecture: compareArchitecture(config),
    signature: compareSignature(config),
    parameterCount: compareParameterCount(config),
    activation: config.activation,
    learningRate: setup.learningRate,
    batchSize: setup.batchSize,
    epochs: config.epochs,
    completedEpochs: snap.epoch,
    history: snap.history,
    latest: snap.latest,
    weightSeed: snap.weightSeed,
    warning: snap.warning,
    model: cloneNetwork(controller.getModel()),
  };
}

export function collectComparison(
  session: CompareSession,
  snapshotA?: TrainingSnapshot,
  snapshotB?: TrainingSnapshot,
): ComparisonResult {
  return {
    data: session.data,
    dataset: session.dataset,
    split: session.split,
    totalPoints: session.dataset.length,
    trainPoints: session.split.train.length,
    testPoints: session.split.test.length,
    a: collectCompareSide(session, 'A', snapshotA),
    b: collectCompareSide(session, 'B', snapshotB),
  };
}

/**
 * Train both configurations to their epoch budget without yielding.
 * Used by tests and any caller that does not need frame-by-frame progress.
 */
export function runComparison(
  data: CompareDataConfig,
  modelA: CompareModelConfig,
  modelB: CompareModelConfig,
  weightSeed: number = DEFAULT_COMPARE_WEIGHT_SEED,
): ComparisonResult {
  const session = createCompareSession(data, modelA, modelB, weightSeed);
  session.controllerA.start();
  session.controllerB.start();
  session.controllerA.advance(Number.POSITIVE_INFINITY);
  session.controllerB.advance(Number.POSITIVE_INFINITY);
  return collectComparison(session);
}

/** Which side has the better value; ties are exact up to a small tolerance. */
export function betterSide(a: number, b: number, higherIsBetter: boolean): ComparisonSide {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return 'tie';
  const tolerance = 1e-9 * Math.max(1, Math.abs(a), Math.abs(b));
  if (Math.abs(a - b) <= tolerance) return 'tie';
  return (higherIsBetter ? a > b : a < b) ? 'A' : 'B';
}

function percent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function gapSentence(gap: number): string {
  const points = `${(Math.abs(gap) * 100).toFixed(1)} points`;
  if (gap >= 0) {
    return `training accuracy is ${points} above test accuracy`;
  }
  return `test accuracy is ${points} above training accuracy`;
}

/**
 * Turn the two final metric records into a plain-language verdict.
 * Every number in the text is read from the records passed in.
 */
export function describeComparison(a: MetricPoint, b: MetricPoint): ComparisonVerdict {
  const gapA = a.trainAccuracy - a.testAccuracy;
  const gapB = b.trainAccuracy - b.testAccuracy;
  const testLeader = betterSide(a.testAccuracy, b.testAccuracy, true);
  const trainLeader = betterSide(a.trainAccuracy, b.trainAccuracy, true);

  const headline =
    testLeader === 'tie'
      ? `Both models classify the same share of test points (${percent(a.testAccuracy)}).`
      : testLeader === 'A'
        ? `Model A classifies more test points correctly: ${percent(a.testAccuracy)} versus ${percent(b.testAccuracy)}.`
        : `Model B classifies more test points correctly: ${percent(b.testAccuracy)} versus ${percent(a.testAccuracy)}.`;

  const aFacts = `Model A: ${percent(a.trainAccuracy)} training accuracy, ${percent(a.testAccuracy)} test accuracy (${gapSentence(gapA)}).`;
  const bFacts = `Model B: ${percent(b.trainAccuracy)} training accuracy, ${percent(b.testAccuracy)} test accuracy (${gapSentence(gapB)}).`;

  let explanation: string;
  if (testLeader === 'tie' && trainLeader === 'tie') {
    explanation = `Both models reach the same training and test accuracy. ${aFacts} ${bFacts}`;
  } else if (testLeader === 'tie') {
    explanation = `Model ${trainLeader} fits the training points better, yet both models classify the same share of test points. ${aFacts} ${bFacts}`;
  } else if (trainLeader === testLeader) {
    explanation = `Model ${testLeader} leads on both training and test accuracy. ${aFacts} ${bFacts}`;
  } else {
    explanation = `Model ${trainLeader} fits the training points better, but Model ${testLeader} scores higher on the held-out test points. ${aFacts} ${bFacts} A higher training accuracy does not automatically mean a better model.`;
  }

  return { testLeader, headline, explanation, gapA, gapB };
}
