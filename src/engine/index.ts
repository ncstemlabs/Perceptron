/**
 * Perceptron engine.
 *
 * Pure TypeScript, with no React or DOM coupling:
 *   architecture  — layer sizes and trainable-parameter counts
 *   activations   — ReLU / Tanh / Sigmoid and their derivatives
 *   loss          — numerically stable binary cross-entropy
 *   network       — initialisation, forward pass, backpropagation, GD update
 *   trainer       — train/test split, mini-batch epochs, evaluation
 *   gradientCheck — finite-difference gradient verification
 */
export {
  ARCHITECTURE_LIMITS,
  DEFAULT_HIDDEN_LAYERS,
  architectureSignature,
  countLayerParameters,
  countTrainableParameters,
  layerParameterCounts,
  layerSizes,
} from './architecture';
export type { NetworkArchitecture } from './architecture';

export {
  ACTIVATIONS,
  DEFAULT_ACTIVATION,
  activate,
  activationDerivative,
  isActivationName,
  stableSigmoid,
} from './activations';
export type { ActivationInfo, ActivationName } from './activations';

export {
  LOSS_PROBABILITY_EPSILON,
  binaryCrossEntropy,
  binaryCrossEntropyFromLogit,
  clampProbability,
  classFromProbability,
} from './loss';

export {
  accumulateGradients,
  applyGradients,
  backwardPass,
  cloneNetwork,
  createForwardCache,
  createGradients,
  createNetwork,
  flattenParameters,
  forwardPass,
  initialisationStdDev,
  parametersAreFinite,
  predictProbability,
  unflattenParameters,
  zeroGradients,
} from './network';
export type {
  ForwardCache,
  GradientUpdateResult,
  Gradients,
  Layer,
  Network,
} from './network';

export {
  DEFAULT_TEST_FRACTION,
  evaluateNetwork,
  shuffleInPlace,
  splitTrainTest,
  trainEpoch,
} from './trainer';
export type { DataSplit, EpochMetrics, Evaluation, TrainEpochOptions } from './trainer';

export { datasetLossFromLogits, gradientCheck, numericalGradients } from './gradientCheck';
export type { GradientCheckResult } from './gradientCheck';
