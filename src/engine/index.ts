/**
 * Perceptron engine.
 *
 * Today this module owns architecture validation and parameter counting.
 * Phase 2 adds the training engine — forward pass, loss, backpropagation and
 * the optimiser — here, without any React or DOM coupling.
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
