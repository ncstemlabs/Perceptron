import { BATCH_SIZE_OPTIONS, LEARNING_RATE_OPTIONS, type LabState } from './labReducer';
import type { TrainingSetup } from './trainingController';

/** Convert Laboratory configuration into the values the training engine reads. */
export function toTrainingSetup(state: LabState): TrainingSetup {
  return {
    datasetId: state.datasetId,
    samples: state.samples,
    noise: state.noise,
    seed: state.seed,
    architecture: state.architecture,
    activation: state.activation,
    learningRate: LEARNING_RATE_OPTIONS[state.learningRateIndex],
    batchSize: BATCH_SIZE_OPTIONS[state.batchSizeIndex],
    epochs: state.epochs,
  };
}
