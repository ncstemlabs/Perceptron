import { describe, expect, it } from 'vitest';
import { generateDataset } from '../datasets';
import { splitTrainTest } from '../engine';
import {
  DEFAULT_COMPARE_DATA,
  DEFAULT_COMPARE_MODEL_A,
  DEFAULT_COMPARE_MODEL_B,
  createCompareSession,
  runComparison,
  type ComparePrefill,
} from '../state/comparison';
import { createInitialLabState, labReducer } from '../state/labReducer';
import { TrainingController } from '../state/trainingController';
import { toTrainingSetup } from '../state/trainingSetup';
import { EXPERIMENTS, getExperiment } from './presets';

function presetToSetup(preset: (typeof EXPERIMENTS)[number]['preset']) {
  return toTrainingSetup(labReducer(createInitialLabState(), { type: 'applyPreset', preset }));
}

describe('Experiments library', () => {
  it('lists the six studies in order with the expected titles and datasets', () => {
    expect(EXPERIMENTS.map((experiment) => experiment.index)).toEqual([
      '01',
      '02',
      '03',
      '04',
      '05',
      '06',
    ]);
    expect(EXPERIMENTS.map((experiment) => experiment.title)).toEqual([
      'Linear Classification',
      'The XOR Problem',
      'Learning Curves',
      'Activation Functions',
      'Network Complexity',
      'Overfitting',
    ]);
    expect(EXPERIMENTS.map((experiment) => experiment.preset.datasetId)).toEqual([
      'gaussians',
      'xor',
      'circles',
      'xor',
      'spiral',
      'spiral',
    ]);
    expect(getExperiment('02')?.title).toBe('The XOR Problem');
    expect(getExperiment('99')).toBeNull();
  });

  it('gives every study an objective, observation notes, reflection questions, and a valid preset', () => {
    for (const experiment of EXPERIMENTS) {
      expect(experiment.tagline.length).toBeGreaterThan(10);
      expect(experiment.objective.length).toBeGreaterThan(60);
      expect(experiment.observe.length).toBeGreaterThanOrEqual(3);
      expect(experiment.questions.length).toBeGreaterThanOrEqual(3);
      expect(experiment.variable.length).toBeGreaterThan(0);
      expect(experiment.focus.length).toBeGreaterThan(0);
      // Applying the preset really changes the Laboratory state (not ignored).
      const next = labReducer(createInitialLabState(), {
        type: 'applyPreset',
        preset: experiment.preset,
      });
      expect(next.datasetId).toBe(experiment.preset.datasetId);
      expect(next.architecture.hiddenLayers).toEqual(experiment.preset.architecture.hiddenLayers);
      expect(next.activation).toBe(experiment.preset.activation);
    }
  });

  it.each(EXPERIMENTS.map((experiment) => [experiment.index, experiment] as const))(
    'study %s trains with the real engine and reaches a strong test score',
    (_index, experiment) => {
      const setup = presetToSetup(experiment.preset);
      const data = generateDataset(setup.datasetId, {
        samples: setup.samples,
        noise: setup.noise,
        seed: setup.seed,
      });
      const split = splitTrainTest(data, { seed: setup.seed });
      const controller = new TrainingController(setup, split);
      controller.start();
      const snapshot = controller.advance(Number.POSITIVE_INFINITY);

      expect(snapshot.status).toBe('completed');
      expect(snapshot.epoch).toBe(setup.epochs);
      expect(snapshot.history).toHaveLength(setup.epochs);
      const latest = snapshot.latest;
      expect(latest).not.toBeNull();
      expect(latest!.trainAccuracy).toBeGreaterThanOrEqual(0.95);
      expect(latest!.testAccuracy).toBeGreaterThanOrEqual(0.9);
      expect(latest!.testLoss).toBeLessThan(1);
    },
  );
});

describe('Experiments comparison prefills', () => {
  const prefills = EXPERIMENTS.filter(
    (experiment): experiment is (typeof EXPERIMENTS)[number] & { compare: ComparePrefill } =>
      experiment.compare !== undefined,
  );

  it('provides comparison starting points for the activation, capacity, XOR, and overfitting studies', () => {
    expect(prefills.map((experiment) => experiment.index)).toEqual(['02', '04', '05', '06']);
    // XOR compares a model without hidden layers (a linear classifier) to a hidden-layer model.
    const xor = getExperiment('02')!.compare!;
    expect(xor.modelA.hiddenLayers).toEqual([]);
    expect(xor.modelB.hiddenLayers).toEqual([8, 8]);
    // The activation study keeps the dataset and architecture fixed and changes only the activation.
    const activation = getExperiment('04')!.compare!;
    expect(activation.modelA.hiddenLayers).toEqual(activation.modelB.hiddenLayers);
    expect(activation.modelA.activation).not.toBe(activation.modelB.activation);
    expect(activation.data).toEqual(getExperiment('04')!.compare!.data);
  });

  it.each(prefills.map((experiment) => [experiment.index, experiment] as const))(
    'study %s comparison prefill trains both models to completion with finite metrics',
    (_index, experiment) => {
      const { data, modelA, modelB } = experiment.compare;
      const session = createCompareSession(data, modelA, modelB);
      // Both models receive the same points and the same split.
      expect(session.dataset).toHaveLength(data.samples);
      expect(session.split.train.length + session.split.test.length).toBe(data.samples);
      const result = runComparison(data, modelA, modelB);
      for (const side of [result.a, result.b]) {
        expect(side.completedEpochs).toBe(side.epochs);
        expect(side.warning).toBeNull();
        expect(side.latest).not.toBeNull();
        expect(Number.isFinite(side.latest!.trainLoss)).toBe(true);
        expect(Number.isFinite(side.latest!.testLoss)).toBe(true);
        expect(side.latest!.trainAccuracy).toBeGreaterThanOrEqual(0);
        expect(side.latest!.trainAccuracy).toBeLessThanOrEqual(1);
        expect(side.latest!.testAccuracy).toBeGreaterThanOrEqual(0);
        expect(side.latest!.testAccuracy).toBeLessThanOrEqual(1);
      }
    },
  );

  it('XOR comparison shows the linear baseline failing while the hidden-layer model learns', () => {
    const { data, modelA, modelB } = getExperiment('02')!.compare!;
    const result = runComparison(data, modelA, modelB);
    expect(result.a.latest!.testAccuracy).toBeLessThanOrEqual(0.75);
    expect(result.b.latest!.testAccuracy).toBeGreaterThanOrEqual(0.9);
  });
});

describe('Model comparison defaults', () => {
  it('train both default models on the shared spiral dataset without warnings', () => {
    const result = runComparison(DEFAULT_COMPARE_DATA, DEFAULT_COMPARE_MODEL_A, DEFAULT_COMPARE_MODEL_B);
    expect(result.totalPoints).toBe(200);
    expect(result.trainPoints).toBe(160);
    expect(result.testPoints).toBe(40);
    for (const side of [result.a, result.b]) {
      expect(side.warning).toBeNull();
      expect(side.completedEpochs).toBe(300);
      expect(side.latest!.testLoss).toBeLessThan(1);
    }
  });
});
