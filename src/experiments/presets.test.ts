import { describe, expect, it } from 'vitest';
import { generateDataset } from '../datasets';
import { splitTrainTest } from '../engine';
import { createInitialLabState, labReducer } from '../state/labReducer';
import { TrainingController } from '../state/trainingController';
import { toTrainingSetup } from '../state/trainingSetup';
import { EXPERIMENTS } from './presets';

function presetToSetup(preset: (typeof EXPERIMENTS)[number]['preset']) {
  return toTrainingSetup(labReducer(createInitialLabState(), { type: 'applyPreset', preset }));
}

describe('Experiments presets', () => {
  it('lists four studies with the expected datasets', () => {
    expect(EXPERIMENTS.map((experiment) => experiment.preset.datasetId)).toEqual([
      'gaussians',
      'xor',
      'circles',
      'spiral',
    ]);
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
