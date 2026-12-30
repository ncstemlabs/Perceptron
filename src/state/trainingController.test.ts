import { describe, expect, it } from 'vitest';
import { generateDataset, type DatasetSample } from '../datasets';
import {
  cloneNetwork,
  flattenParameters,
  parametersAreFinite,
  splitTrainTest,
  type DataSplit,
} from '../engine';
import { nextSeed } from './seeds';
import { DEFAULT_WEIGHT_SEED, TrainingController, type TrainingSetup } from './trainingController';

function createSetup(overrides: Partial<TrainingSetup> = {}): TrainingSetup {
  return {
    datasetId: 'gaussians',
    samples: 160,
    noise: 0.16,
    seed: 4821,
    architecture: { inputSize: 2, hiddenLayers: [8, 8], outputSize: 1 },
    activation: 'relu',
    learningRate: 0.03,
    batchSize: 16,
    epochs: 30,
    ...overrides,
  };
}

function dataFor(setup: TrainingSetup): { data: DatasetSample[]; split: DataSplit } {
  const data = generateDataset(setup.datasetId, {
    samples: setup.samples,
    noise: setup.noise,
    seed: setup.seed,
  });
  return { data, split: splitTrainTest(data, { seed: setup.seed }) };
}

function makeController(setup: TrainingSetup = createSetup(), weightSeed?: number) {
  const { split } = dataFor(setup);
  return { controller: new TrainingController(setup, split, weightSeed), setup, split };
}

describe('TrainingController lifecycle', () => {
  it('starts idle with a target equal to the configured epochs', () => {
    const { controller } = makeController();
    const snapshot = controller.getSnapshot();
    expect(snapshot).toEqual({
      status: 'idle',
      epoch: 0,
      targetEpoch: 30,
      history: [],
      latest: null,
      weightSeed: DEFAULT_WEIGHT_SEED,
      warning: null,
    });
    expect(controller.getStatus()).toBe('idle');
    expect(flattenParameters(controller.getModel())).toHaveLength(105);
  });

  it('runs real epochs from Start to completion and records one metric per epoch', () => {
    const { controller } = makeController();
    const initialWeights = flattenParameters(controller.getModel());
    controller.start();
    expect(controller.getStatus()).toBe('training');

    const snapshot = controller.advance(Number.POSITIVE_INFINITY);
    expect(snapshot.status).toBe('completed');
    expect(snapshot.epoch).toBe(30);
    expect(snapshot.targetEpoch).toBe(30);
    expect(snapshot.history).toHaveLength(30);
    expect(snapshot.history.map((point) => point.epoch)).toEqual(
      Array.from({ length: 30 }, (_, index) => index + 1),
    );
    expect(snapshot.latest).toEqual(snapshot.history[29]);
    expect(snapshot.latest?.trainLoss).toBeGreaterThanOrEqual(0);
    expect(snapshot.latest?.trainAccuracy).toBeGreaterThanOrEqual(0);
    expect(snapshot.latest?.trainAccuracy).toBeLessThanOrEqual(1);
    expect(snapshot.latest?.testAccuracy).toBeGreaterThanOrEqual(0);
    expect(snapshot.latest?.testAccuracy).toBeLessThanOrEqual(1);
    expect(flattenParameters(controller.getModel())).not.toEqual(initialWeights);
    expect(parametersAreFinite(controller.getModel())).toBe(true);
  });

  it('pauses between epochs and resumes to the same target', () => {
    const { controller } = makeController();
    controller.start();
    const afterFive = controller.advance(Number.POSITIVE_INFINITY, 5);
    expect(afterFive.status).toBe('training');
    expect(afterFive.epoch).toBe(5);

    controller.pause();
    expect(controller.getStatus()).toBe('paused');
    const idleAdvance = controller.advance(Number.POSITIVE_INFINITY);
    expect(idleAdvance.epoch).toBe(5);
    expect(idleAdvance.status).toBe('paused');

    controller.resume();
    expect(controller.getStatus()).toBe('training');
    const finished = controller.advance(Number.POSITIVE_INFINITY);
    expect(finished.status).toBe('completed');
    expect(finished.epoch).toBe(30);
    expect(finished.history).toHaveLength(30);
    expect(finished.history.map((point) => point.epoch)).toEqual(
      Array.from({ length: 30 }, (_, index) => index + 1),
    );
  });

  it('stops within the time budget when one is set', () => {
    const { controller } = makeController();
    controller.start();
    let clock = 0;
    const snapshot = controller.advance(15, Number.POSITIVE_INFINITY, () => {
      clock += 10;
      return clock;
    });
    // Deadline = 10 + 15 = 25. Two epochs run (clock 20 < 25, then 30 ≥ 25).
    expect(snapshot.epoch).toBe(2);
    expect(snapshot.status).toBe('training');
  });

  it('trains exactly one epoch per single-step action and ignores it during a run', () => {
    const { controller } = makeController();
    controller.start();
    controller.trainOneEpoch();
    expect(controller.getEpoch()).toBe(0);
    controller.pause();
    controller.advance(Number.POSITIVE_INFINITY);
    expect(controller.getStatus()).toBe('paused');

    const { controller: stepper } = makeController();
    const first = stepper.trainOneEpoch();
    expect(first.status).toBe('paused');
    expect(first.epoch).toBe(1);
    expect(first.targetEpoch).toBe(30);
    const second = stepper.trainOneEpoch();
    expect(second.epoch).toBe(2);
    expect(second.history).toHaveLength(2);
  });

  it('completes on a single step that reaches the target and can be stepped past it', () => {
    const { controller } = makeController(createSetup({ epochs: 10 }));
    for (let step = 0; step < 10; step += 1) {
      controller.trainOneEpoch();
    }
    expect(controller.getStatus()).toBe('completed');
    expect(controller.getEpoch()).toBe(10);
    const extra = controller.trainOneEpoch();
    expect(extra.epoch).toBe(11);
    expect(extra.status).toBe('completed');
    expect(extra.history).toHaveLength(11);
  });

  it('starts again from completed and trains epochs more from the current weights', () => {
    const { controller } = makeController(createSetup({ epochs: 10 }));
    controller.start();
    controller.advance(Number.POSITIVE_INFINITY);
    expect(controller.getStatus()).toBe('completed');

    const restarted = controller.start();
    expect(restarted.status).toBe('training');
    expect(restarted.targetEpoch).toBe(20);
    const finished = controller.advance(Number.POSITIVE_INFINITY);
    expect(finished.status).toBe('completed');
    expect(finished.epoch).toBe(20);
    expect(finished.history).toHaveLength(20);
    expect(finished.history[9].epoch).toBe(10);
    expect(finished.history[10].epoch).toBe(11);
  });

  it('Reset restores the exact starting weights and clears epoch, history, and warning', () => {
    const { controller } = makeController();
    const initialWeights = flattenParameters(controller.getModel());
    controller.start();
    controller.advance(Number.POSITIVE_INFINITY, 8);
    controller.pause();
    expect(controller.getEpoch()).toBe(8);

    const snapshot = controller.reset();
    expect(snapshot.status).toBe('idle');
    expect(snapshot.epoch).toBe(0);
    expect(snapshot.targetEpoch).toBe(30);
    expect(snapshot.history).toEqual([]);
    expect(snapshot.latest).toBeNull();
    expect(snapshot.warning).toBeNull();
    expect(flattenParameters(controller.getModel())).toEqual(initialWeights);
  });

  it('Restart draws a new weight seed, new starting weights, and begins training', () => {
    const { controller } = makeController();
    const firstWeights = flattenParameters(controller.getModel());
    controller.start();
    controller.advance(Number.POSITIVE_INFINITY, 8);

    const restarted = controller.restart();
    expect(restarted.status).toBe('training');
    expect(restarted.epoch).toBe(0);
    expect(restarted.history).toEqual([]);
    expect(restarted.targetEpoch).toBe(30);
    expect(restarted.weightSeed).not.toBe(DEFAULT_WEIGHT_SEED);
    expect(restarted.weightSeed).toBeGreaterThanOrEqual(1000);
    expect(restarted.weightSeed).toBeLessThanOrEqual(9999);
    expect(flattenParameters(controller.getModel())).not.toEqual(firstWeights);
    expect(flattenParameters(controller.getModel())).toHaveLength(105);

    const finished = controller.advance(Number.POSITIVE_INFINITY);
    expect(finished.status).toBe('completed');
    expect(finished.epoch).toBe(30);
    expect(finished.history).toHaveLength(30);
  });

  it('two runs with the same seeds produce identical histories', () => {
    const { controller: first } = makeController(createSetup({ epochs: 12 }));
    const { controller: second } = makeController(createSetup({ epochs: 12 }));
    first.start();
    second.start();
    expect(first.advance(Number.POSITIVE_INFINITY).history).toEqual(
      second.advance(Number.POSITIVE_INFINITY).history,
    );

    const { controller: other } = makeController(createSetup({ epochs: 12 }), 4321);
    other.start();
    expect(other.advance(Number.POSITIVE_INFINITY).history).not.toEqual(
      first.getSnapshot().history,
    );
  });

  it('nextSeed always returns a different 4-digit seed', () => {
    let seed = DEFAULT_WEIGHT_SEED;
    for (let step = 0; step < 25; step += 1) {
      const next = nextSeed(seed);
      expect(next).not.toBe(seed);
      expect(next).toBeGreaterThanOrEqual(1000);
      expect(next).toBeLessThanOrEqual(9999);
      seed = next;
    }
  });
});

describe('TrainingController configuration sync', () => {
  it('keeps the model when only the learning rate or batch size changes', () => {
    const { controller, split } = makeController();
    const weights = flattenParameters(controller.getModel());
    const changed = controller.syncSetup(
      createSetup({ learningRate: 0.1, batchSize: 32 }),
      split,
    );
    expect(changed).toBe(false);
    expect(controller.getStatus()).toBe('idle');
    expect(flattenParameters(controller.getModel())).toEqual(weights);
    expect(controller.getSetup().learningRate).toBe(0.1);
    expect(controller.getSetup().batchSize).toBe(32);
  });

  it('updates the target while idle when the epoch budget changes', () => {
    const { controller, split } = makeController();
    const changed = controller.syncSetup(createSetup({ epochs: 60 }), split);
    expect(changed).toBe(true);
    expect(controller.getTargetEpoch()).toBe(60);
    expect(controller.getEpoch()).toBe(0);
  });

  it('adopts a new epoch budget while paused and resumes to the new target', () => {
    const { controller, split } = makeController();
    controller.start();
    controller.advance(Number.POSITIVE_INFINITY, 4);
    controller.pause();
    expect(controller.syncSetup(createSetup({ epochs: 80 }), split)).toBe(true);
    expect(controller.getTargetEpoch()).toBe(84);
    controller.resume();
    const finished = controller.advance(Number.POSITIVE_INFINITY);
    expect(finished.status).toBe('completed');
    expect(finished.epoch).toBe(84);
  });

  it('keeps the running target when the epoch budget changes mid-run or while completed', () => {
    const { controller, split } = makeController();
    controller.start();
    controller.advance(Number.POSITIVE_INFINITY, 5);
    expect(controller.syncSetup(createSetup({ epochs: 80 }), split)).toBe(false);
    expect(controller.getTargetEpoch()).toBe(30);
    const finished = controller.advance(Number.POSITIVE_INFINITY);
    expect(finished.epoch).toBe(30);
    // A finished run keeps its target; the new budget applies on the next Start.
    expect(controller.syncSetup(createSetup({ epochs: 40 }), split)).toBe(false);
    expect(controller.getTargetEpoch()).toBe(30);
    controller.start();
    expect(controller.getTargetEpoch()).toBe(70);
  });

  it('resets the model when the architecture changes', () => {
    const { controller } = makeController();
    controller.start();
    controller.advance(Number.POSITIVE_INFINITY, 6);
    controller.pause();

    const next = createSetup({
      architecture: { inputSize: 2, hiddenLayers: [4], outputSize: 1 },
    });
    const { split } = dataFor(next);
    const changed = controller.syncSetup(next, split);
    expect(changed).toBe(true);
    expect(controller.getStatus()).toBe('idle');
    expect(controller.getEpoch()).toBe(0);
    expect(controller.getSnapshot().history).toEqual([]);
    // 2→4→1 has 12 + 5 = 17 trainable parameters.
    expect(flattenParameters(controller.getModel())).toHaveLength(17);
  });

  it('resets the model when the activation or dataset changes', () => {
    const { controller } = makeController();
    controller.start();
    controller.advance(Number.POSITIVE_INFINITY, 3);
    controller.pause();

    const tanhSetup = createSetup({ activation: 'tanh' });
    const tanhData = dataFor(tanhSetup);
    expect(controller.syncSetup(tanhSetup, tanhData.split)).toBe(true);
    expect(controller.getEpoch()).toBe(0);
    expect(controller.getStatus()).toBe('idle');
    expect(controller.getModel().activation).toBe('tanh');

    const xorSetup = createSetup({ datasetId: 'xor' });
    const xorData = dataFor(xorSetup);
    expect(controller.syncSetup(xorSetup, xorData.split)).toBe(true);
    expect(controller.getEpoch()).toBe(0);
    expect(controller.getSnapshot().history).toEqual([]);
  });

  it('stops a running loop when its setup resets mid-run', () => {
    const { controller } = makeController();
    controller.start();
    controller.advance(Number.POSITIVE_INFINITY, 4);
    const next = createSetup({ activation: 'tanh' });
    const { split } = dataFor(next);
    controller.syncSetup(next, split);
    expect(controller.getStatus()).toBe('idle');
    const snapshot = controller.advance(Number.POSITIVE_INFINITY);
    expect(snapshot.epoch).toBe(0);
    expect(snapshot.status).toBe('idle');
  });

  it('real training with the default setup reaches high accuracy on Gaussians', () => {
    const setup = createSetup({ epochs: 60 });
    const { controller } = makeController(setup);
    controller.start();
    const snapshot = controller.advance(Number.POSITIVE_INFINITY);
    expect(snapshot.status).toBe('completed');
    expect(snapshot.latest?.trainAccuracy).toBeGreaterThanOrEqual(0.95);
    expect(snapshot.latest?.testAccuracy).toBeGreaterThanOrEqual(0.95);
  });

  it('guards against non-finite parameters by pausing with a warning', () => {
    const { controller } = makeController();
    controller.getModel().layers[0].weights[0][0] = Number.NaN;
    const snapshot = controller.trainOneEpoch();
    expect(snapshot.epoch).toBe(0);
    expect(snapshot.status).toBe('paused');
    expect(snapshot.warning).toMatch(/Lower the learning rate/i);
    expect(snapshot.history).toEqual([]);
    expect(cloneNetwork(controller.getModel())).toBeTruthy();
  });
});
