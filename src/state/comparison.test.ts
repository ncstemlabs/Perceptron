import { describe, expect, it } from 'vitest';
import { generateDataset } from '../datasets';
import { DEFAULT_TEST_FRACTION, evaluateNetwork, splitTrainTest } from '../engine';
import {
  betterSide,
  collectComparison,
  compareArchitecture,
  compareParameterCount,
  compareSignature,
  createCompareSession,
  describeComparison,
  normaliseCompareData,
  normaliseCompareModel,
  runComparison,
  type CompareDataConfig,
  type CompareModelConfig,
} from './comparison';
import { LEARNING_RATE_OPTIONS } from './labReducer';

const XOR_DATA: CompareDataConfig = { datasetId: 'xor', samples: 160, noise: 0.16, seed: 4821 };

const LINEAR_XOR: CompareModelConfig = {
  hiddenLayers: [],
  activation: 'relu',
  learningRateIndex: 7,
  batchSizeIndex: 3,
  epochs: 300,
};

const HIDDEN_XOR: CompareModelConfig = {
  hiddenLayers: [8, 8],
  activation: 'relu',
  learningRateIndex: 7,
  batchSizeIndex: 3,
  epochs: 300,
};

describe('comparison configuration', () => {
  it('normalises data and model values to the supported ranges', () => {
    const data = normaliseCompareData({ datasetId: 'xor', samples: 123, noise: 0.333, seed: 77 });
    expect(data).toEqual({ datasetId: 'xor', samples: 120, noise: 0.33, seed: 77 });
    expect(normaliseCompareData({ ...data, samples: 9999, noise: -2 }).samples).toBe(400);
    expect(normaliseCompareData({ ...data, noise: 9 }).noise).toBe(0.5);
    expect(normaliseCompareData({ ...data, datasetId: 'moons' as never }).datasetId).toBe('gaussians');

    const model = normaliseCompareModel({
      hiddenLayers: [0, 99, 5, 5, 5, 5],
      activation: 'gelu' as never,
      learningRateIndex: 99,
      batchSizeIndex: -4,
      epochs: 254,
    });
    expect(model.hiddenLayers).toEqual([1, 16, 5, 5]);
    expect(model.activation).toBe('relu');
    expect(model.learningRateIndex).toBe(LEARNING_RATE_OPTIONS.length - 1);
    expect(model.batchSizeIndex).toBe(0);
    expect(model.epochs).toBe(250);
  });

  it('describes a zero-hidden-layer model as a linear 2 → 1 network with 3 parameters', () => {
    expect(compareSignature(LINEAR_XOR)).toBe('2 → 1');
    expect(compareParameterCount(LINEAR_XOR)).toBe(3);
    expect(compareArchitecture(LINEAR_XOR)).toEqual({
      inputSize: 2,
      hiddenLayers: [],
      outputSize: 1,
    });
    expect(compareSignature(HIDDEN_XOR)).toBe('2 → 8 → 8 → 1');
    expect(compareParameterCount(HIDDEN_XOR)).toBe(105);
  });
});

describe('comparison training', () => {
  it('gives both models the same dataset and the same train/test split', () => {
    const session = createCompareSession(XOR_DATA, LINEAR_XOR, HIDDEN_XOR);
    const expectedData = generateDataset('xor', { samples: 160, noise: 0.16, seed: 4821 });
    const expectedSplit = splitTrainTest(expectedData, {
      testFraction: DEFAULT_TEST_FRACTION,
      seed: 4821,
    });

    expect(session.dataset).toEqual(expectedData);
    expect(session.split.train).toEqual(expectedSplit.train);
    expect(session.split.test).toEqual(expectedSplit.test);
    // One shared split object feeds both controllers, so the point sets are identical.
    expect(session.controllerA.getSetup().datasetId).toBe(session.controllerB.getSetup().datasetId);
    expect(session.split.train).toHaveLength(128);
    expect(session.split.test).toHaveLength(32);
    const trainKeys = new Set(session.split.train.map((p) => `${p.x},${p.y},${p.label}`));
    for (const point of session.split.test) {
      expect(trainKeys.has(`${point.x},${point.y},${point.label}`)).toBe(false);
    }
  });

  it('is deterministic for the same seed and settings', () => {
    const first = runComparison(XOR_DATA, LINEAR_XOR, HIDDEN_XOR);
    const second = runComparison(XOR_DATA, LINEAR_XOR, HIDDEN_XOR);
    expect(first.a.latest).toEqual(second.a.latest);
    expect(first.b.latest).toEqual(second.b.latest);
    expect(first.a.history).toHaveLength(300);
    expect(first.b.history).toHaveLength(300);
  });

  it('reports metrics that equal an independent evaluation of the final model', () => {
    const session = createCompareSession(XOR_DATA, LINEAR_XOR, HIDDEN_XOR);
    session.controllerA.start();
    session.controllerB.start();
    session.controllerA.advance(Number.POSITIVE_INFINITY);
    session.controllerB.advance(Number.POSITIVE_INFINITY);
    const result = collectComparison(session);

    for (const [side, controller] of [
      [result.a, session.controllerA],
      [result.b, session.controllerB],
    ] as const) {
      const model = controller.getModel();
      const train = evaluateNetwork(model, session.split.train);
      const test = evaluateNetwork(model, session.split.test);
      expect(side.latest).not.toBeNull();
      expect(side.completedEpochs).toBe(side.epochs);
      expect(side.warning).toBeNull();
      expect(side.latest!.trainLoss).toBeCloseTo(train.loss, 12);
      expect(side.latest!.trainAccuracy).toBe(train.accuracy);
      expect(side.latest!.testLoss).toBeCloseTo(test.loss, 12);
      expect(side.latest!.testAccuracy).toBe(test.accuracy);
      // The stored model is the trained model, not the initial one.
      expect(evaluateNetwork(side.model, session.split.test).accuracy).toBe(test.accuracy);
    }
  });

  it('shows a real gap between a linear model and a hidden-layer model on XOR', () => {
    const result = runComparison(XOR_DATA, LINEAR_XOR, HIDDEN_XOR);
    const linear = result.a.latest!;
    const hidden = result.b.latest!;
    // A straight-line classifier cannot separate XOR quadrants.
    expect(linear.testAccuracy).toBeLessThanOrEqual(0.75);
    expect(linear.trainAccuracy).toBeLessThanOrEqual(0.75);
    expect(hidden.testAccuracy).toBeGreaterThanOrEqual(0.9);
    expect(hidden.trainAccuracy).toBeGreaterThanOrEqual(0.95);
    expect(hidden.testLoss).toBeLessThan(linear.testLoss);
  });

  it('gives identical results when both configurations are identical', () => {
    const result = runComparison(XOR_DATA, HIDDEN_XOR, HIDDEN_XOR);
    expect(result.a.latest).toEqual(result.b.latest);
    const verdict = describeComparison(result.a.latest!, result.b.latest!);
    expect(verdict.testLeader).toBe('tie');
    expect(verdict.gapA).toBe(verdict.gapB);
  });

  it('stops a model safely when a learning rate is too large', () => {
    const wild: CompareModelConfig = { ...HIDDEN_XOR, learningRateIndex: 11, epochs: 300 };
    const calm: CompareModelConfig = { ...HIDDEN_XOR, learningRateIndex: 6 };
    const result = runComparison(
      { datasetId: 'spiral', samples: 200, noise: 0.5, seed: 4821 },
      wild,
      calm,
    );
    // Whatever happens numerically, both sides stay finite or report a warning.
    for (const side of [result.a, result.b]) {
      if (side.warning) {
        expect(side.latest === null || Number.isFinite(side.latest.testLoss)).toBe(true);
      } else {
        expect(Number.isFinite(side.latest!.testLoss)).toBe(true);
      }
    }
  });
});

describe('comparison verdict', () => {
  const point = (epoch: number, trainAccuracy: number, testAccuracy: number) => ({
    epoch,
    trainLoss: 0.1,
    testLoss: 0.2,
    trainAccuracy,
    testAccuracy,
  });

  it('names the test leader and warns when training accuracy disagrees with test accuracy', () => {
    const verdict = describeComparison(point(300, 1, 0.8), point(300, 0.95, 0.925));
    expect(verdict.testLeader).toBe('B');
    expect(verdict.gapA).toBeCloseTo(0.2, 12);
    expect(verdict.gapB).toBeCloseTo(0.025, 12);
    expect(verdict.headline).toContain('Model B');
    expect(verdict.headline).toContain('92.5%');
    expect(verdict.headline).toContain('80.0%');
    expect(verdict.explanation).toContain('Model A fits the training points better');
    expect(verdict.explanation).toContain('does not automatically mean a better model');
    expect(verdict.explanation).toContain('20.0 points');
  });

  it('handles a tie on test accuracy and negative train–test gaps', () => {
    const tie = describeComparison(point(100, 0.9, 0.85), point(100, 0.95, 0.85));
    expect(tie.testLeader).toBe('tie');
    expect(tie.headline).toContain('same share of test points');
    expect(tie.explanation).toContain('Model B fits the training points better');
    expect(tie.gapB).toBeCloseTo(0.1, 12);

    const negative = describeComparison(point(100, 0.7, 0.8), point(100, 0.8, 0.85));
    expect(negative.testLeader).toBe('B');
    expect(negative.explanation).toContain('Model B leads on both training and test accuracy');
    expect(negative.explanation).toContain('test accuracy is 10.0 points above training accuracy');
  });

  it('ranks lower loss and higher accuracy correctly, with ties', () => {
    expect(betterSide(0.2, 0.3, false)).toBe('A');
    expect(betterSide(0.2, 0.3, true)).toBe('B');
    expect(betterSide(0.5, 0.5, true)).toBe('tie');
    expect(betterSide(Number.NaN, 0.5, true)).toBe('tie');
  });
});
