/**
 * Training session controller.
 *
 * Pure TypeScript (no React, no DOM APIs): the React provider schedules calls
 * to `advance` inside animation frames, and tests drive the same methods
 * directly. Every metric comes from `trainEpoch`, which evaluates the model
 * on real predictions.
 */

import type { DatasetId, DatasetSample } from '../datasets';
import { createRng, type Rng } from '../datasets/rng';
import {
  cloneNetwork,
  createNetwork,
  parametersAreFinite,
  type ActivationName,
  type Network,
  type NetworkArchitecture,
} from '../engine';
import { trainEpoch, type DataSplit, type EpochMetrics } from '../engine/trainer';
import { nextSeed } from './seeds';

export type TrainingStatus = 'idle' | 'training' | 'paused' | 'completed';

export interface MetricPoint {
  epoch: number;
  trainLoss: number;
  testLoss: number;
  trainAccuracy: number;
  testAccuracy: number;
}

/** Everything the engine needs from the Laboratory configuration. */
export interface TrainingSetup {
  datasetId: DatasetId;
  samples: number;
  noise: number;
  seed: number;
  architecture: NetworkArchitecture;
  activation: ActivationName;
  learningRate: number;
  batchSize: number;
  epochs: number;
}

export interface TrainingSnapshot {
  status: TrainingStatus;
  epoch: number;
  /** Epoch at which the current run stops. */
  targetEpoch: number;
  history: MetricPoint[];
  latest: MetricPoint | null;
  /** Seed that produced the current initial weights. */
  weightSeed: number;
  /** Set when a numerical guard stopped training. */
  warning: string | null;
}

export const DEFAULT_WEIGHT_SEED = 9001;

const OVERFLOW_WARNING =
  'Numerical overflow stopped training. Lower the learning rate, then resume.';

function cloneSetup(setup: TrainingSetup): TrainingSetup {
  return {
    ...setup,
    architecture: {
      inputSize: setup.architecture.inputSize,
      hiddenLayers: [...setup.architecture.hiddenLayers],
      outputSize: setup.architecture.outputSize,
    },
  };
}

/** Configuration that changes the shape or the data, and so forces a new model. */
function buildResetKey(setup: TrainingSetup): string {
  const { architecture } = setup;
  return [
    setup.datasetId,
    setup.samples,
    setup.noise,
    setup.seed,
    architecture.inputSize,
    architecture.hiddenLayers.join(','),
    architecture.outputSize,
    setup.activation,
  ].join('|');
}

function shuffleSeed(seed: number, weightSeed: number): number {
  return (seed ^ weightSeed ^ 0x51ed270b) >>> 0;
}

function defaultNow(): number {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

export class TrainingController {
  private setup: TrainingSetup;
  private resetKey: string;
  private trainData: readonly DatasetSample[];
  private testData: readonly DatasetSample[];
  private network: Network;
  private shuffleRng: Rng;
  private epoch = 0;
  private targetEpoch: number;
  private history: MetricPoint[] = [];
  private status: TrainingStatus = 'idle';
  private weightSeed: number;
  private warning: string | null = null;

  constructor(setup: TrainingSetup, split: DataSplit, weightSeed: number = DEFAULT_WEIGHT_SEED) {
    this.setup = cloneSetup(setup);
    this.resetKey = buildResetKey(this.setup);
    this.trainData = split.train;
    this.testData = split.test;
    this.weightSeed = Number.isFinite(weightSeed) ? Math.trunc(weightSeed) : DEFAULT_WEIGHT_SEED;
    this.network = createNetwork(this.setup.architecture, this.setup.activation, this.weightSeed);
    this.shuffleRng = createRng(shuffleSeed(this.setup.seed, this.weightSeed));
    this.targetEpoch = this.setup.epochs;
  }

  getModel(): Network {
    return this.network;
  }

  getStatus(): TrainingStatus {
    return this.status;
  }

  getEpoch(): number {
    return this.epoch;
  }

  getTargetEpoch(): number {
    return this.targetEpoch;
  }

  getSetup(): TrainingSetup {
    return this.setup;
  }

  getSnapshot(): TrainingSnapshot {
    return {
      status: this.status,
      epoch: this.epoch,
      targetEpoch: this.targetEpoch,
      history: this.history.slice(),
      latest: this.history.length > 0 ? this.history[this.history.length - 1] : null,
      weightSeed: this.weightSeed,
      warning: this.warning,
    };
  }

  /**
   * Adopt the latest Laboratory configuration and data split.
   * Returns true when the published snapshot changed and should be re-read.
   *
   * Changing the data or the architecture resets the model. Learning rate and
   * batch size take effect on the next epoch. The epochs setting is the length
   * of a run: while idle or paused, a new value sets the target to the current
   * epoch plus the new budget. During a run the active target is unchanged,
   * and after completion the new value applies on the next Start.
   */
  syncSetup(setup: TrainingSetup, split: DataSplit): boolean {
    const nextKey = buildResetKey(setup);
    const epochsChanged = setup.epochs !== this.setup.epochs;
    this.setup = cloneSetup(setup);

    if (nextKey !== this.resetKey) {
      this.resetKey = nextKey;
      this.trainData = split.train;
      this.testData = split.test;
      this.resetToIdle();
      return true;
    }

    // The split only changes with the reset key, but keep it in sync anyway.
    this.trainData = split.train;
    this.testData = split.test;

    if (epochsChanged && this.status !== 'training' && this.status !== 'completed') {
      this.targetEpoch = this.epoch + Math.max(1, this.setup.epochs);
      return true;
    }
    return false;
  }

  private resetToIdle(): void {
    this.epoch = 0;
    this.history = [];
    this.warning = null;
    this.status = 'idle';
    this.targetEpoch = Math.max(1, this.setup.epochs);
    this.network = createNetwork(this.setup.architecture, this.setup.activation, this.weightSeed);
    this.shuffleRng = createRng(shuffleSeed(this.setup.seed, this.weightSeed));
  }

  /** Stop training and restore the initial weights for the current weight seed. */
  reset(): TrainingSnapshot {
    this.resetToIdle();
    return this.getSnapshot();
  }

  /** Draw new random weights and immediately start a fresh run. */
  restart(): TrainingSnapshot {
    this.weightSeed = nextSeed(this.weightSeed);
    this.resetToIdle();
    this.status = 'training';
    this.targetEpoch = this.epoch + Math.max(1, this.setup.epochs);
    return this.getSnapshot();
  }

  /**
   * Start training. From idle this runs `epochs` epochs; from completed it
   * trains `epochs` more from the current weights; from paused it keeps the
   * existing target.
   */
  start(): TrainingSnapshot {
    if (this.status === 'training') {
      return this.getSnapshot();
    }
    if (this.status === 'completed' || this.targetEpoch <= this.epoch) {
      this.targetEpoch = this.epoch + Math.max(1, this.setup.epochs);
    }
    this.status = 'training';
    return this.getSnapshot();
  }

  pause(): TrainingSnapshot {
    if (this.status === 'training') {
      this.status = 'paused';
    }
    return this.getSnapshot();
  }

  resume(): TrainingSnapshot {
    if (this.status === 'paused') {
      if (this.targetEpoch <= this.epoch) {
        this.targetEpoch = this.epoch + Math.max(1, this.setup.epochs);
      }
      this.status = 'training';
    }
    return this.getSnapshot();
  }

  /** Run exactly one epoch, unless a continuous run is already in progress. */
  trainOneEpoch(): TrainingSnapshot {
    if (this.status === 'training') {
      return this.getSnapshot();
    }
    const ok = this.runEpoch();
    if (ok) {
      this.status = this.epoch >= this.targetEpoch ? 'completed' : 'paused';
    }
    return this.getSnapshot();
  }

  /**
   * Run epochs while the session is training, stopping after `maxEpochs`
   * epochs or once `timeBudgetMs` has elapsed. The React provider calls this
   * once per animation frame with a small budget, which keeps the page
   * responsive and lets Pause take effect between frames.
   */
  advance(
    timeBudgetMs: number = 12,
    maxEpochs: number = Number.POSITIVE_INFINITY,
    now: () => number = defaultNow,
  ): TrainingSnapshot {
    if (this.status !== 'training') {
      return this.getSnapshot();
    }
    if (this.epoch >= this.targetEpoch) {
      this.status = 'completed';
      return this.getSnapshot();
    }

    const budget = Number.isFinite(timeBudgetMs) ? Math.max(0, timeBudgetMs) : Number.POSITIVE_INFINITY;
    const deadline = now() + budget;
    const limit = Number.isFinite(maxEpochs) ? Math.max(1, Math.floor(maxEpochs)) : Number.POSITIVE_INFINITY;
    let ran = 0;

    while (this.status === 'training' && this.epoch < this.targetEpoch && ran < limit) {
      const ok = this.runEpoch();
      ran += 1;
      if (!ok) break;
      if (ran < limit && now() >= deadline) break;
    }

    if (this.status === 'training' && this.epoch >= this.targetEpoch) {
      this.status = 'completed';
    }
    return this.getSnapshot();
  }

  private runEpoch(): boolean {
    const backup = cloneNetwork(this.network);
    const metrics: EpochMetrics = trainEpoch(this.network, this.trainData, this.testData, {
      learningRate: this.setup.learningRate,
      batchSize: this.setup.batchSize,
      rng: this.shuffleRng,
    });
    const metricsFinite =
      Number.isFinite(metrics.trainLoss) &&
      Number.isFinite(metrics.testLoss) &&
      Number.isFinite(metrics.trainAccuracy) &&
      Number.isFinite(metrics.testAccuracy);

    if (!metricsFinite || !parametersAreFinite(this.network)) {
      this.network = backup;
      this.warning = OVERFLOW_WARNING;
      this.status = 'paused';
      return false;
    }

    this.epoch += 1;
    this.history.push({ epoch: this.epoch, ...metrics });
    this.warning = null;
    return true;
  }
}
