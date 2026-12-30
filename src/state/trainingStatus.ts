import type { TrainingSnapshot, TrainingStatus } from './trainingController';

/** Tones shared with StatusBadge and the status dots. */
export type StatusTone = 'idle' | 'active' | 'pending' | 'ready';

export interface TrainingStatusMeta {
  label: string;
  tone: StatusTone;
}

export const TRAINING_STATUS_META: Record<TrainingStatus, TrainingStatusMeta> = {
  idle: { label: 'Idle', tone: 'idle' },
  training: { label: 'Training', tone: 'active' },
  paused: { label: 'Paused', tone: 'pending' },
  completed: { label: 'Complete', tone: 'ready' },
};

/** Analytics badge: "No data yet" until the first epoch has been measured. */
export function analyticsBadge(snapshot: TrainingSnapshot): TrainingStatusMeta {
  const meta = TRAINING_STATUS_META[snapshot.status];
  return snapshot.status === 'idle' ? { label: 'No data yet', tone: meta.tone } : meta;
}

/** Compact status shown in the Laboratory section bar. */
export function sectionTrainingStatus(snapshot: TrainingSnapshot): TrainingStatusMeta {
  const meta = TRAINING_STATUS_META[snapshot.status];
  if (snapshot.status === 'training') {
    return { label: `${snapshot.epoch}/${snapshot.targetEpoch}`, tone: meta.tone };
  }
  if (snapshot.status === 'idle') {
    return meta;
  }
  return { label: `${meta.label} · ${snapshot.epoch}`, tone: meta.tone };
}
