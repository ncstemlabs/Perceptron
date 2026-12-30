import { useEffect, useRef, useState } from 'react';
import type { TrainingStatus } from './trainingController';

/** How often expensive visuals refresh while training is running. */
export const VISUAL_INTERVAL_MS = 90;

/**
 * Throttle expensive visual recomputation while training, without lagging
 * behind at the end.
 *
 * React trains every animation frame, so the snapshot epoch changes about 60
 * times a second. The network diagram and the decision heatmap only need to
 * follow the real model a few times a second. This hook returns the epoch the
 * visuals should refresh at: sampled on a fixed interval during training, and
 * always the exact current epoch when idle, paused, or completed (so Pause
 * and the end of a run flush the latest weights immediately).
 */
export function useVisualEpoch(
  status: TrainingStatus,
  epoch: number,
  intervalMs: number = VISUAL_INTERVAL_MS,
): number {
  const [visualEpoch, setVisualEpoch] = useState(epoch);
  const latest = useRef(epoch);
  latest.current = epoch;

  // Non-training states and backward jumps (Reset, Restart) update at once.
  useEffect(() => {
    if (status !== 'training' || epoch < visualEpoch) {
      setVisualEpoch(epoch);
    }
  }, [status, epoch, visualEpoch]);

  // While training, sample the latest epoch on a fixed cadence.
  useEffect(() => {
    if (status !== 'training') return;
    const id = window.setInterval(() => setVisualEpoch(latest.current), intervalMs);
    return () => window.clearInterval(id);
  }, [status, intervalMs]);

  if (status !== 'training') {
    return epoch;
  }
  return Math.min(visualEpoch, epoch);
}
