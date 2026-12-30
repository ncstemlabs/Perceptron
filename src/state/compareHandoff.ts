import type { ComparePrefill } from './comparison';

/**
 * Handoff from the Experiments page to the comparison page.
 * It carries only configuration (no results): the comparison still trains
 * both models with the real engine on the shared dataset. The comparison page
 * reads it during its first render and clears it after mounting, so a later
 * visit through the navigation starts from the defaults.
 */
let pendingPrefill: ComparePrefill | null = null;

export function setComparePrefill(prefill: ComparePrefill): void {
  pendingPrefill = prefill;
}

export function getComparePrefill(): ComparePrefill | null {
  return pendingPrefill;
}

export function clearComparePrefill(): void {
  pendingPrefill = null;
}
