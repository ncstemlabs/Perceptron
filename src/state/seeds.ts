/** Deterministic seed advance that always lands on a new 4-digit seed (1000–9999). */
export function nextSeed(previous: number): number {
  const base = Number.isFinite(previous) ? Math.trunc(previous) : 0;
  const candidate = 1000 + (((base * 7919 + 104729) % 9000) + 9000) % 9000;
  return candidate === base ? 1000 + ((candidate - 1000 + 1) % 9000) : candidate;
}
