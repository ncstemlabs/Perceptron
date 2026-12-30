/**
 * Deterministic random number generation for dataset synthesis.
 *
 * createRng implements the mulberry32 PRNG. gaussian draws from a standard
 * normal distribution with the Box–Muller transform. Neither function keeps
 * module-level state, so a given seed always reproduces the same samples.
 */

export type Rng = () => number;

export function createRng(seed: number): Rng {
  let state = (Math.trunc(seed) >>> 0) || 0x9e3779b9;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Uniform draw from [min, max). */
export function uniform(rng: Rng, min: number, max: number): number {
  return min + rng() * (max - min);
}

/** Standard normal draw (mean 0, standard deviation 1). */
export function gaussian(rng: Rng): number {
  let u = 0;
  while (u === 0) {
    u = rng();
  }
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
