/**
 * Binary cross-entropy loss.
 *
 * Binary cross-entropy for a probability p and a label y ∈ {0, 1} is
 *
 *     L(p, y) = −(y · log p + (1 − y) · log(1 − p))
 *
 * With a sigmoid output p = σ(z), the same loss written directly in terms of
 * the logit z is
 *
 *     L(z, y) = max(z, 0) − z · y + log(1 + e^−|z|)
 *
 * which never overflows: the exponential always has a non-positive argument.
 * Training and metrics use this logit form.
 */

/** Probabilities are kept this far from 0 and 1 before taking logarithms. */
export const LOSS_PROBABILITY_EPSILON = 1e-12;

export function clampProbability(probability: number): number {
  return Math.min(1 - LOSS_PROBABILITY_EPSILON, Math.max(LOSS_PROBABILITY_EPSILON, probability));
}

/** Numerically stable binary cross-entropy from a logit z and binary label y. */
export function binaryCrossEntropyFromLogit(logit: number, target: number): number {
  return Math.max(logit, 0) - logit * target + Math.log1p(Math.exp(-Math.abs(logit)));
}

/** Binary cross-entropy from a probability p and binary label y. */
export function binaryCrossEntropy(probability: number, target: number): number {
  const p = clampProbability(probability);
  return -(target * Math.log(p) + (1 - target) * Math.log1p(-p));
}

/** Probability → hard class prediction at the 0.5 threshold. */
export function classFromProbability(probability: number): 0 | 1 {
  return probability >= 0.5 ? 1 : 0;
}
