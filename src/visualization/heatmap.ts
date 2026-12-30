/**
 * Heatmap pixels for the decision map.
 *
 * Each grid vertex is blended from the plot background towards the colour of
 * its predicted class. The blend grows with the model's confidence
 * |2p − 1|, so the region near P = 0.5 stays almost transparent and the
 * strongest colours sit where the network is most certain.
 */

import type { Rgb } from './colors';
import type { DecisionField } from './decisionField';

export interface HeatmapPalette {
  background: Rgb;
  class0: Rgb;
  class1: Rgb;
  /** Blend at P = 0.5 (no confidence). */
  minAlpha: number;
  /** Blend at P = 0 or P = 1 (full confidence). */
  maxAlpha: number;
}

/** Fallback matches the dark-theme tokens; the component reads live CSS colours. */
export const DEFAULT_HEATMAP_PALETTE: HeatmapPalette = {
  background: [10, 12, 17],
  class0: [74, 211, 232],
  class1: [164, 139, 255],
  minAlpha: 0.04,
  maxAlpha: 0.48,
};

function clampChannel(value: number): number {
  return Math.min(255, Math.max(0, Math.round(value)));
}

/** Background-to-class blend for one probability. Non-finite values count as 0.5. */
export function heatmapColor(probability: number, palette: HeatmapPalette): Rgb {
  const p = Number.isFinite(probability) ? Math.min(1, Math.max(0, probability)) : 0.5;
  const confidence = Math.abs(p - 0.5) * 2;
  const alpha = palette.minAlpha + (palette.maxAlpha - palette.minAlpha) * confidence;
  const target = p >= 0.5 ? palette.class1 : palette.class0;
  return [
    clampChannel(palette.background[0] * (1 - alpha) + target[0] * alpha),
    clampChannel(palette.background[1] * (1 - alpha) + target[1] * alpha),
    clampChannel(palette.background[2] * (1 - alpha) + target[2] * alpha),
  ];
}

/**
 * Fill an RGBA buffer (row-major, same layout as the field) with heatmap
 * pixels. Pass `target` to reuse a buffer between draws.
 */
export function paintDecisionHeatmap(
  field: DecisionField,
  palette: HeatmapPalette,
  target?: Uint8ClampedArray,
): Uint8ClampedArray {
  const count = field.probabilities.length;
  const pixels = target && target.length === count * 4 ? target : new Uint8ClampedArray(count * 4);
  for (let index = 0; index < count; index += 1) {
    const [red, green, blue] = heatmapColor(field.probabilities[index], palette);
    const offset = index * 4;
    pixels[offset] = red;
    pixels[offset + 1] = green;
    pixels[offset + 2] = blue;
    pixels[offset + 3] = 255;
  }
  return pixels;
}
