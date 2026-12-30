import { parseCssColor } from './colors';
import { DEFAULT_HEATMAP_PALETTE, type HeatmapPalette } from './heatmap';

/**
 * Read the live heatmap palette from the theme that applies to `element`.
 * Canvas drawings cannot follow CSS variables, so callers repaint when the
 * theme version changes. Missing or unreadable tokens fall back to the dark
 * palette defaults.
 */
export function readHeatmapPalette(element: HTMLElement | null): HeatmapPalette {
  const fallback = DEFAULT_HEATMAP_PALETTE;
  if (!element) return fallback;
  const styles = getComputedStyle(element);
  return {
    background: parseCssColor(styles.getPropertyValue('--plot-bg')) ?? fallback.background,
    class0: parseCssColor(styles.getPropertyValue('--cyan')) ?? fallback.class0,
    class1: parseCssColor(styles.getPropertyValue('--violet')) ?? fallback.class1,
    minAlpha: fallback.minAlpha,
    maxAlpha: fallback.maxAlpha,
  };
}
