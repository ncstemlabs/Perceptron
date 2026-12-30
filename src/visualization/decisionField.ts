/**
 * Decision field: the network's real P(class = 1) sampled across the feature
 * square, plus the P = 0.5 contour extracted from that grid.
 *
 * The grid has `resolution + 1` vertices per side (default 64 × 64 cells, so
 * 65 × 65 vertices). Vertex (row, col) sits at
 *   x = −extent + col · (2·extent / resolution)
 *   y =  extent − row · (2·extent / resolution)
 * so row 0 is the top of the plot. Every value comes from a forward pass.
 */

import { createForwardCache, forwardPass, type Network } from '../engine';

/** Cells per side of the default decision grid (64 × 64 cells → 65 × 65 vertices). */
export const DECISION_GRID_RESOLUTION = 64;
/** Half-width of the plotted feature square: x and y both run from −1 to 1. */
export const FEATURE_EXTENT = 1;

export interface DecisionField {
  /** Vertices per side (`resolution + 1`). */
  size: number;
  /** Cells per side. */
  resolution: number;
  /** Half-width of the sampled square domain. */
  extent: number;
  /** probabilities[row * size + col] = P(class = 1) at that vertex. */
  probabilities: Float64Array;
}

/** Evaluate the network on every vertex of a square grid over [−extent, extent]². */
export function computeDecisionField(
  network: Network,
  resolution: number = DECISION_GRID_RESOLUTION,
  extent: number = FEATURE_EXTENT,
): DecisionField {
  const safeResolution = Number.isFinite(resolution) ? Math.max(2, Math.floor(resolution)) : DECISION_GRID_RESOLUTION;
  const safeExtent = Number.isFinite(extent) && extent > 0 ? extent : FEATURE_EXTENT;
  const size = safeResolution + 1;
  const probabilities = new Float64Array(size * size);
  const cache = createForwardCache(network);
  const outputActivations = network.layers.length;
  const span = 2 * safeExtent;

  for (let row = 0; row < size; row += 1) {
    const y = safeExtent - (row / safeResolution) * span;
    for (let col = 0; col < size; col += 1) {
      const x = -safeExtent + (col / safeResolution) * span;
      forwardPass(network, [x, y], cache);
      const probability = cache.activations[outputActivations][0];
      probabilities[row * size + col] = Number.isFinite(probability)
        ? Math.min(1, Math.max(0, probability))
        : 0.5;
    }
  }

  return { size, resolution: safeResolution, extent: safeExtent, probabilities };
}

/** One piece of the P = threshold contour, in feature coordinates. */
export interface BoundarySegment {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

/**
 * Marching squares on the decision field.
 *
 * Each cell whose corners fall on both sides of `threshold` contributes one
 * segment (two for a saddle). Crossing points are interpolated along the cell
 * edges, so the contour follows the real grid values linearly.
 */
export function extractBoundarySegments(field: DecisionField, threshold = 0.5): BoundarySegment[] {
  const { size, resolution, extent, probabilities } = field;
  if (size < 2 || resolution < 1) return [];

  const step = (2 * extent) / resolution;
  const xOf = (col: number) => -extent + col * step;
  const yOf = (row: number) => extent - row * step;
  const value = (row: number, col: number) => probabilities[row * size + col];
  const inside = (v: number) => v >= threshold;
  const segments: BoundarySegment[] = [];

  const push = (a: { x: number; y: number }, b: { x: number; y: number }) => {
    if (Number.isFinite(a.x) && Number.isFinite(a.y) && Number.isFinite(b.x) && Number.isFinite(b.y)) {
      segments.push({ x1: a.x, y1: a.y, x2: b.x, y2: b.y });
    }
  };

  for (let row = 0; row < resolution; row += 1) {
    for (let col = 0; col < resolution; col += 1) {
      const tl = value(row, col);
      const tr = value(row, col + 1);
      const br = value(row + 1, col + 1);
      const bl = value(row + 1, col);

      // Crossings in clockwise order: top, right, bottom, left.
      const crossings: { x: number; y: number }[] = [];
      if (inside(tl) !== inside(tr)) {
        crossings.push({
          x: xOf(col) + ((threshold - tl) / (tr - tl)) * step,
          y: yOf(row),
        });
      }
      if (inside(tr) !== inside(br)) {
        crossings.push({
          x: xOf(col + 1),
          // Row index grows downward, so y decreases along the right edge.
          y: yOf(row) - ((threshold - tr) / (br - tr)) * step,
        });
      }
      if (inside(bl) !== inside(br)) {
        crossings.push({
          x: xOf(col) + ((threshold - bl) / (br - bl)) * step,
          y: yOf(row + 1),
        });
      }
      if (inside(tl) !== inside(bl)) {
        crossings.push({
          x: xOf(col),
          y: yOf(row) - ((threshold - tl) / (bl - tl)) * step,
        });
      }

      if (crossings.length === 2) {
        push(crossings[0], crossings[1]);
      } else if (crossings.length === 4) {
        // Saddle: the centre average decides which diagonal stays connected.
        const centreInside = inside((tl + tr + br + bl) / 4);
        const isolated = (cornerValue: number) => (centreInside ? !inside(cornerValue) : inside(cornerValue));
        // Corners and their two adjacent crossings: TL (left 3, top 0), TR (top 0, right 1),
        // BR (right 1, bottom 2), BL (bottom 2, left 3).
        if (isolated(tl)) push(crossings[3], crossings[0]);
        if (isolated(tr)) push(crossings[0], crossings[1]);
        if (isolated(br)) push(crossings[1], crossings[2]);
        if (isolated(bl)) push(crossings[2], crossings[3]);
      }
    }
  }

  return segments;
}
