import { describe, expect, it } from 'vitest';
import { createNetwork, predictProbability } from '../engine';
import { parseCssColor } from './colors';
import {
  DECISION_GRID_RESOLUTION,
  FEATURE_EXTENT,
  computeDecisionField,
  extractBoundarySegments,
  type DecisionField,
} from './decisionField';
import {
  DEFAULT_HEATMAP_PALETTE,
  heatmapColor,
  paintDecisionHeatmap,
  type HeatmapPalette,
} from './heatmap';

const ARCH = { inputSize: 2, hiddenLayers: [4, 3], outputSize: 1 };

/** Build a synthetic field from a probability function of (x, y). */
function syntheticField(size: number, valueAt: (x: number, y: number) => number): DecisionField {
  const resolution = size - 1;
  const probabilities = new Float64Array(size * size);
  for (let row = 0; row < size; row += 1) {
    const y = 1 - (row / resolution) * 2;
    for (let col = 0; col < size; col += 1) {
      const x = -1 + (col / resolution) * 2;
      probabilities[row * size + col] = valueAt(x, y);
    }
  }
  return { size, resolution, extent: 1, probabilities };
}

describe('decision field', () => {
  it('samples the default 64 × 64 cell grid with 65 × 65 real probabilities', () => {
    const network = createNetwork(ARCH, 'tanh', 17);
    const field = computeDecisionField(network);
    const expectedSize = DECISION_GRID_RESOLUTION + 1;

    expect(field.resolution).toBe(64);
    expect(field.size).toBe(expectedSize);
    expect(field.extent).toBe(FEATURE_EXTENT);
    expect(field.probabilities).toHaveLength(expectedSize * expectedSize);
    for (const probability of field.probabilities) {
      expect(Number.isFinite(probability)).toBe(true);
      expect(probability).toBeGreaterThanOrEqual(0);
      expect(probability).toBeLessThanOrEqual(1);
    }
  });

  it('matches the engine forward pass at every sampled vertex', () => {
    const network = createNetwork(ARCH, 'tanh', 17);
    const field = computeDecisionField(network, 16);
    const { size, resolution } = field;
    const probes: Array<[number, number]> = [
      [0, 0],
      [0, resolution],
      [resolution, 0],
      [resolution, resolution],
      [5, 11],
      [resolution, resolution / 2],
    ];
    for (const [row, col] of probes) {
      const x = -1 + (col / resolution) * 2;
      const y = 1 - (row / resolution) * 2;
      expect(field.probabilities[row * size + col]).toBeCloseTo(
        predictProbability(network, [x, y]),
        10,
      );
    }
  });

  it('produces a flat 0.5 field for a network with zero weights and biases', () => {
    const network = createNetwork(ARCH, 'relu', 5);
    for (const layer of network.layers) {
      for (const row of layer.weights) row.fill(0);
      layer.biases.fill(0);
    }
    const field = computeDecisionField(network, 8);
    for (const probability of field.probabilities) {
      expect(probability).toBeCloseTo(0.5, 12);
    }
  });

  it('changes when the weights change', () => {
    const network = createNetwork(ARCH, 'relu', 9);
    const before = computeDecisionField(network, 12);
    network.layers[0].weights[0][0] += 3;
    const after = computeDecisionField(network, 12);
    let differences = 0;
    for (let index = 0; index < before.probabilities.length; index += 1) {
      if (Math.abs(before.probabilities[index] - after.probabilities[index]) > 1e-6) {
        differences += 1;
      }
    }
    expect(differences).toBeGreaterThan(0);
  });

  it('clamps tiny or invalid resolutions and falls back on a bad extent', () => {
    const network = createNetwork(ARCH, 'relu', 3);
    const tiny = computeDecisionField(network, 0);
    expect(tiny.resolution).toBe(2);
    expect(tiny.size).toBe(3);
    expect(tiny.probabilities).toHaveLength(9);

    const invalid = computeDecisionField(network, Number.NaN, -4);
    expect(invalid.resolution).toBe(DECISION_GRID_RESOLUTION);
    expect(invalid.extent).toBe(FEATURE_EXTENT);
  });
});

describe('boundary extraction (marching squares)', () => {
  it('finds the vertical P = 0.5 line of a linear field at x = 0', () => {
    // p(x) = 0.5 + 0.4x crosses 0.5 at x = 0.
    const field = syntheticField(11, (x) => 0.5 + 0.4 * x);
    const segments = extractBoundarySegments(field, 0.5);

    expect(segments).toHaveLength(10);
    for (const segment of segments) {
      expect(Math.abs(segment.x1)).toBeLessThan(1e-9);
      expect(Math.abs(segment.x2)).toBeLessThan(1e-9);
      expect(Number.isFinite(segment.y1)).toBe(true);
      expect(Number.isFinite(segment.y2)).toBe(true);
    }
    const totalLength = segments.reduce((sum, s) => sum + Math.abs(s.y1 - s.y2), 0);
    expect(totalLength).toBeCloseTo(2, 9);
  });

  it('moves the contour when the threshold changes', () => {
    // p(x) = 0.5 + 0.4x crosses 0.7 at x = 0.5.
    const field = syntheticField(11, (x) => 0.5 + 0.4 * x);
    const segments = extractBoundarySegments(field, 0.7);
    expect(segments.length).toBeGreaterThan(0);
    for (const segment of segments) {
      expect(segment.x1).toBeCloseTo(0.5, 9);
      expect(segment.x2).toBeCloseTo(0.5, 9);
    }
  });

  it('returns no segments when the field never crosses the threshold', () => {
    expect(extractBoundarySegments(syntheticField(9, () => 0.2), 0.5)).toEqual([]);
    expect(extractBoundarySegments(syntheticField(9, () => 0.8), 0.5)).toEqual([]);
  });

  it('resolves ambiguous saddle cells with two finite segments', () => {
    // One 2 × 2 vertex cell, corners in row-major order [top-left, top-right, bottom-left, bottom-right].
    const cell = (tl: number, tr: number, bl: number, br: number): DecisionField => ({
      size: 2,
      resolution: 1,
      extent: 1,
      probabilities: new Float64Array([tl, tr, bl, br]),
    });
    // Centre average 0.55 ≥ 0.5: the outside corners (top-right, bottom-left) are cut off.
    const centreInside = extractBoundarySegments(cell(0.9, 0.2, 0.2, 0.9), 0.5);
    expect(centreInside).toHaveLength(2);
    // Centre average 0.45 < 0.5: the inside corners (top-left, bottom-right) are cut off.
    const centreOutside = extractBoundarySegments(cell(0.8, 0.1, 0.1, 0.8), 0.5);
    expect(centreOutside).toHaveLength(2);
    for (const segment of [...centreInside, ...centreOutside]) {
      for (const value of [segment.x1, segment.y1, segment.x2, segment.y2]) {
        expect(Number.isFinite(value)).toBe(true);
        expect(Math.abs(value)).toBeLessThanOrEqual(1);
      }
      expect(Math.hypot(segment.x2 - segment.x1, segment.y2 - segment.y1)).toBeGreaterThan(0.5);
    }
  });

  it('returns nothing for a degenerate field', () => {
    const empty: DecisionField = { size: 1, resolution: 0, extent: 1, probabilities: new Float64Array(1) };
    expect(extractBoundarySegments(empty)).toEqual([]);
  });
});

describe('canvas colours', () => {
  it('parses hex and functional CSS colours', () => {
    expect(parseCssColor('#4ad3e8')).toEqual([74, 211, 232]);
    expect(parseCssColor('#fff')).toEqual([255, 255, 255]);
    expect(parseCssColor('  #0A0C11 ')).toEqual([10, 12, 17]);
    expect(parseCssColor('rgb(10, 20, 30)')).toEqual([10, 20, 30]);
    expect(parseCssColor('rgba(10, 20, 30, 0.5)')).toEqual([10, 20, 30]);
    expect(parseCssColor('rgb(300, 0, 0)')).toEqual([255, 0, 0]);
    expect(parseCssColor('not-a-colour')).toBeNull();
    expect(parseCssColor('')).toBeNull();
  });

  it('blends from the background at P = 0.5 to the class colour at full confidence', () => {
    const palette: HeatmapPalette = {
      background: [0, 0, 0],
      class0: [0, 100, 200],
      class1: [200, 100, 0],
      minAlpha: 0,
      maxAlpha: 1,
    };
    expect(heatmapColor(0.5, palette)).toEqual([0, 0, 0]);
    expect(heatmapColor(0, palette)).toEqual([0, 100, 200]);
    expect(heatmapColor(1, palette)).toEqual([200, 100, 0]);
    expect(heatmapColor(0.75, palette)).toEqual([100, 50, 0]);
    expect(heatmapColor(0.25, palette)).toEqual([0, 50, 100]);
    expect(heatmapColor(Number.NaN, palette)).toEqual([0, 0, 0]);
    // Values outside [0, 1] are clamped instead of overflowing the colour.
    expect(heatmapColor(4, palette)).toEqual([200, 100, 0]);
    expect(heatmapColor(-4, palette)).toEqual([0, 100, 200]);
  });

  it('grows the class colour monotonically with confidence', () => {
    const low = heatmapColor(0.6, DEFAULT_HEATMAP_PALETTE);
    const high = heatmapColor(0.95, DEFAULT_HEATMAP_PALETTE);
    expect(high[0]).toBeGreaterThan(low[0]);
    expect(high[2]).toBeGreaterThan(low[2]);
    for (const channel of high) {
      expect(channel).toBeGreaterThanOrEqual(0);
      expect(channel).toBeLessThanOrEqual(255);
    }
  });

  it('paints an RGBA buffer matching heatmapColor and reuses a target buffer', () => {
    const field: DecisionField = {
      size: 2,
      resolution: 1,
      extent: 1,
      probabilities: new Float64Array([0, 0.5, 1, Number.NaN]),
    };
    const palette: HeatmapPalette = {
      background: [0, 0, 0],
      class0: [0, 100, 200],
      class1: [200, 100, 0],
      minAlpha: 0,
      maxAlpha: 1,
    };
    const pixels = paintDecisionHeatmap(field, palette);
    expect(pixels).toHaveLength(16);
    expect(Array.from(pixels.slice(0, 4))).toEqual([0, 100, 200, 255]);
    expect(Array.from(pixels.slice(4, 8))).toEqual([0, 0, 0, 255]);
    expect(Array.from(pixels.slice(8, 12))).toEqual([200, 100, 0, 255]);
    expect(Array.from(pixels.slice(12, 16))).toEqual([0, 0, 0, 255]);

    const target = new Uint8ClampedArray(16);
    expect(paintDecisionHeatmap(field, palette, target)).toBe(target);
    expect(paintDecisionHeatmap(field, palette, new Uint8ClampedArray(4))).toHaveLength(16);
  });
});
