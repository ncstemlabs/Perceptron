import { useMemo } from 'react';
import { generateDataset, type DatasetId } from '../../datasets';

const GLYPH_SAMPLES = 32;
const GLYPH_NOISE = 0.05;
const GLYPH_SEED = 17;

/**
 * A small scatter thumbnail drawn from the real generator, so each dataset
 * option shows its true geometry rather than a hand-drawn icon.
 */
export function DatasetGlyph({ id }: { id: DatasetId }) {
  const points = useMemo(
    () => generateDataset(id, { samples: GLYPH_SAMPLES, noise: GLYPH_NOISE, seed: GLYPH_SEED }),
    [id],
  );

  return (
    <svg className="dataset-glyph" viewBox="-1.05 -1.05 2.1 2.1" aria-hidden="true" focusable="false">
      {points.map((point, index) => (
        <circle
          key={index}
          cx={point.x}
          cy={-point.y}
          r={0.11}
          className={point.label === 0 ? 'glyph-point glyph-point--0' : 'glyph-point glyph-point--1'}
        />
      ))}
    </svg>
  );
}
