import type { CSSProperties } from 'react';

/** Returns an inline custom property that fills a range slider to `percent`. */
export function fillStyle(percent: number): CSSProperties {
  const clamped = Math.max(0, Math.min(100, percent));
  return { '--fill': `${clamped}%` } as CSSProperties;
}
