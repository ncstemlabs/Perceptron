/** Number formatting shared by the Laboratory panels and charts. */

/** Fixed decimals with a typographic minus; very small non-zero values use scientific notation. */
export function formatSigned(value: number, digits = 3): string {
  if (!Number.isFinite(value)) return '—';
  const magnitude = Math.abs(value);
  const text =
    magnitude !== 0 && magnitude < 10 ** -digits / 2
      ? value.toExponential(2)
      : value.toFixed(digits);
  return text.replace('-', '−');
}

export function formatLoss(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return '—';
  }
  const magnitude = Math.abs(value);
  if (magnitude === 0) {
    return '0.0000';
  }
  if (magnitude < 0.0001) {
    // Keep very small losses readable instead of rounding them to 0.0000.
    return value.toExponential(2);
  }
  if (magnitude >= 10) {
    return value.toFixed(2);
  }
  return value.toFixed(4);
}

export function formatAccuracy(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return '—';
  }
  return `${(value * 100).toFixed(1)}%`;
}

export function formatPercentTick(value: number): string {
  return `${Math.round(value * 100)}%`;
}
