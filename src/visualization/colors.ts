/** CSS colour parsing for canvas drawing (tokens stay the single source of truth). */

export type Rgb = [number, number, number];

/**
 * Parse #rgb, #rrggbb, rgb(), or rgba() into 0–255 channels.
 * Returns null for anything else so callers can fall back to a safe colour.
 */
export function parseCssColor(value: string): Rgb | null {
  const text = value.trim().toLowerCase();
  if (text.length === 0) return null;

  const hex = /^#([0-9a-f]{3}|[0-9a-f]{6})$/.exec(text);
  if (hex) {
    const digits = hex[1];
    if (digits.length === 3) {
      return [0, 1, 2].map((index) => parseInt(digits[index] + digits[index], 16)) as Rgb;
    }
    return [0, 2, 4].map((index) => parseInt(digits.slice(index, index + 2), 16)) as Rgb;
  }

  const functional = /^rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)(?:[\s,/]+[\d.]+%?)?\s*\)$/.exec(
    text,
  );
  if (!functional) return null;
  const channels = [functional[1], functional[2], functional[3]].map(Number);
  if (channels.some((channel) => !Number.isFinite(channel))) return null;
  return channels.map((channel) => Math.min(255, Math.max(0, Math.round(channel)))) as Rgb;
}
