/** Brand tile: a compact two-layer network mark used in the header and docs. */
export function BrandMark({ size = 32 }: { size?: number }) {
  return (
    <svg
      className="brand-mark"
      width={size}
      height={size}
      viewBox="0 0 32 32"
      aria-hidden="true"
      focusable="false"
    >
      <rect x="0.5" y="0.5" width="31" height="31" rx="8.5" fill="#121725" stroke="rgba(255,255,255,0.15)" />
      <g stroke="rgba(255,255,255,0.36)" strokeWidth="0.8" strokeLinecap="round">
        <path d="M10 11.5 L16.5 11.5 M10 20.5 L16.5 11.5 M10 11.5 L16.5 20.5 M10 20.5 L16.5 20.5 M16.5 11.5 L22.5 16 M16.5 20.5 L22.5 16" />
      </g>
      <circle cx="10" cy="11.5" r="1.9" fill="#4ad3e8" />
      <circle cx="10" cy="20.5" r="1.9" fill="#4ad3e8" />
      <circle cx="16.5" cy="11.5" r="1.9" fill="#6f9bff" />
      <circle cx="16.5" cy="20.5" r="1.9" fill="#6f9bff" />
      <circle cx="22.5" cy="16" r="2.2" fill="#a48bff" />
    </svg>
  );
}
