import type { ReactNode, SVGProps } from 'react';

export type IconName =
  | 'sun'
  | 'moon'
  | 'help'
  | 'close'
  | 'play'
  | 'pause'
  | 'step'
  | 'reset'
  | 'plus'
  | 'minus'
  | 'trash'
  | 'refresh'
  | 'check'
  | 'clock'
  | 'activity'
  | 'alert'
  | 'arrowRight';

const ICONS: Record<IconName, ReactNode> = {
  sun: (
    <>
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2.6v2.1M12 19.3v2.1M4.9 4.9l1.5 1.5M17.6 17.6l1.5 1.5M2.6 12h2.1M19.3 12h2.1M4.9 19.1l1.5-1.5M17.6 6.4l1.5-1.5" />
    </>
  ),
  moon: <path d="M20 14.6A8.6 8.6 0 1 1 9.4 4a6.9 6.9 0 0 0 10.6 10.6Z" />,
  help: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M9.6 9.4a2.5 2.5 0 1 1 3.7 2.2c-.8.5-1.3 1-1.3 2" />
      <path d="M12 16.9h.01" strokeWidth="2.4" />
    </>
  ),
  close: <path d="M6 6l12 12M18 6L6 18" />,
  play: <path d="M8.2 5.2v13.6L19 12 8.2 5.2Z" fill="currentColor" stroke="none" />,
  pause: <path d="M8.5 5.5v13M15.5 5.5v13" strokeWidth="2.4" />,
  step: (
    <>
      <path d="M6 6.2 14.6 12 6 17.8V6.2Z" />
      <path d="M18.4 6.2v11.6" />
    </>
  ),
  reset: (
    <>
      <path d="M3.5 12a8.5 8.5 0 1 0 8.5-8.5A9.2 9.2 0 0 0 5.65 6.1L3.5 8" />
      <path d="M3.5 3.5V8h4.5" />
    </>
  ),
  plus: <path d="M12 5.5v13M5.5 12h13" />,
  minus: <path d="M5.5 12h13" />,
  trash: (
    <>
      <path d="M4.5 7h15" />
      <path d="M9.5 7V4.6h5V7" />
      <path d="M6.6 7l.8 12.4h9.2L17.4 7" />
      <path d="M10.2 10.8v5.2M13.8 10.8v5.2" />
    </>
  ),
  refresh: (
    <>
      <path d="M3.8 12a8.2 8.2 0 0 1 8.2-8.2 8.9 8.9 0 0 1 6.15 2.5L20.2 8.2" />
      <path d="M20.2 3.6v4.6h-4.6" />
      <path d="M20.2 12a8.2 8.2 0 0 1-8.2 8.2 8.9 8.9 0 0 1-6.15-2.5L3.8 15.8" />
      <path d="M8.4 15.8H3.8v4.6" />
    </>
  ),
  check: <path d="M5 12.6l4.4 4.4L19 7.4" />,
  clock: (
    <>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M12 7.4V12l3.1 2" />
    </>
  ),
  activity: <path d="M3 12h4.2l2.5-7 4.6 14 2.5-7H21" />,
  alert: (
    <>
      <path d="M12 4.2 21 19.4H3L12 4.2Z" />
      <path d="M12 10v4.2" />
      <path d="M12 16.9h.01" strokeWidth="2.4" />
    </>
  ),
  arrowRight: <path d="M4.5 12h15M13.5 6l6 6-6 6" />,
};

interface IconProps extends Omit<SVGProps<SVGSVGElement>, 'name'> {
  name: IconName;
  size?: number;
}

export function Icon({ name, size = 18, strokeWidth = 1.7, ...rest }: IconProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={strokeWidth}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
      {...rest}
    >
      {ICONS[name]}
    </svg>
  );
}
