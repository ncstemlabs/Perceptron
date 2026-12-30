import type { ReactNode } from 'react';

export type BadgeTone = 'ready' | 'pending' | 'idle' | 'planned' | 'active';

export function StatusBadge({ tone, children }: { tone: BadgeTone; children: ReactNode }) {
  return (
    <span className={`badge badge--${tone}`}>
      <span className="badge-dot" aria-hidden="true" />
      {children}
    </span>
  );
}
