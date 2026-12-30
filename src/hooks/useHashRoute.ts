import { useEffect, useState } from 'react';

export type RouteId = 'laboratory' | 'experiments' | 'compare' | 'learn';

export const NAV_ITEMS: readonly { id: RouteId; label: string; title: string }[] = [
  { id: 'laboratory', label: 'Laboratory', title: 'Perceptron — Laboratory' },
  { id: 'experiments', label: 'Experiments', title: 'Perceptron — Experiments' },
  { id: 'compare', label: 'Compare', title: 'Perceptron — Model comparison' },
  { id: 'learn', label: 'Learn', title: 'Perceptron — Learn' },
];

const ROUTE_IDS: readonly RouteId[] = ['laboratory', 'experiments', 'compare', 'learn'];

/**
 * `#/laboratory`, `#/laboratory/network`, and `#/compare?x=1` all resolve to
 * their first path segment; anything unknown falls back to the Laboratory.
 */
export function parseRoute(hash: string): RouteId {
  const cleaned = hash.replace(/^#\/?/, '').split('?')[0].split('/')[0].toLowerCase();
  return (ROUTE_IDS as readonly string[]).includes(cleaned) ? (cleaned as RouteId) : 'laboratory';
}

/**
 * Tiny hash-based router (#/laboratory, #/experiments, #/learn).
 * Hash routes keep deep links working on any static host without rewrites.
 */
export function useHashRoute(): RouteId {
  const [route, setRoute] = useState<RouteId>(() => parseRoute(window.location.hash));

  useEffect(() => {
    const handleHashChange = () => setRoute(parseRoute(window.location.hash));
    window.addEventListener('hashchange', handleHashChange);
    return () => window.removeEventListener('hashchange', handleHashChange);
  }, []);

  return route;
}
