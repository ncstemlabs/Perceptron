import { useEffect, useState } from 'react';

export type RouteId = 'laboratory' | 'experiments' | 'learn';

export const NAV_ITEMS: readonly { id: RouteId; label: string; title: string }[] = [
  { id: 'laboratory', label: 'Laboratory', title: 'Perceptron — Laboratory' },
  { id: 'experiments', label: 'Experiments', title: 'Perceptron — Experiments' },
  { id: 'learn', label: 'Learn', title: 'Perceptron — Learn' },
];

const ROUTE_IDS: readonly RouteId[] = ['laboratory', 'experiments', 'learn'];

export function parseRoute(hash: string): RouteId {
  const cleaned = hash.replace(/^#\/?/, '').split('/')[0].toLowerCase();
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
