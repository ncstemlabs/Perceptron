import { useEffect, useState } from 'react';

/**
 * Increments whenever `data-theme` on <html> changes. Canvas drawings cannot
 * follow CSS variables on their own, so they include this value in their
 * redraw dependencies.
 */
export function useThemeVersion(): number {
  const [version, setVersion] = useState(0);

  useEffect(() => {
    const root = document.documentElement;
    let current = root.dataset.theme;
    const observer = new MutationObserver(() => {
      if (root.dataset.theme !== current) {
        current = root.dataset.theme;
        setVersion((value) => value + 1);
      }
    });
    observer.observe(root, { attributes: true, attributeFilter: ['data-theme'] });
    return () => observer.disconnect();
  }, []);

  return version;
}
