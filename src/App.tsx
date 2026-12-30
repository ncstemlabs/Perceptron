import { useEffect, useRef, useState } from 'react';
import { AboutDialog } from './components/layout/AboutDialog';
import { Footer } from './components/layout/Footer';
import { Header } from './components/layout/Header';
import { NAV_ITEMS, useHashRoute } from './hooks/useHashRoute';
import { useTheme } from './hooks/useTheme';
import { ComparePage } from './pages/ComparePage';
import { ExperimentsPage } from './pages/ExperimentsPage';
import { LaboratoryPage } from './pages/LaboratoryPage';
import { LearnPage } from './pages/LearnPage';
import { LabProvider } from './state/labState';

export default function App() {
  const { theme, toggleTheme } = useTheme();
  const route = useHashRoute();
  const [aboutOpen, setAboutOpen] = useState(false);
  const mainRef = useRef<HTMLElement>(null);

  useEffect(() => {
    document.title = NAV_ITEMS.find((item) => item.id === route)?.title ?? 'Perceptron';
    window.scrollTo(0, 0);
  }, [route]);

  return (
    <LabProvider>
      <div className="app-shell">
        <button type="button" className="skip-link" onClick={() => mainRef.current?.focus()}>
          Skip to content
        </button>

        <Header
          route={route}
          theme={theme}
          onToggleTheme={toggleTheme}
          onOpenAbout={() => setAboutOpen(true)}
        />

        <main id="main" className="app-main" ref={mainRef} tabIndex={-1}>
          {route === 'laboratory' && <LaboratoryPage />}
          {route === 'experiments' && <ExperimentsPage />}
          {route === 'compare' && <ComparePage />}
          {route === 'learn' && <LearnPage />}
        </main>

        <Footer />
        <AboutDialog open={aboutOpen} onClose={() => setAboutOpen(false)} />
      </div>
    </LabProvider>
  );
}
