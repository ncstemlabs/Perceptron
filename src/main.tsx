import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './styles/fonts.css';
import './styles/tokens.css';
import './styles/base.css';
import './styles/layout.css';
import './styles/primitives.css';
import './styles/controls.css';
import './styles/lab.css';
import './styles/dataset.css';
import './styles/network.css';
import './styles/training.css';
import './styles/analytics.css';
import './styles/dialog.css';
import './styles/experiments.css';
import './styles/learn.css';
import './styles/compare.css';
import App from './App';
import { ErrorBoundary } from './components/ui/ErrorBoundary';

const container = document.getElementById('root');
if (!container) {
  throw new Error('Root element #root was not found.');
}

createRoot(container).render(
  <StrictMode>
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
  </StrictMode>,
);
