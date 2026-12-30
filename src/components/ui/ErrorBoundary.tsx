import { Component, type ErrorInfo, type ReactNode } from 'react';

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
}

/**
 * Last-resort fallback so an unexpected render error shows a readable
 * message and a reload action instead of a blank page.
 */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): ErrorBoundaryState {
    return { hasError: true };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    // Keep the failure visible in the local console; nothing leaves the browser.
    console.error('Perceptron failed to render:', error, info.componentStack);
  }

  render() {
    if (!this.state.hasError) {
      return this.props.children;
    }

    return (
      <div className="fatal" role="alert">
        <div className="fatal-card panel">
          <p className="eyebrow">Unexpected error</p>
          <h1 className="fatal-title">Something went wrong in the laboratory.</h1>
          <p className="fatal-copy">
            Everything runs locally, so no data was sent anywhere. Reload the page to start a
            fresh session.
          </p>
          <button type="button" className="btn btn--primary" onClick={() => window.location.reload()}>
            Reload Perceptron
          </button>
        </div>
      </div>
    );
  }
}
