import { NAV_ITEMS, type RouteId } from '../../hooks/useHashRoute';
import type { Theme } from '../../hooks/useTheme';
import { BrandMark } from '../brand/BrandMark';
import { Icon } from '../icons/Icon';

interface HeaderProps {
  route: RouteId;
  theme: Theme;
  onToggleTheme: () => void;
  onOpenAbout: () => void;
}

export function Header({ route, theme, onToggleTheme, onOpenAbout }: HeaderProps) {
  const themeActionLabel = theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';

  return (
    <header className="site-header">
      <div className="container header-inner">
        <a className="brand" href="#/laboratory" aria-label="Perceptron — Laboratory">
          <BrandMark />
          <span className="brand-text">
            <span className="brand-name">Perceptron</span>
            <span className="brand-divider" aria-hidden="true" />
            <span className="brand-sub">Interactive Machine Learning Laboratory</span>
          </span>
        </a>

        <nav className="site-nav" aria-label="Primary">
          {NAV_ITEMS.map((item) => (
            <a
              key={item.id}
              href={`#/${item.id}`}
              className="nav-link"
              aria-current={route === item.id ? 'page' : undefined}
            >
              {item.label}
            </a>
          ))}
        </nav>

        <div className="header-actions">
          <button
            type="button"
            className="header-btn header-btn--icon"
            onClick={onToggleTheme}
            aria-label={themeActionLabel}
            title={themeActionLabel}
          >
            <Icon name={theme === 'dark' ? 'moon' : 'sun'} size={17} />
          </button>
          <button
            type="button"
            className="header-btn about-btn"
            onClick={onOpenAbout}
            aria-label="About and help"
            title="About and help"
          >
            <Icon name="help" size={17} />
            <span className="about-btn-label">About</span>
          </button>
        </div>
      </div>
    </header>
  );
}
