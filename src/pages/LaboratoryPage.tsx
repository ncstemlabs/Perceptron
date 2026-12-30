import { AnalyticsPanel } from '../components/lab/AnalyticsPanel';
import { DatasetPanel } from '../components/lab/DatasetPanel';
import { NetworkPanel } from '../components/lab/NetworkPanel';
import { TrainingPanel } from '../components/lab/TrainingPanel';
import { architectureSignature } from '../engine';
import { useLab, useTraining } from '../state/labState';
import {
  TRAINING_STATUS_META,
  sectionTrainingStatus,
  type StatusTone,
} from '../state/trainingStatus';

interface SectionLink {
  id: string;
  num: string;
  label: string;
  value: string;
  tone: StatusTone;
}

function jumpToSection(id: string) {
  const target = document.getElementById(id);
  if (!target) return;
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  target.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'start' });
  const heading = target.querySelector('h2');
  heading?.focus({ preventScroll: true });
}

export function LaboratoryPage() {
  const { state } = useLab();
  const { snapshot } = useTraining();

  const training = sectionTrainingStatus(snapshot);
  const analyticsValue = snapshot.latest
    ? `Test ${(snapshot.latest.testAccuracy * 100).toFixed(1)}%`
    : 'No data yet';

  const sections: SectionLink[] = [
    { id: 'dataset', num: '01', label: 'Data', value: `${state.samples} pts`, tone: 'ready' },
    {
      id: 'network',
      num: '02',
      label: 'Architecture',
      value: architectureSignature(state.architecture),
      tone: 'ready',
    },
    {
      id: 'training',
      num: '03',
      label: 'Training',
      value: training.label,
      tone: snapshot.warning ? 'pending' : training.tone,
    },
    {
      id: 'analytics',
      num: '04',
      label: 'Analytics',
      value: analyticsValue,
      tone: snapshot.latest ? TRAINING_STATUS_META[snapshot.status].tone : 'idle',
    },
  ];

  return (
    <div className="container page lab-page">
      <header className="page-head">
        <p className="eyebrow">Phase 3 · Scientific visualisations</p>
        <h1 className="page-title">Laboratory</h1>
        <p className="page-lead">
          Choose a dataset, shape the network, and train it with real backpropagation. Watch the
          decision boundary, live activations, and measured metrics change as it learns. Use the
          section bar to jump straight to any step.
        </p>
      </header>

      <nav className="lab-nav" aria-label="Laboratory sections">
        {sections.map((section) => (
          <button
            key={section.id}
            type="button"
            className="lab-nav-item"
            onClick={() => jumpToSection(section.id)}
          >
            <span className={`status-dot status-dot--${section.tone}`} aria-hidden="true" />
            <span className="lab-nav-num">{section.num}</span>
            <span className="lab-nav-label">{section.label}</span>
            <span className="lab-nav-val">{section.value}</span>
          </button>
        ))}
      </nav>

      <div className="lab-grid">
        <DatasetPanel />
        <NetworkPanel />
        <TrainingPanel />
        <AnalyticsPanel />
      </div>
    </div>
  );
}
