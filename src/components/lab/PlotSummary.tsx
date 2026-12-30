import { countByClass, type DatasetSample } from '../../datasets';
import { useTraining } from '../../state/labState';

/**
 * Point counts and the train/test split. Kept in its own component so the
 * dataset panel does not re-render on every training frame.
 */
export function PlotSummary({ samples }: { samples: DatasetSample[] }) {
  const { trainData, testData } = useTraining();
  const counts = countByClass(samples);
  return (
    <span className="plot-count">
      {counts.zero} + {counts.one} pts · {trainData.length} train · {testData.length} test
    </span>
  );
}
