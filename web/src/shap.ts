import { featureLabel, plural } from "./format";
import type { Prediction } from "./types";

export interface ShapRow {
  /** Model input name, or null for the "other inputs" row. */
  name: string | null;
  label: string;
  /** Contribution in log-odds; positive pushes toward viral. */
  value: number;
}

/** Inputs sorted by absolute contribution (then name, for a stable order). */
export function sortedContributions(shap: Record<string, number>): ShapRow[] {
  return Object.entries(shap)
    .map(([name, value]) => ({ name, label: featureLabel(name), value }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value) || a.name.localeCompare(b.name));
}

/** The `top` largest contributions, then one row summing the rest (if any are left). */
export function topContributions(shap: Record<string, number>, top: number): ShapRow[] {
  const sorted = sortedContributions(shap);
  if (sorted.length <= top) return sorted;
  const rest = sorted.slice(top);
  return [
    ...sorted.slice(0, top),
    {
      name: null,
      label: `${plural(rest.length, "other feature")} combined`,
      value: rest.reduce((sum, row) => sum + row.value, 0),
    },
  ];
}

/** base_value + sum(shap): the story's log-odds. Its sigmoid is the probability. */
export function finalLogOdds(prediction: Prediction): number {
  return Object.values(prediction.shap).reduce((sum, value) => sum + value, prediction.base_value);
}
