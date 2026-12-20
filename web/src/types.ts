// Mirrors the response models in api/fast.py.

export type ViralSource = "points" | "model";

export interface StorySummary {
  id: string;
  title: string | null;
  url: string | null;
  /** Points when the story was last fetched. */
  points: number;
  /** Posting time, Unix seconds (UTC). */
  created_at_i: number;
  /** Model score in [0, 1]: ranks stories well but is not a calibrated chance. */
  probability: number;
  viral: boolean;
  /** "points" if settled and judged on real points, "model" if fresh. */
  viral_source: ViralSource;
}

export interface Prediction {
  probability: number;
  /** Log-odds every explanation starts from. */
  base_value: number;
  /** Contribution of each model input, in log-odds. */
  shap: Record<string, number>;
}

export interface StoryDetail extends StorySummary {
  prediction: Prediction;
}

export interface AskResponse {
  answer: string;
  /** Most similar first. */
  sources: StorySummary[];
  /** When a saved answer was recorded (ISO 8601); null if it was generated for this request. */
  recorded_at?: string | null;
}
