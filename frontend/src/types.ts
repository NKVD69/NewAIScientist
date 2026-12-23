export interface SessionState {
  goal: { title: string; description: string; domain: string } | null;
}

export interface Hypothesis {
  id: string;
  title: string;
  description: string;
  mechanism: string;
  elo_rating: number;
  rating_sigma: number;
  rating_conservative: number;
  rating_matches: number;
  novelty_level: string;
  testable_predictions: string[];
  num_reviews: number;
  generation_method: string;
}

export interface Paper {
  title: string;
  summary?: string;
  authors?: string[] | string;
  published?: string;
  url?: string;
  source?: string;
}

export interface Question {
  id: string;
  question: string;
  type: string;
  novelty_score: number;
  impact_score: number;
  feasibility_score: number;
}

export interface Scoping {
  state_of_art: { known_facts?: string[]; gaps?: string[]; contradictions?: string[]; summary?: string };
  research_questions: Question[];
  // Raw model output: any key can be missing.
  conceptual_framework: {
    variables?: { name: string; type?: string }[];
    edges?: { from: string; to: string; relationship?: string }[];
    narrative?: string;
  };
}

export interface Protocol {
  title: string;
  variables: { name: string; role: string; unit: string }[];
  experimental_groups: string[];
  control_group: string;
  procedure_steps: string[];
  sample_size: number;
  statistical_tests: string[];
  alpha_level: number;
  code: string;
}

export interface TestResult {
  test_name: string;
  statistic_name: string;
  statistic_value: number | null;
  p_value: number;
  p_adjusted: number;
  significant: boolean;
  interpretation: string;
  correction: string;
  alpha: number;
  n: number;
  effect_name: string;
  effect_size: number | null;
  ci_low: number | null;
  ci_high: number | null;
  warnings: string[];
}

export interface Analysis {
  dataset: string;
  results: TestResult[];
  skipped: string[];
  interpretation: string;
}

export interface Manuscript {
  title: string;
  sections: Record<string, { content: string; computed_results: string[] }>;
  references: (Paper & { year?: string; journal?: string })[];
}

export interface Results {
  protocols: Record<string, Protocol>;
  analyses: Record<string, Analysis>;
  manuscript: Manuscript | null;
}
