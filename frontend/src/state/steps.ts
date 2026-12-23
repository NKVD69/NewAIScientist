import type { useSession } from './session';

export interface Step {
  path: string;
  name: string;
  done: boolean;
  /** Why the step cannot start yet, or an empty string. */
  blocked: string;
  info: string;
}

export const count = (n: number, singular: string, plural = `${singular}s`) =>
  `${n} ${n > 1 ? plural : singular}`;

export const getSteps = (s: ReturnType<typeof useSession>): Step[] => {
  const questions = s.scoping.research_questions.length;
  const protocols = Object.keys(s.results.protocols).length;
  const analyses = Object.keys(s.results.analyses).length;
  const ranked = s.hypotheses.length > 0 && s.hypotheses.every((h) => h.rating_matches > 0);
  const noGoal = s.goal ? '' : "Définissez d'abord votre objectif";
  const noHypothesis = noGoal || (s.hypotheses.length ? '' : "Générez d'abord des hypothèses");

  const step = (path: string, name: string, done: boolean, blocked: string, result: string, todo: string): Step =>
    ({ path, name, done, blocked: done ? '' : blocked, info: done ? result : blocked || todo });

  return [
    step('/scoping', 'Cadrage', questions > 0, noGoal,
      count(questions, 'question formulée', 'questions formulées'), 'Repérer les questions ouvertes'),
    step('/literature', 'Littérature', s.papers.length > 0, noGoal,
      count(s.papers.length, 'article trouvé', 'articles trouvés'), 'Chercher les articles utiles'),
    step('/hypotheses', 'Hypothèses', s.hypotheses.length > 0, noGoal,
      ranked
        ? count(s.hypotheses.length, 'hypothèse classée', 'hypothèses classées')
        : count(s.hypotheses.length, 'hypothèse à classer', 'hypothèses à classer'), 'Générer et classer des hypothèses'),
    step('/protocol', 'Protocole', protocols > 0, noHypothesis,
      count(protocols, 'protocole conçu', 'protocoles conçus'), "Concevoir l'expérience"),
    step('/analysis', 'Analyse', analyses > 0, noHypothesis,
      count(analyses, 'hypothèse testée', 'hypothèses testées'), 'Déposer un fichier CSV ou TSV'),
    step('/writing', 'Rédaction', !!s.results.manuscript, noHypothesis,
      'Manuscrit rédigé', 'Rédiger le manuscrit'),
  ];
};
