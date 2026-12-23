import React from 'react';
import { workflowApi } from '../services/api';
import { useSession } from '../state/session';
import { count } from '../state/steps';
import { Actions, Blocked, Button, NextStep, PageHeader, RatingBar, Warning } from '../components/ui';

const NOVELTY: Record<string, string> = {
  low: 'Nouveauté faible', medium: 'Nouveauté moyenne', high: 'Nouveauté élevée',
  very_high: 'Nouveauté très élevée',
};

const Hypotheses = () => {
  const { goal, papers, hypotheses, selectedId, select, run, running } = useSession();
  const done = hypotheses.length > 0;
  const ranked = hypotheses.some((h) => h.rating_matches > 0);
  const waiting = hypotheses.filter((h) => h.rating_matches === 0).length;

  const generate = () => run("Génération d'hypothèses", () => workflowApi.runHypotheses(5));
  const rank = () => run('Relecture et classement', async () => {
    await workflowApi.runReview();
    await workflowApi.runTournament();
  });
  const evolve = () => run('Évolution des meilleures hypothèses', workflowApi.runEvolution);

  return (
    <>
      <PageHeader title={done ? 'Quelle hypothèse voulez-vous tester ?' : 'Quelles hypothèses explorer ?'}>
        {ranked
          ? "Un tournoi a comparé les hypothèses deux à deux. La barre montre où se situe le niveau de chacune ; plus elle est longue, moins on en est sûr."
          : done
            ? hypotheses.length === 1 ? "Il faut au moins deux hypothèses pour les classer." : "Ces hypothèses n'ont pas encore été comparées : leur ordre ne veut rien dire."
            : "Le modèle propose cinq hypothèses à partir de votre objectif et des articles trouvés."}
      </PageHeader>

      {!goal && <Blocked reason="Il faut d'abord un objectif de recherche" to="/" label="Définir l'objectif" />}
      {goal && !done && papers.length === 0 && (
        <Warning>Aucun article dans la session : les hypothèses ne s'appuieraient sur aucune source.</Warning>
      )}
      {hypotheses.some((h) => h.generation_method.startsWith('simulated')) && (
        <Warning>
          Le modèle de langage n'a pas répondu : certaines hypothèses sont des textes génériques, sans valeur scientifique. Vérifiez la connexion au modèle, puis relancez la génération.
        </Warning>
      )}
      {ranked && waiting > 0 && (
        <Warning>{count(waiting, "hypothèse n'a pas encore été comparée", "hypothèses n'ont pas encore été comparées")}. Relancez le classement.</Warning>
      )}

      {done && (
        <fieldset className="space-y-3">
          <legend className="sr-only">Hypothèse à tester</legend>
          {hypotheses.map((h) => (
            <div key={h.id} className={`rounded-xl border-2 bg-panel ${h.id === selectedId ? 'border-accent' : 'border-line'}`}>
              <label className="flex gap-4 p-4 sm:p-5">
                <input type="radio" name="hypothesis" className="mt-1 size-5 flex-none accent-accent"
                  checked={h.id === selectedId} onChange={() => select(h.id)} />
                <span className="grid min-w-0 flex-1 gap-3 md:grid-cols-[minmax(0,1fr)_15rem] md:gap-6">
                  <span>
                    <span className="block text-lg font-semibold leading-snug">{h.title || 'Hypothèse sans titre'}</span>
                    <span className="block text-sm text-muted">
                      {[
                        count(h.testable_predictions.length, 'prédiction'),
                        h.num_reviews ? count(h.num_reviews, 'relecture') : 'Pas encore relue',
                        NOVELTY[h.novelty_level],
                      ].filter(Boolean).join(' · ')}
                    </span>
                  </span>
                  <RatingBar hypothesis={h} all={hypotheses.filter((x) => x.rating_matches > 0)} />
                </span>
              </label>
              <details className="border-t border-line px-4 sm:px-5">
                <summary className="link flex min-h-11 items-center">Détails</summary>
                <div className="max-w-[70ch] space-y-3 pb-4">
                  <p>{h.description}</p>
                  {h.mechanism && <p><strong>Mécanisme.</strong> {h.mechanism}</p>}
                  {h.testable_predictions.length > 0 && (
                    <>
                      <p className="font-bold">Prédictions à vérifier</p>
                      <ul className="list-disc space-y-1 pl-5">{h.testable_predictions.map((p, i) => <li key={i}>{p}</li>)}</ul>
                    </>
                  )}
                </div>
              </details>
            </div>
          ))}
        </fieldset>
      )}
      {ranked && (
        <p className="text-muted">L'ordre suit le niveau minimal, pour qu'une victoire chanceuse ne suffise pas à passer en tête.</p>
      )}

      {goal && (
        <Actions main={!done
          ? <Button onClick={generate} disabled={!!running}>Générer des hypothèses</Button>
          : ranked || hypotheses.length === 1
            ? <NextStep to="/protocol">Continuer avec cette hypothèse</NextStep>
            : <Button onClick={rank} disabled={!!running}>Relire et classer</Button>}>
          {ranked && <Button secondary onClick={rank} disabled={!!running}>Relancer le classement</Button>}
          {ranked && <Button secondary onClick={evolve} disabled={!!running}>Faire évoluer les meilleures</Button>}
          {done && <Button secondary onClick={generate} disabled={!!running}>En générer d'autres</Button>}
        </Actions>
      )}
      {hypotheses.length > 1 && !ranked && (
        <p className="text-muted">Le classement interroge le modèle de nombreuses fois : comptez plusieurs minutes, et un coût si votre modèle est payant.</p>
      )}
    </>
  );
};

export default Hypotheses;
