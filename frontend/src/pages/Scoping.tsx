import React from 'react';
import { workflowApi } from '../services/api';
import { useSession } from '../state/session';
import { Actions, Blocked, Button, NextStep, PageHeader } from '../components/ui';

const TYPES: Record<string, string> = {
  descriptive: 'Descriptive', correlational: 'Corrélation', causal: 'Causale', exploratory: 'Exploratoire',
};
const outOfTen = (score: number) => `${Math.round(score * 10)}/10`;

const List = ({ title, items }: { title: string; items?: string[] }) => (
  items?.length ? (
    <section className="space-y-2">
      <h2 className="text-xl font-bold">{title}</h2>
      <ul className="max-w-[70ch] list-disc space-y-2 pl-5">{items.map((item, i) => <li key={i}>{item}</li>)}</ul>
    </section>
  ) : null
);

const Scoping = () => {
  const { goal, scoping, papers, run, running } = useSession();
  const { state_of_art: soa, research_questions: questions, conceptual_framework: framework } = scoping;
  const done = questions.length > 0;
  const start = () => run('Cadrage de la recherche', workflowApi.runScoping);

  return (
    <>
      <PageHeader title={done ? 'Les questions encore ouvertes' : 'Où en est la connaissance ?'}>
        {done
          ? 'Les notes sont une estimation du modèle de langage, pas une mesure.'
          : "Le modèle résume ce qui est établi, repère les lacunes et en tire des questions de recherche."}
        {!done && papers.length === 0 && " Sans article dans la session, il s'appuie sur ses seules connaissances ; vous pourrez relancer le cadrage après la littérature."}
      </PageHeader>
      {!goal && <Blocked reason="Il faut d'abord un objectif de recherche" to="/" label="Définir l'objectif" />}

      {done && (
        <>
          <ol className="space-y-3">
            {questions.map((q) => (
              <li key={q.id} className="panel space-y-2">
                <p className="text-lg font-semibold leading-snug">{q.question}</p>
                <p className="flex flex-wrap gap-x-5 gap-y-1 text-sm text-muted">
                  <span>{TYPES[q.type] ?? q.type}</span>
                  <span>Nouveauté {outOfTen(q.novelty_score)}</span>
                  <span>Impact {outOfTen(q.impact_score)}</span>
                  <span>Faisabilité {outOfTen(q.feasibility_score)}</span>
                </p>
              </li>
            ))}
          </ol>
          <List title="Lacunes repérées" items={soa.gaps} />
          <List title="Contradictions" items={soa.contradictions} />
          <List title="Ce qui est établi" items={soa.known_facts} />
          {!!(framework.edges?.length || framework.narrative) && (
            <section className="space-y-2">
              <h2 className="text-xl font-bold">Liens supposés entre les variables</h2>
              {framework.narrative && <p className="max-w-[70ch]">{framework.narrative}</p>}
              <ul className="space-y-1">
                {framework.edges?.map((edge, i) => (
                  <li key={i}>
                    <strong>{edge.from}</strong> → <strong>{edge.to}</strong>
                    {edge.relationship && <span className="text-muted"> ({edge.relationship})</span>}
                  </li>
                ))}
              </ul>
            </section>
          )}
        </>
      )}

      {goal && (
        <Actions main={done
          ? <NextStep to="/literature">Continuer : littérature</NextStep>
          : <Button onClick={start} disabled={!!running}>Lancer le cadrage</Button>}>
          {done && <Button secondary onClick={start} disabled={!!running}>Relancer le cadrage</Button>}
        </Actions>
      )}
    </>
  );
};

export default Scoping;
