import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { workflowApi } from '../services/api';
import { useSession } from '../state/session';
import { getSteps } from '../state/steps';
import { Actions, Button, NextStep, PageHeader, Warning } from '../components/ui';

const DOMAINS = [
  ['Biomedicine', 'Biomédecine'], ['Physics', 'Physique'],
  ['Computer Science', 'Informatique'], ['Chemistry', 'Chimie'],
];

const Goal = () => {
  const session = useSession();
  const { goal, run, running, hypotheses, papers } = session;
  const navigate = useNavigate();
  const [editing, setEditing] = useState(!goal);
  const [draft, setDraft] = useState({
    title: goal?.title ?? '', description: goal?.description ?? '', domain: goal?.domain || 'Biomedicine',
  });
  const next = getSteps(session).find((step) => !step.done);

  const save = async (e: React.FormEvent) => {
    e.preventDefault();
    const isNew = !goal;
    if (await run("Enregistrement de l'objectif", () => workflowApi.initializeGoal(draft))) {
      setEditing(false);
      if (isNew) navigate('/scoping');
    }
  };

  if (goal && !editing) {
    return (
      <>
        <PageHeader title={goal.title}>{goal.description || 'Aucune description.'}</PageHeader>
        <Actions main={next
          ? <NextStep to={next.path}>Continuer : {next.name.toLowerCase()}</NextStep>
          : <NextStep to="/writing">Lire le manuscrit</NextStep>}>
          <Button secondary onClick={() => setEditing(true)} disabled={!!running}>Modifier l'objectif</Button>
        </Actions>
      </>
    );
  }

  return (
    <form onSubmit={save} className="max-w-2xl space-y-6">
      <PageHeader title="Que cherchez-vous à comprendre ?">
        Votre objectif oriente la recherche d'articles, les hypothèses et la rédaction.
      </PageHeader>
      <div>
        <label htmlFor="title" className="mb-1 block font-semibold">Titre</label>
        <input id="title" required className="field" value={draft.title}
          onChange={(e) => setDraft({ ...draft, title: e.target.value })}
          placeholder="Inhibition de la voie TLR4 dans la neuro-inflammation" />
      </div>
      <div>
        <label htmlFor="description" className="mb-1 block font-semibold">Description</label>
        <textarea id="description" rows={5} className="field" value={draft.description} aria-describedby="description-help"
          onChange={(e) => setDraft({ ...draft, description: e.target.value })} />
        <p id="description-help" className="mt-1 text-sm text-muted">
          Ce que l'on sait déjà, ce qui manque, et ce que vous voulez démontrer ou écarter.
        </p>
      </div>
      <div>
        <label htmlFor="domain" className="mb-1 block font-semibold">Domaine</label>
        <select id="domain" className="field" value={draft.domain}
          onChange={(e) => setDraft({ ...draft, domain: e.target.value })}>
          {!DOMAINS.some(([value]) => value === draft.domain) && <option>{draft.domain}</option>}
          {DOMAINS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
        </select>
      </div>
      {(hypotheses.length > 0 || papers.length > 0) && (
        <Warning>
          Les articles et les hypothèses déjà obtenus restent dans la session. Pour un autre sujet, redémarrez d'abord le serveur : cela efface la session.
        </Warning>
      )}
      <Actions main={(
        <Button type="submit" disabled={!!running || !draft.title.trim()}>{goal ? "Enregistrer l'objectif" : 'Commencer la recherche'}</Button>
      )}>
        {goal && <Button secondary onClick={() => setEditing(false)}>Annuler</Button>}
      </Actions>
    </form>
  );
};

export default Goal;
