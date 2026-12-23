import React, { useState } from 'react';
import { workflowApi } from '../services/api';
import { useSession } from '../state/session';
import { count } from '../state/steps';
import { Actions, Blocked, Button, NextStep, PageHeader } from '../components/ui';

const SOURCES = [
  ['arxiv', 'arXiv'], ['pubmed', 'PubMed'], ['clinicaltrials', 'ClinicalTrials'], ['biorxiv', 'bioRxiv'],
];

const authorLine = (authors?: string[] | string) => {
  if (!authors?.length) return 'Auteurs inconnus';
  if (typeof authors === 'string') return authors;
  return authors.length > 4 ? `${authors.slice(0, 3).join(', ')} et ${authors.length - 3} autres` : authors.join(', ');
};

const Literature = () => {
  const { goal, papers, run, running } = useSession();
  const [sources, setSources] = useState(['arxiv', 'pubmed']);
  const [maxResults, setMaxResults] = useState(10);
  const [searched, setSearched] = useState(false);
  const done = papers.length > 0;

  const search = async () => {
    setSearched(false);
    setSearched(await run("Recherche d'articles", () => workflowApi.runLiterature(maxResults, sources)));
  };

  return (
    <>
      <PageHeader title={done ? count(papers.length, 'article trouvé', 'articles trouvés') : 'Quels articles consulter ?'}>
        Les hypothèses s'appuieront sur ces articles. Une nouvelle recherche remplace la liste actuelle.
      </PageHeader>
      {!goal ? <Blocked reason="Il faut d'abord un objectif de recherche" to="/" label="Définir l'objectif" /> : (
        <>
          <div className="panel flex flex-wrap gap-x-10 gap-y-5">
            <fieldset>
              <legend className="mb-1 font-semibold">Bases à interroger</legend>
              <div className="flex flex-wrap gap-x-6">
                {SOURCES.map(([value, label]) => (
                  <label key={value} className="flex min-h-11 items-center gap-2">
                    <input type="checkbox" className="size-5 accent-accent" checked={sources.includes(value)}
                      onChange={(e) => setSources(e.target.checked ? [...sources, value] : sources.filter((s) => s !== value))} />
                    {label}
                  </label>
                ))}
              </div>
            </fieldset>
            <div>
              <label htmlFor="max" className="mb-1 block font-semibold">Articles au maximum</label>
              <select id="max" className="field" value={maxResults} onChange={(e) => setMaxResults(Number(e.target.value))}>
                {[5, 10, 20, 50].map((n) => <option key={n}>{n}</option>)}
              </select>
            </div>
          </div>

          {searched && !done && !running && (
            <p role="status" className="panel">Aucun article trouvé. Essayez d'autres bases, ou précisez votre objectif.</p>
          )}

          {done && (
            <ul className="divide-y divide-line">
              {papers.map((paper, i) => (
                <li key={i} className="space-y-1 py-5 first:pt-0">
                  <h2 className="text-lg font-semibold leading-snug">
                    {/^https?:/.test(paper.url ?? '')
                      ? <a href={paper.url} target="_blank" rel="noreferrer" className="hover:underline">{paper.title}</a>
                      : paper.title}
                  </h2>
                  <p className="text-sm text-muted">
                    {[authorLine(paper.authors), paper.published, paper.source].filter(Boolean).join(' · ')}
                  </p>
                  {paper.summary && (
                    <details>
                      <summary className="link inline-flex min-h-11 items-center">Résumé</summary>
                      <p className="max-w-[70ch] pb-2">{paper.summary}</p>
                    </details>
                  )}
                </li>
              ))}
            </ul>
          )}

          <Actions main={done
            ? <NextStep to="/hypotheses">Continuer : hypothèses</NextStep>
            : <Button onClick={search} disabled={!!running || !sources.length}>Chercher des articles</Button>}>
            {done && <Button secondary onClick={search} disabled={!!running || !sources.length}>Relancer la recherche</Button>}
          </Actions>
        </>
      )}
    </>
  );
};

export default Literature;
