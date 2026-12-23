import React from 'react';
import { workflowApi } from '../services/api';
import { useSession } from '../state/session';
import { saveFile } from '../utils/download';
import { Actions, Blocked, Button, PageHeader, Warning } from '../components/ui';

const SECTIONS = [
  ['abstract', 'Résumé'], ['introduction', 'Introduction'], ['methods', 'Méthodes'],
  ['results', 'Résultats'], ['discussion', 'Discussion'], ['conclusion', 'Conclusion'],
];

const Writing = () => {
  const { hypotheses, results, run, running } = useSession();
  const { manuscript, analyses } = results;
  const best = hypotheses[0];
  const tested = Object.values(analyses).some((a) => a.results.length > 0);

  const draft = () => run('Rédaction du manuscrit', workflowApi.runWriting);
  const download = (format: 'docx' | 'tex') => run('Téléchargement du manuscrit', async () => {
    const { data } = await workflowApi.downloadManuscript(format);
    saveFile(data, `manuscrit.${format}`);
  });

  return (
    <>
      <PageHeader title={manuscript ? 'Votre manuscrit' : 'Prêt à rédiger ?'}>
        {manuscript
          ? "Rédigé par le modèle de langage : comparez chaque affirmation aux résultats calculés et aux articles avant de le diffuser."
          : best && `Le manuscrit portera sur l'hypothèse en tête du classement : « ${best.title} ».`}
      </PageHeader>

      {!best && !manuscript && <Blocked reason="Il faut d'abord des hypothèses" to="/hypotheses" label="Aller aux hypothèses" />}
      {best && !tested && <Warning>Aucun test statistique n'a été fait : la section Résultats le dira.</Warning>}

      {manuscript && (
        <>
          <nav aria-label="Sections du manuscrit" className="flex flex-wrap gap-x-5">
            {SECTIONS.map(([id, label]) => <a key={id} href={`#${id}`} className="link inline-flex min-h-11 items-center">{label}</a>)}
            <a href="#references" className="link inline-flex min-h-11 items-center">Références</a>
          </nav>
          <article className="panel space-y-8 sm:p-10">
            <h2 className="text-2xl font-bold leading-tight text-balance">{manuscript.title}</h2>
            {SECTIONS.map(([id, label]) => {
              const section = manuscript.sections[id];
              return (
                <section key={id} id={id} className="max-w-[68ch] scroll-mt-4 space-y-3">
                  <h3 className="text-xl font-bold">{label}</h3>
                  <p className="whitespace-pre-line leading-relaxed">{section?.content || 'Section vide.'}</p>
                  {section?.computed_results?.length > 0 && (
                    <div className="space-y-2 rounded-lg bg-ground p-4">
                      <h4 className="font-bold">Résultats calculés</h4>
                      <ul className="list-disc space-y-2 pl-5">{section.computed_results.map((line, i) => <li key={i}>{line}</li>)}</ul>
                    </div>
                  )}
                </section>
              );
            })}
            <section id="references" className="max-w-[68ch] scroll-mt-4 space-y-3">
              <h3 className="text-xl font-bold">Références</h3>
              {!manuscript.references.length && <p>Aucune référence.</p>}
              <ol className="list-decimal space-y-2 pl-6">
                {manuscript.references.map((ref, i) => {
                  const authors = Array.isArray(ref.authors) ? ref.authors.join(', ') : ref.authors;
                  const year = ref.year ?? ref.published?.match(/\d{4}/)?.[0];
                  return <li key={i}>{[authors, year, ref.title, ref.journal].filter(Boolean).join('. ')}.</li>;
                })}
              </ol>
            </section>
          </article>
        </>
      )}

      {best && (
        <Actions main={manuscript
          ? <Button onClick={() => download('docx')} disabled={!!running}>Télécharger en Word</Button>
          : <Button onClick={draft} disabled={!!running}>Rédiger le manuscrit</Button>}>
          {manuscript && <Button secondary onClick={() => download('tex')} disabled={!!running}>Télécharger en LaTeX</Button>}
          {manuscript && <Button secondary onClick={draft} disabled={!!running}>Rédiger à nouveau</Button>}
        </Actions>
      )}
    </>
  );
};

export default Writing;
