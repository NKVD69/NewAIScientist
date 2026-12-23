import React from 'react';
import { workflowApi } from '../services/api';
import { useSession } from '../state/session';
import type { TestResult } from '../types';
import { Actions, Blocked, HypothesisPicker, NextStep, PageHeader, Warning } from '../components/ui';

const number = (value: number) => value.toLocaleString('fr-FR', { maximumSignificantDigits: 4 });
const pValue = (p: number) => (p < 0.0001 ? 'p < 0,0001' : `p = ${p.toLocaleString('fr-FR', { maximumFractionDigits: 4 })}`);

const Result = ({ result: r, total }: { result: TestResult; total: number }) => (
  <li className="space-y-2 py-5 first:pt-0">
    <h3 className="text-lg font-semibold leading-snug">{r.test_name}</h3>
    <p className="font-semibold">
      {r.significant ? 'Significatif' : 'Non significatif'}, {pValue(r.p_adjusted)}
    </p>
    <p className="max-w-[70ch]">{r.interpretation}</p>
    <p className="text-sm text-muted">
      {[
        `n = ${r.n}`,
        r.statistic_value !== null && `${r.statistic_name} = ${number(r.statistic_value)}`,
        r.effect_size !== null && `${r.effect_name} = ${number(r.effect_size)}`,
        r.ci_low !== null && r.ci_high !== null
          && `intervalle de confiance à ${number(100 * (1 - r.alpha))} % : de ${number(r.ci_low)} à ${number(r.ci_high)}`,
        `seuil ${number(r.alpha)}`,
        r.correction !== 'none' && `correction ${r.correction} pour ${total} tests, ${pValue(r.p_value)} avant correction`,
      ].filter(Boolean).join(' · ')}
    </p>
    {r.warnings.map((warning, i) => <Warning key={i}>{warning}</Warning>)}
  </li>
);

const Analysis = () => {
  const { hypotheses, selectedId, results, run, running } = useSession();
  const analysis = results.analyses[selectedId];

  const analyse = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = ''; // so the same file can be picked again
    if (!file) return;
    run(`Analyse de ${file.name}`, async () => {
      const { data } = await workflowApi.uploadCsv(file);
      await workflowApi.runAnalysis(selectedId, data.path);
    });
  };

  return (
    <>
      <PageHeader title={analysis ? 'Ce que disent vos données' : 'Quelles données confronter ?'}>
        Les statistiques sont calculées sur votre fichier. Le modèle choisit seulement les tests et les colonnes.
      </PageHeader>

      {!hypotheses.length ? <Blocked reason="Il faut d'abord des hypothèses" to="/hypotheses" label="Aller aux hypothèses" /> : (
        <>
          <HypothesisPicker />
          <div className="panel space-y-2">
            <label htmlFor="dataset" className="block font-semibold">{analysis ? 'Analyser un autre fichier' : 'Fichier de données'}</label>
            <input id="dataset" type="file" accept=".csv,.tsv" disabled={!!running} onChange={analyse} aria-describedby="dataset-help"
              className="block w-full max-w-full file:mr-4 file:min-h-12 file:cursor-pointer file:rounded-lg file:border-0 file:bg-accent file:px-5 file:font-semibold file:text-on-accent disabled:opacity-50" />
            <p id="dataset-help" className="text-sm text-muted">CSV ou TSV, une observation indépendante par ligne. L'analyse démarre dès le choix du fichier.</p>
          </div>

          {analysis && (
            <>
              <section className="space-y-4">
                <h2 className="text-xl font-bold">Tests sur {analysis.dataset}</h2>
                {analysis.results.length === 0 && <p>Aucun test n'a pu être fait sur ce fichier.</p>}
                <ul className="divide-y divide-line">
                  {analysis.results.map((r, i) => <Result key={i} result={r} total={analysis.results.length} />)}
                </ul>
                {analysis.skipped.length > 0 && (
                  <div className="rounded-lg bg-warn-soft px-4 py-3 text-warn">
                    <p className="font-semibold">Tests non faits</p>
                    <ul className="list-disc pl-5">{analysis.skipped.map((reason, i) => <li key={i}>{reason}</li>)}</ul>
                  </div>
                )}
                <p className="text-muted">Vérifiez que ces tests et ces colonnes répondent bien à votre question.</p>
              </section>
              <section className="space-y-2">
                <h2 className="text-xl font-bold">Interprétation du modèle</h2>
                <p className="max-w-[70ch] whitespace-pre-line">{analysis.interpretation}</p>
              </section>
              <Actions main={<NextStep to="/writing">Continuer : rédaction</NextStep>} />
            </>
          )}
        </>
      )}
    </>
  );
};

export default Analysis;
