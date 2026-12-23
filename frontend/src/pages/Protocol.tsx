import React from 'react';
import { workflowApi } from '../services/api';
import { useSession } from '../state/session';
import { saveFile } from '../utils/download';
import { Actions, Blocked, Button, HypothesisPicker, NextStep, PageHeader } from '../components/ui';

const ROLES: Record<string, string> = {
  independent: 'Ce que vous faites varier', dependent: 'Ce que vous mesurez',
  control: 'Ce que vous gardez constant', confounding: 'Ce qui peut fausser le résultat',
};

const Protocol = () => {
  const { hypotheses, selectedId, results, run, running } = useSession();
  const protocol = results.protocols[selectedId];
  const design = () => run('Conception du protocole', () => workflowApi.generateProtocol(selectedId));
  const roles = [...new Set(protocol?.variables.map((v) => v.role))];

  return (
    <>
      <PageHeader title={protocol ? "Le protocole de l'expérience" : "Comment tester l'hypothèse ?"}>
        {protocol
          ? 'Proposé par le modèle de langage : faites-le relire avant toute expérience.'
          : "Le modèle propose les variables, les groupes, la taille d'échantillon et un script d'analyse."}
      </PageHeader>

      {!hypotheses.length ? <Blocked reason="Il faut d'abord des hypothèses" to="/hypotheses" label="Aller aux hypothèses" /> : (
        <>
          <HypothesisPicker />
          {protocol && (
            <>
              <dl className="grid gap-x-10 gap-y-5 sm:grid-cols-2">
                <div>
                  <dt className="text-muted">Taille d'échantillon</dt>
                  <dd className="text-2xl font-bold">{protocol.sample_size || 'Non estimée'}</dd>
                </div>
                <div>
                  <dt className="text-muted">Seuil de signification</dt>
                  <dd className="text-2xl font-bold">{protocol.alpha_level.toLocaleString('fr-FR')}</dd>
                </div>
                <div>
                  <dt className="text-muted">Groupes</dt>
                  <dd>{protocol.experimental_groups.join(', ') || 'Non précisés'}</dd>
                </div>
                <div>
                  <dt className="text-muted">Groupe témoin</dt>
                  <dd>{protocol.control_group || 'Non précisé'}</dd>
                </div>
                {roles.map((role) => (
                  <div key={role}>
                    <dt className="text-muted">{ROLES[role] ?? role}</dt>
                    <dd>{protocol.variables.filter((v) => v.role === role).map((v) => v.name).join(', ')}</dd>
                  </div>
                ))}
                {protocol.statistical_tests.length > 0 && (
                  <div>
                    <dt className="text-muted">Tests prévus</dt>
                    <dd>{protocol.statistical_tests.join(', ')}</dd>
                  </div>
                )}
              </dl>
              {protocol.procedure_steps.length > 0 && (
                <section className="space-y-2">
                  <h2 className="text-xl font-bold">Déroulement</h2>
                  <ol className="max-w-[70ch] list-decimal space-y-2 pl-6">
                    {protocol.procedure_steps.map((step, i) => <li key={i}>{step}</li>)}
                  </ol>
                </section>
              )}
              {protocol.code && (
                <details className="panel">
                  <summary className="link flex min-h-11 items-center">Script d'analyse, jamais exécuté</summary>
                  <pre tabIndex={0} aria-label="Script d'analyse" className="my-3 max-h-96 overflow-auto rounded-lg bg-ground p-4 text-sm">{protocol.code}</pre>
                  <Button secondary onClick={() => saveFile(new Blob([protocol.code], { type: 'text/x-python' }), 'protocole.py')}>
                    Télécharger le script
                  </Button>
                </details>
              )}
            </>
          )}
          <Actions main={protocol
            ? <NextStep to="/analysis">Continuer : analyse</NextStep>
            : <Button onClick={design} disabled={!!running}>Concevoir le protocole</Button>}>
            {protocol && <Button secondary onClick={design} disabled={!!running}>Refaire le protocole</Button>}
          </Actions>
        </>
      )}
    </>
  );
};

export default Protocol;
