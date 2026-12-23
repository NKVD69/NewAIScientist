import React, { useCallback, useEffect, useRef, useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import { Check, LoaderCircle } from 'lucide-react';
import ApiKeyDialog from './ApiKeyDialog';
import { Button } from './ui';
import { useSession } from '../state/session';
import { getSteps } from '../state/steps';

const Elapsed = ({ since }: { since: number }) => {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  const seconds = Math.max(0, Math.floor((now - since) / 1000));
  return <span className="tabular-nums">{Math.floor(seconds / 60)} min {String(seconds % 60).padStart(2, '0')} s</span>;
};

const Layout = () => {
  const session = useSession();
  const { goal, status, loadError, running, failure, dismissFailure, refresh } = session;
  const { pathname } = useLocation();
  const [menuOpen, setMenuOpen] = useState(false);
  const [apiKeyOpen, setApiKeyOpen] = useState(false);
  const openApiKey = useCallback(() => setApiKeyOpen(true), []);
  const closeApiKey = useCallback(() => setApiKeyOpen(false), []);
  const mainRef = useRef<HTMLElement>(null);
  const firstPath = useRef(pathname);

  const steps = getSteps(session);
  const index = steps.findIndex((step) => step.path === pathname);
  const pageName = steps[index]?.name ?? 'Objectif';

  useEffect(() => {
    document.title = `${pageName} · NewAIScientist`;
  }, [pageName]);

  // A new page starts at its title, for the eye and for screen readers.
  useEffect(() => {
    setMenuOpen(false);
    if (firstPath.current === pathname) return;
    firstPath.current = '';
    dismissFailure();
    window.scrollTo(0, 0);
    mainRef.current?.querySelector('h1')?.focus({ preventScroll: true });
  }, [pathname, dismissFailure]);

  const itemClass = ({ isActive }: { isActive: boolean }) =>
    `flex min-h-12 gap-3 rounded-lg p-3 ${isActive ? 'bg-accent-soft' : 'hover:bg-line/50'}`;

  return (
    <div className="min-h-screen">
      <header className="flex flex-wrap items-center gap-x-6 gap-y-1 border-b border-line bg-panel px-5 py-3 lg:px-8">
        <strong className="text-lg">NewAIScientist</strong>
        <span className="order-last min-w-0 basis-full truncate text-muted sm:order-none sm:flex-1 sm:basis-0">
          {goal?.title}
        </span>
        <Button secondary onClick={openApiKey} className="ml-auto">Clé d'API</Button>
      </header>

      <div className="mx-auto max-w-7xl lg:flex">
        <nav aria-label="Étapes de la recherche" className="border-b border-line bg-panel px-5 py-3 lg:w-80 lg:flex-none lg:border-0 lg:bg-transparent lg:px-6 lg:py-8">
          <div className="space-y-3 lg:hidden">
            <div className="flex items-center justify-between gap-3">
              <span className="font-semibold">
                {index >= 0 ? `Étape ${index + 1} sur ${steps.length} : ${pageName}` : pageName}
              </span>
              <Button secondary aria-expanded={menuOpen} aria-controls="steps" onClick={() => setMenuOpen(!menuOpen)}>
                {menuOpen ? 'Fermer' : 'Étapes'}
              </Button>
            </div>
            <div aria-hidden="true" className="grid grid-cols-6 gap-1.5">
              {steps.map((step, i) => (
                <span key={step.path} className={`h-1.5 rounded-full ${step.done ? 'bg-accent' : i === index ? 'bg-range' : 'bg-line'}`} />
              ))}
            </div>
          </div>

          <ol id="steps" className={`${menuOpen ? 'mt-3 block' : 'hidden'} space-y-1 lg:mt-0 lg:block`}>
            <li><NavLink to="/" end className={itemClass}><span className="font-semibold">Objectif</span></NavLink></li>
            {steps.map((step, i) => (
              <li key={step.path}>
                <NavLink to={step.path} className={itemClass}>
                  <span className={`flex size-7 flex-none items-center justify-center rounded-full border-2 text-sm font-bold ${
                    step.done ? 'border-accent bg-accent text-on-accent' : step.blocked ? 'border-control text-muted' : 'border-accent text-accent'
                  }`}>
                    {step.done ? <Check aria-hidden="true" className="size-4" strokeWidth={3} /> : i + 1}
                  </span>
                  <span className="min-w-0">
                    <span className="block font-semibold">{step.name}{step.done && <span className="sr-only"> (fait)</span>}</span>
                    <span className="block text-sm text-muted">{status === 'ready' && step.info}</span>
                  </span>
                </NavLink>
              </li>
            ))}
          </ol>
        </nav>

        <main ref={mainRef} className="min-w-0 flex-1 space-y-6 px-5 pt-6 pb-10 lg:px-8 lg:pt-8">
          {/* Stays in view: the button that starts a task can be far down the page. */}
          <div className="sticky top-3 z-20 m-0">
            <div role="status">
              {running && (
                <p className="mb-3 flex items-start gap-3 rounded-lg bg-accent-soft px-4 py-3">
                  <LoaderCircle aria-hidden="true" className="mt-0.5 size-5 flex-none animate-spin text-accent" />
                  <span>
                    <strong>{running.label}</strong>, <span aria-hidden="true"><Elapsed since={running.startedAt} />.</span>{' '}
                    Vous pouvez consulter les autres étapes, mais gardez cet onglet ouvert.
                  </span>
                </p>
              )}
            </div>
            {failure && (
              <div role="alert" className="mb-3 flex flex-wrap items-start gap-3 rounded-lg bg-warn-soft px-4 py-3 text-warn">
                <p className="min-w-0 flex-1"><strong className="block">{failure.title}</strong>{failure.detail}</p>
                <button type="button" onClick={dismissFailure} className="min-h-11 font-semibold underline underline-offset-4">Masquer</button>
              </div>
            )}
          </div>
          {loadError && (
            <div role="alert" className="panel space-y-4">
              <p><strong className="block">La session n'a pas pu être chargée</strong>{loadError}</p>
              <Button secondary onClick={refresh}>Réessayer</Button>
            </div>
          )}
          {status === 'loading' && <p className="text-muted">Chargement de la session…</p>}
          {status === 'ready' && <Outlet />}
        </main>
      </div>
      <ApiKeyDialog open={apiKeyOpen} onOpen={openApiKey} onClose={closeApiKey} onSaved={refresh} />
    </div>
  );
};

export default Layout;
