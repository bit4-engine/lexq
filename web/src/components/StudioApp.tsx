import React, { useEffect, useState } from 'react';
import { ArrowLeft, Database, GraduationCap, ShieldAlert } from 'lucide-react';
import { loadLexqWasm, type LexqRuntime } from '../lib/lexqWasm';
import { AdversarialAuditLab } from './AdversarialAuditLab';
import { CorpusExplorerLab } from './CorpusExplorerLab';
import { LexqLogo } from './LexqLogo';
import { MasteryExamLab } from './MasteryExamLab';
import { ThemeToggle } from './ThemeToggle';

type StudioTab = 'exam' | 'corpus' | 'audit';

export const StudioApp: React.FC = () => {
  const [rt, setRt] = useState<LexqRuntime | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [tab, setTab] = useState<StudioTab>('exam');

  useEffect(() => {
    let active = true;
    loadLexqWasm()
      .then((runtime) => {
        if (active) setRt(runtime);
      })
      .catch((e) => {
        if (active) setErr(e instanceof Error ? e.message : String(e));
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-[var(--paper)] text-[var(--ink)]">
      {/* Studio Header */}
      <header className="sticky top-0 z-30 border-b border-[var(--border-hair)] bg-[var(--paper)]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 sm:px-6 py-3">
          <div className="flex items-center gap-3">
            <a
              href={import.meta.env.BASE_URL}
              className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--ink-muted)] hover:text-[var(--ink)] hover:border-[var(--ink)] transition-colors"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              Technical Report
            </a>
            <div className="flex items-center gap-2">
              <LexqLogo className="w-6 h-6 text-[var(--ink)] shrink-0" />
              <span className="font-serif-display text-xl font-semibold tracking-tight text-[var(--ink)]">
                lexq Studio
              </span>
              <span className="rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-0.5 font-mono-code text-[11px] text-[var(--ink-muted)]">
                v0.1.0
              </span>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1 rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-1">
            <button
              type="button"
              onClick={() => setTab('exam')}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors ${
                tab === 'exam'
                  ? 'bg-[var(--cobalt)] text-white'
                  : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
              }`}
            >
              <GraduationCap className="w-3.5 h-3.5" /> Mastery Exam Simulator
            </button>
            <button
              type="button"
              onClick={() => setTab('corpus')}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors ${
                tab === 'corpus'
                  ? 'bg-[var(--cobalt)] text-white'
                  : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
              }`}
            >
              <Database className="w-3.5 h-3.5" /> 18-Family Explorer
            </button>
            <button
              type="button"
              onClick={() => setTab('audit')}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors ${
                tab === 'audit'
                  ? 'bg-[var(--cobalt)] text-white'
                  : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
              }`}
            >
              <ShieldAlert className="w-3.5 h-3.5" /> Adversarial Audit
            </button>
          </nav>

          <div className="flex items-center gap-2">
            {rt && (
              <span className="hidden lg:inline font-mono-code text-[11px] text-[var(--ink-muted)]">
                WASM {rt.initMs.toFixed(1)} ms
              </span>
            )}
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main className="flex-1 mx-auto w-full max-w-7xl px-4 sm:px-6 py-6 sm:py-8">
        {err ? (
          <div className="rounded-lg border border-[var(--crimson)] bg-[var(--surface)] p-5 text-sm text-[var(--crimson)]">
            Failed to load <code className="font-mono-code">lexq_wasm_bg.wasm</code>: {err}
          </div>
        ) : !rt ? (
          <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-8 text-center text-sm text-[var(--ink-muted)]">
            Initializing client-side <code className="font-mono-code">lexq-wasm</code> + embedded KnowledgePack…
          </div>
        ) : tab === 'exam' ? (
          <MasteryExamLab rt={rt} />
        ) : tab === 'corpus' ? (
          <CorpusExplorerLab rt={rt} />
        ) : (
          <AdversarialAuditLab rt={rt} />
        )}
      </main>
    </div>
  );
};
