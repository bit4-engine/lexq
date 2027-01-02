import React, { useEffect, useRef, useState } from 'react';
import { Copy, Database, Download, RefreshCw, RotateCcw, Upload } from 'lucide-react';
import {
  generateDrillLang,
  loadCustomPack,
  resetDemoPack,
  type LexqLang,
  type LexqRuntime,
  type LexqSample,
  type PackInfoResult,
} from '../lib/lexqWasm';

interface CorpusExplorerLabProps {
  rt: LexqRuntime;
}

export const CorpusExplorerLab: React.FC<CorpusExplorerLabProps> = ({ rt }) => {
  const [packInfo, setPackInfo] = useState<PackInfoResult>(rt.pack);
  const [packErr, setPackErr] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [pillarFilter, setPillarFilter] = useState<string>('ALL');
  const [family, setFamily] = useState('drt_entity_state');
  const [tier, setTier] = useState(3);
  const [count, setCount] = useState(4);
  const [seed, setSeed] = useState(2026);
  const [mode, setMode] = useState<'rlvr' | 'pretrain'>('rlvr');
  const [lang, setLang] = useState<LexqLang>('en');
  const [samples, setSamples] = useState<LexqSample[]>([]);
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const visibleFamilies = packInfo.families.filter(
    (f) => pillarFilter === 'ALL' || f.pillar === pillarFilter
  );

  const runBatch = (
    fam = family,
    t = tier,
    cnt = count,
    sd = seed,
    m = mode,
    lg = lang
  ) => {
    setErr(null);
    const res = generateDrillLang(rt, fam, t, cnt, sd, 0, m, [], lg);
    setElapsedMs(res.elapsedMs);
    if (!res.data.ok || !res.data.samples) {
      setSamples([]);
      setErr(res.data.error || 'Failed to generate samples.');
      return;
    }
    setSamples(res.data.samples);
  };

  useEffect(() => {
    runBatch();
  }, []);

  const handlePackUpload = async (ev: React.ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    ev.target.value = '';
    if (!file) return;
    setPackErr(null);
    try {
      const buf = await file.arrayBuffer();
      const res = loadCustomPack(rt, new Uint8Array(buf));
      if (!res.data.ok) {
        setPackErr(res.data.error || 'Failed to parse KnowledgePack binary.');
        return;
      }
      setPackInfo(res.data);
      runBatch(family, tier, count, seed, mode, lang);
    } catch (e) {
      setPackErr(e instanceof Error ? e.message : String(e));
    }
  };

  const handleResetDemo = () => {
    setPackErr(null);
    const res = resetDemoPack(rt);
    if (res.data.ok) {
      setPackInfo(res.data);
      runBatch(family, tier, count, seed, mode, lang);
    }
  };

  const exportJsonl = () => samples.map((s) => JSON.stringify(s)).join('\n');

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(exportJsonl());
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {}
  };

  const handleDownload = () => {
    const blob = new Blob([exportJsonl() + '\n'], { type: 'application/x-ndjson' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${family}_t${tier}_${mode}_${lang}.jsonl`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      {/* Pack Inspector + Custom .bin Drop-In */}
      <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-4 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <Database className="w-4 h-4 text-[var(--cobalt)] shrink-0" />
            <span className="font-semibold text-[var(--ink)]">
              {packInfo.is_custom ? 'Custom Uploaded KnowledgePack' : 'Embedded Demo KnowledgePack'}
            </span>
            {packInfo.is_custom && (
              <span className="rounded bg-[var(--emerald)]/15 px-2 py-0.5 font-mono-code text-[11px] text-[var(--emerald)]">
                Custom Pack
              </span>
            )}
            <span className="font-mono-code text-[var(--ink-muted)]">
              xxh3_64={packInfo.payload_xxh3_64}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={fileInputRef}
              type="file"
              accept=".bin,.lexqpack"
              onChange={handlePackUpload}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-1 text-xs font-medium text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
            >
              <Upload className="w-3.5 h-3.5 text-[var(--cobalt)]" /> Upload .bin / .lexqpack
            </button>
            {packInfo.is_custom && (
              <button
                type="button"
                onClick={handleResetDemo}
                className="inline-flex items-center gap-1 rounded border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-1 text-xs text-[var(--ink-muted)] hover:text-[var(--ink)] cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" /> Reset Demo
              </button>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono-code text-[11px] text-[var(--ink-muted)]">
          <span>{(packInfo.pack_bytes / 1024).toFixed(1)} KiB</span>
          <span>·</span>
          <span>{packInfo.entity_count} entities</span>
          <span>·</span>
          <span>{packInfo.claim_count} claims</span>
          <span>·</span>
          <span>{packInfo.wiki_doc_count} wiki docs</span>
          <span>·</span>
          <span>{packInfo.wn_synset_count} synsets</span>
          <span>·</span>
          <span>{packInfo.kaikki_entry_count} kaikki</span>
          <span>·</span>
          <span>{packInfo.cn_edge_count} conceptnet</span>
        </div>

        {packErr && (
          <div className="rounded border border-[var(--crimson)]/60 bg-[var(--crimson)]/5 px-3 py-2 font-mono-code text-xs text-[var(--crimson)]">
            {packErr}
          </div>
        )}
      </div>

      {/* Controls */}
      <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1">
            {['ALL', 'P1', 'P2', 'P3', 'P4'].map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => {
                  setPillarFilter(p);
                  const first = packInfo.families.find((f) => p === 'ALL' || f.pillar === p);
                  if (first && first.id !== family) {
                    setFamily(first.id);
                    runBatch(first.id, tier, count, seed, mode, lang);
                  }
                }}
                className={`rounded px-2.5 py-1 text-xs font-mono-code cursor-pointer transition-colors ${
                  pillarFilter === p
                    ? 'bg-[var(--cobalt)] text-white'
                    : 'border border-[var(--border-hair)] bg-[var(--paper)] text-[var(--ink-muted)] hover:text-[var(--ink)]'
                }`}
              >
                {p}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded border border-[var(--border-hair)] bg-[var(--paper)] p-0.5 font-mono-code text-xs">
              {(['en', 'tr'] as const).map((lg) => (
                <button
                  key={lg}
                  type="button"
                  aria-pressed={lang === lg}
                  onClick={() => {
                    if (lg !== lang) {
                      setLang(lg);
                      runBatch(family, tier, count, seed, mode, lg);
                    }
                  }}
                  className={`rounded px-2 py-0.5 uppercase cursor-pointer transition-colors ${
                    lang === lg
                      ? 'bg-[var(--cobalt)] text-white'
                      : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
                  }`}
                >
                  {lg}
                </button>
              ))}
            </div>
            {elapsedMs !== null && (
              <span className="font-mono-code text-xs text-[var(--ink-muted)]">
                {samples.length} samples · {elapsedMs.toFixed(2)} ms
              </span>
            )}
            <button
              type="button"
              onClick={handleCopy}
              disabled={samples.length === 0}
              className="inline-flex items-center gap-1 rounded border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-1 text-xs text-[var(--ink)] cursor-pointer disabled:opacity-40"
            >
              <Copy className="w-3.5 h-3.5" /> {copied ? 'Copied' : 'Copy JSONL'}
            </button>
            <button
              type="button"
              onClick={handleDownload}
              disabled={samples.length === 0}
              className="inline-flex items-center gap-1 rounded border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-1 text-xs text-[var(--ink)] cursor-pointer disabled:opacity-40"
            >
              <Download className="w-3.5 h-3.5" /> Export
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          <label className="lg:col-span-2 block space-y-1">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
              Family
            </span>
            <select
              value={family}
              onChange={(e) => {
                setFamily(e.target.value);
                runBatch(e.target.value, tier, count, seed, mode, lang);
              }}
              className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-2 font-mono-code text-xs text-[var(--ink)]"
            >
              {visibleFamilies.map((f) => (
                <option key={f.id} value={f.id}>
                  [{f.pillar}] {f.id}
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
              Tier
            </span>
            <select
              value={tier}
              onChange={(e) => {
                const t = Number(e.target.value);
                setTier(t);
                runBatch(family, t, count, seed, mode, lang);
              }}
              className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-2 font-mono-code text-xs text-[var(--ink)]"
            >
              {[1, 2, 3, 4, 5].map((t) => (
                <option key={t} value={t}>
                  Tier {t}
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
              Batch Size
            </span>
            <select
              value={count}
              onChange={(e) => {
                const c = Number(e.target.value);
                setCount(c);
                runBatch(family, tier, c, seed, mode, lang);
              }}
              className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-2 font-mono-code text-xs text-[var(--ink)]"
            >
              {[1, 2, 4, 6, 8, 12].map((c) => (
                <option key={c} value={c}>
                  {c} samples
                </option>
              ))}
            </select>
          </label>

          <div className="flex items-end gap-2">
            <select
              value={mode}
              onChange={(e) => {
                const m = e.target.value as 'rlvr' | 'pretrain';
                setMode(m);
                runBatch(family, tier, count, seed, m, lang);
              }}
              className="rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-2 font-mono-code text-xs text-[var(--ink)]"
            >
              <option value="rlvr">rlvr</option>
              <option value="pretrain">pretrain</option>
            </select>
            <button
              type="button"
              onClick={() => {
                const next = seed + 17;
                setSeed(next);
                runBatch(family, tier, count, next, mode, lang);
              }}
              className="flex-1 inline-flex items-center justify-center gap-1 rounded-md bg-[var(--cobalt)] px-3 py-2 text-xs font-medium text-white cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" /> Generate
            </button>
          </div>
        </div>
      </div>

      {err && (
        <div className="rounded-md border border-[var(--amber)] bg-[var(--surface)] p-3 text-xs text-[var(--amber)]">
          {err}
        </div>
      )}

      {/* Samples Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {samples.map((s) => (
          <article
            key={s.prompt_fingerprint}
            className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-4 space-y-2.5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 font-mono-code text-[11px]">
              <span className="rounded bg-[var(--surface-muted)] px-2 py-0.5 text-[var(--ink)]">
                #{s.id + 1} · {s.pillar} · {s.family} · T{s.difficulty_tier}
              </span>
              <span className="text-[var(--emerald)]">
                Verified ✓ · ~{s.approx_tokens} tok
              </span>
            </div>
            <pre className="whitespace-pre-wrap break-words rounded border border-[var(--border-hair)] bg-[var(--paper)] p-2.5 font-mono-code text-xs text-[var(--ink)]">
              {s.prompt}
            </pre>
            <pre className="whitespace-pre-wrap break-words rounded border border-[var(--border-hair)] bg-[var(--paper)] p-2.5 font-mono-code text-xs text-[var(--cobalt)]">
              {s.response}
            </pre>
          </article>
        ))}
      </div>
    </div>
  );
};
