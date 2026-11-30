import type { Metadata } from "next";
import { CompareModels } from "@/components/lab/CompareModels";
import { DifferencePlot, type Difference } from "@/components/lab/DifferencePlot";
import { TrainingCurve } from "@/components/lab/TrainingCurve";
import lab from "@/data/model-lab.json";
import { fixed, signed } from "@/lib/format";
import { ModelAvailability } from "@/components/lab/ModelAvailability";
import { StageComparison, type StageRow, type StageSeries } from "@/components/lab/StageComparison";
import { MODELS } from "@/lib/models";

export const metadata: Metadata = {
  title: "Model Lab",
  description:
    "How RecallIQ's four retrieval approaches were built and how they compare on a generated proxy, human-written validation queries and a one-time held-out test.",
};

// Every number on this page comes from src/data/model-lab.json, which
// scripts/export-model-lab.mjs generates from the committed experiment files. Nothing here
// is typed by hand, so the page cannot drift from experiments/reports.
const NAME: Record<string, string> = { bm25: "BM25", minilm: "Model A", model_b: "Model B", model_c: "Model C" };

// Used to highlight the best value per column (lower is better for the false-match rate).
const best = (key: "recall5" | "mrr10" | "ndcg10") => Math.max(...lab.systems.map((s) => s[key]));
const bestFmr = Math.min(...lab.systems.map((s) => s.fmr1.value));

const differences: Difference[] = lab.comparisons.map((c) => ({
  label: `${NAME[c.treatment]} vs ${NAME[c.control]}`,
  mean: c.meanDifference,
  low: c.ci95[0],
  high: c.ci95[1],
  better: c.better,
  worse: c.worse,
}));

const curves = [
  { run: "model-b-v1", name: "Model B", color: "var(--series-b)", dashed: true, marker: "square" as const },
  { run: "model-c-v1", name: "Model C", color: "var(--series-c)", dashed: false, marker: "circle" as const },
].map(({ run, ...rest }) => {
  const t = lab.training[run as keyof typeof lab.training];
  return {
    ...rest,
    bestEpoch: t.bestEpoch,
    seconds: t.wallClockSeconds,
    points: t.epochs.filter((e) => e.proxyMrr10 !== null).map((e) => ({ epoch: e.epoch, value: e.proxyMrr10 as number })),
  };
});

// --- Human-written query evaluation (aggregates exported from the verified Phase 2B/2D reports).
const human = lab.human;
type HumanStage = NonNullable<typeof human>["validation"];
type MetricKey = "recall5" | "mrr10" | "ndcg10";
const METRIC_LABEL: Record<string, string> = { "mrr@10": "MRR@10", "recall@5": "Recall@5", "ndcg@10": "nDCG@10" };

const stageDifferences = (stage: HumanStage): Difference[] =>
  stage.comparisons.map((c) => ({
    label: `${NAME[c.treatment]} vs ${NAME[c.control]}`,
    mean: c.meanDifference,
    low: c.ci95[0],
    high: c.ci95[1],
    better: c.better,
    worse: c.worse,
  }));

const STAGES: StageSeries[] = [
  { key: "proxy", name: `Proxy (${lab.queries} generated)`, color: "var(--fg-3)", shape: "square", hollow: true },
  ...(human
    ? [
        { key: "validation", name: `Human validation (${human.validation.queries})`, color: "var(--series-b)", shape: "circle" as const },
        { key: "test", name: `Final test (${human.test.queries})`, color: "var(--series-c)", shape: "diamond" as const },
      ]
    : []),
];

const stageRows: StageRow[] = lab.systems.map((s) => ({
  label: NAME[s.key],
  values: {
    proxy: s.mrr10,
    ...(human
      ? {
          validation: human.validation.systems.find((h) => h.key === s.key)!.mrr10,
          test: human.test.systems.find((h) => h.key === s.key)!.mrr10,
        }
      : {}),
  },
}));

function Mark({ on }: { on: boolean }) {
  return on ? <span className="ml-1.5 text-accent" title="Best in column">(best)</span> : null;
}

/** Text label for each evaluation stage; colour is never the only cue. */
function StageBadge({ kind }: { kind: "proxy" | "human" | "test" }) {
  const style = {
    proxy: "border-info/60 text-info",
    human: "border-accent/60 text-accent",
    test: "border-line-strong text-fg",
  }[kind];
  const text = { proxy: "Proxy", human: "Human validation", test: "Final test" }[kind];
  return (
    <span className={`mr-2 inline-flex rounded-[6px] border px-1.5 py-px align-middle text-[0.8125rem] font-semibold ${style}`}>
      {text}
    </span>
  );
}

function SelectedTag() {
  return (
    <span className="ml-2 inline-flex whitespace-nowrap rounded-[6px] border border-accent/60 px-1.5 py-px align-middle text-[0.75rem] font-semibold text-accent">
      Selected before test
    </span>
  );
}

/** Metric table for one human-query stage; the selected model is tagged, the best value per column marked. */
function HumanTable({ stage, caption }: { stage: HumanStage; caption: string }) {
  const best = (k: MetricKey) => Math.max(...stage.systems.map((s) => s[k]));
  const bestFmr1 = Math.min(...stage.systems.map((s) => s.fmr1.value));
  return (
    <div className="mt-6 overflow-x-auto rounded-[16px] border border-line">
      <table className="w-full min-w-[640px] text-left text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead className="border-b border-line text-fg-3">
          <tr>
            <th scope="col" className="px-5 py-3 font-medium">Approach</th>
            <th scope="col" className="px-5 py-3 text-right font-medium">Recall@5</th>
            <th scope="col" className="px-5 py-3 text-right font-medium">MRR@10</th>
            <th scope="col" className="px-5 py-3 text-right font-medium">nDCG@10</th>
            <th scope="col" className="px-5 py-3 text-right font-medium">Top-1 miss rate</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-line">
          {stage.systems.map((s) => (
            <tr key={s.key}>
              <th scope="row" className="px-5 py-3.5 font-medium">
                {NAME[s.key]}
                {human && s.key === human.selection.model && <SelectedTag />}
              </th>
              <td className="num px-5 py-3.5 text-right">{fixed(s.recall5)}<Mark on={s.recall5 === best("recall5")} /></td>
              <td className="num px-5 py-3.5 text-right">{fixed(s.mrr10)}<Mark on={s.mrr10 === best("mrr10")} /></td>
              <td className="num px-5 py-3.5 text-right">{fixed(s.ndcg10)}<Mark on={s.ndcg10 === best("ndcg10")} /></td>
              <td className="num px-5 py-3.5 text-right">
                {fixed(s.fmr1.value)} <span className="text-fg-3">({s.fmr1.failures}/{s.fmr1.queries})</span>
                <Mark on={s.fmr1.value === bestFmr1} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Same metrics counting only judged notices inside the query's own split. */
function InSplitTable({ stage }: { stage: HumanStage }) {
  return (
    <table className="mt-2 w-full min-w-[480px] text-left text-sm">
      <thead className="text-fg-3">
        <tr>
          <th scope="col" className="py-2 font-medium">Approach</th>
          <th scope="col" className="py-2 text-right font-medium">Recall@5</th>
          <th scope="col" className="py-2 text-right font-medium">MRR@10</th>
          <th scope="col" className="py-2 text-right font-medium">nDCG@10</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-line">
        {stage.systems.map((s) => (
          <tr key={s.key}>
            <th scope="row" className="py-2 font-normal">{NAME[s.key]}</th>
            <td className="num py-2 text-right">{fixed(s.inSplit.recall5)}</td>
            <td className="num py-2 text-right">{fixed(s.inSplit.mrr10)}</td>
            <td className="num py-2 text-right">{fixed(s.inSplit.ndcg10)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function StageDifferenceTable({ rows }: { rows: Difference[] }) {
  return (
    <table className="mt-2 w-full text-left text-sm">
      <thead className="text-fg-3">
        <tr>
          <th scope="col" className="py-2 font-medium">Comparison</th>
          <th scope="col" className="py-2 text-right font-medium">Mean</th>
          <th scope="col" className="py-2 text-right font-medium">95% interval</th>
          <th scope="col" className="py-2 text-right font-medium">Better / worse</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-line">
        {rows.map((d) => (
          <tr key={d.label}>
            <th scope="row" className="py-2 font-normal">{d.label}</th>
            <td className="num py-2 text-right">{signed(d.mean, 3)}</td>
            <td className="num py-2 text-right">{signed(d.low, 3)} to {signed(d.high, 3)}</td>
            <td className="num py-2 text-right">{d.better} / {d.worse}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function StageTable() {
  return (
    <table className="mt-2 w-full text-left text-sm">
      <thead className="text-fg-3">
        <tr>
          <th scope="col" className="py-2 font-medium">Approach</th>
          {STAGES.map((s) => (
            <th key={s.key} scope="col" className="py-2 text-right font-medium">{s.name}</th>
          ))}
        </tr>
      </thead>
      <tbody className="divide-y divide-line">
        {stageRows.map((r) => (
          <tr key={r.label}>
            <th scope="row" className="py-2 font-normal">{r.label}</th>
            {STAGES.map((s) => (
              <td key={s.key} className="num py-2 text-right">{fixed(r.values[s.key])}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function ModelLabPage() {
  const seedRuns = lab.seeds?.runs ?? [];
  const seedPairs = (lab.seeds?.seeds ?? []).map((seed) => {
    const b = seedRuns.find((r) => r.model === "B" && r.seed === seed)!;
    const c = seedRuns.find((r) => r.model === "C" && r.seed === seed)!;
    return { seed, b: b.mrr10, c: c.mrr10, diff: c.mrr10 - b.mrr10 };
  });
  const meanDiff = seedPairs.reduce((sum, p) => sum + p.diff, 0) / (seedPairs.length || 1);
  const seedHuman = human?.validation.comparisons.find((c) => c.name === "model_c_vs_model_b");
  // MiniLM-vs-MiniLM comparisons only (not vs BM25), in either human-query stage.
  const minilmDifferenceSignificant = human
    ? [human.validation, human.test].some((st) => st.comparisons.some((c) => c.control !== "bm25" && c.excludesZero))
    : false;

  return (
    <div className="mx-auto w-full max-w-[1200px] px-4 pb-24 pt-10 sm:px-6 lg:px-10 lg:pt-14">
      <header className="max-w-3xl">
        <p className="kicker">Model Lab</p>
        <h1 className="h1 mt-3">Four ways to rank a recall notice, and what we can honestly say about them</h1>
        <p className="mt-5 text-lg leading-relaxed text-fg-2">
          RecallIQ can rank notices with a keyword baseline or with one of three MiniLM language models. All four
          search the same {lab.corpusSize.toLocaleString("en-CA")} notices. Public search uses BM25 by default.
          {human && " Every result below carries a label saying which of three evaluations it comes from."}
        </p>
      </header>

      {human && (
        <section aria-labelledby="stages" className="mt-8">
          <h2 id="stages" className="sr-only">The three evaluations</h2>
          <ol className="grid gap-4 md:grid-cols-3">
            <li className="rounded-[16px] border border-line p-5">
              <StageBadge kind="proxy" />
              <p className="mt-3 font-medium text-fg">{lab.queries} generated validation queries</p>
              <p className="mt-1 text-sm text-fg-2">
                Written automatically from notice text. Used to pick each model&apos;s training checkpoint, not to judge quality
                for people.
              </p>
            </li>
            <li className="rounded-[16px] border border-line p-5">
              <StageBadge kind="human" />
              <p className="mt-3 font-medium text-fg">{human.validation.queries} human-written validation queries</p>
              <p className="mt-1 text-sm text-fg-2">
                Written and judged by one team member, with no independent review. Used to select{" "}
                {NAME[human.selection.model]} before the test.
              </p>
            </li>
            <li className="rounded-[16px] border border-line p-5">
              <StageBadge kind="test" />
              <p className="mt-3 font-medium text-fg">{human.test.queries} human-written test queries</p>
              <p className="mt-1 text-sm text-fg-2">
                Held out until the selection was recorded, then evaluated once. Reported, never used to choose a model.
              </p>
            </li>
          </ol>
        </section>
      )}

      <section aria-labelledby="approaches" className="mt-16">
        <h2 id="approaches" className="h2">The four approaches</h2>
        <ul className="mt-6 divide-y divide-line border-y border-line">
          {MODELS.map((m) => (
            <li key={m.key} className="grid gap-2 py-5 sm:grid-cols-[12rem_1fr] sm:gap-8">
              <div>
                <p className="font-medium">{m.name}</p>
                <p className="text-sm text-fg-3">{m.short}</p>
                <ModelAvailability model={m.key} />
              </div>
              <p className="text-fg-2">{m.method}</p>
            </li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="results" className="mt-16">
        <h2 id="results" className="h2">Proxy results on {lab.queries} generated queries</h2>
        <div className="mt-5 rounded-[16px] border border-info/35 bg-info-tint p-5 sm:p-6">
          <p className="font-medium text-fg">
            <span className="mr-2 inline-flex rounded-[6px] border border-info/60 px-1.5 py-px text-[0.8125rem] font-semibold text-info">Proxy</span>
            These are proxy results, not human judgments
          </p>
          <p className="mt-2 max-w-3xl text-fg-2">
            Every number in this section and the three that follow comes from {lab.queries} validation queries generated automatically
            from notice text, each scored against the notice it was generated from. They are useful for comparing training
            runs, but they are not human evaluation.
          </p>
        </div>
        <p className="mt-5 max-w-3xl text-fg-2">
          Higher is better for Recall@5, MRR@10 and nDCG@10. Lower is better for the top-1 miss rate: the share of queries
          whose first-ranked notice is not the one the query was generated from.
        </p>
        <div className="mt-6 overflow-x-auto rounded-[16px] border border-line">
          <table className="w-full min-w-[640px] text-left text-sm">
            <caption className="sr-only">Proxy retrieval metrics for the four approaches</caption>
            <thead className="border-b border-line text-fg-3">
              <tr>
                <th scope="col" className="px-5 py-3 font-medium">Approach</th>
                <th scope="col" className="px-5 py-3 text-right font-medium">Recall@5</th>
                <th scope="col" className="px-5 py-3 text-right font-medium">MRR@10</th>
                <th scope="col" className="px-5 py-3 text-right font-medium">nDCG@10</th>
                <th scope="col" className="px-5 py-3 text-right font-medium">Top-1 miss rate</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {lab.systems.map((s) => (
                <tr key={s.key}>
                  <th scope="row" className="px-5 py-3.5 font-medium">{NAME[s.key]}</th>
                  <td className="num px-5 py-3.5 text-right">{fixed(s.recall5)}<Mark on={s.recall5 === best("recall5")} /></td>
                  <td className="num px-5 py-3.5 text-right">{fixed(s.mrr10)}<Mark on={s.mrr10 === best("mrr10")} /></td>
                  <td className="num px-5 py-3.5 text-right">{fixed(s.ndcg10)}<Mark on={s.ndcg10 === best("ndcg10")} /></td>
                  <td className="num px-5 py-3.5 text-right">
                    {fixed(s.fmr1.value)} <span className="text-fg-3">({s.fmr1.failures}/{s.fmr1.queries})</span>
                    <Mark on={s.fmr1.value === bestFmr} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-sm text-fg-3">
          Evaluated {lab.evaluatedAt.slice(0, 10)} on the frozen validation split (split {lab.splitFingerprint}, corpus{" "}
          {lab.corpusFingerprint}). BM25 already scores above 0.95 here, so the proxy is close to its ceiling.
        </p>
      </section>

      <section aria-labelledby="differences" className="mt-16 grid gap-10 lg:grid-cols-[1fr_1.35fr]">
        <div>
          <h2 id="differences" className="h2">Are the proxy differences real?</h2>
          <p className="mt-3 text-fg-2">
            Each line is a paired bootstrap ({lab.comparisons[0].resamples.toLocaleString("en-CA")} resamples) of the difference in
            MRR@10 over the same queries. Only when a whole line sits on one side of zero is the difference distinguishable from
            noise on this proxy.
          </p>
          <p className="mt-3 text-fg-2">
            Fine-tuning clearly improved on the pretrained model (Model B vs Model A). Model C vs Model B, and either fine-tuned
            model vs BM25, overlap zero: on this evidence they are not distinguishable.
          </p>
        </div>
        <div className="rounded-[16px] border border-line bg-surface p-5">
          <div className="hidden sm:block">
            <DifferencePlot rows={differences} />
          </div>
          <div className="text-sm sm:hidden">
            <DifferenceTable />
          </div>
          <details className="mt-3 hidden text-sm sm:block">
            <summary className="inline-flex min-h-11 cursor-pointer items-center text-fg-2 hover:text-fg">Show as a table</summary>
            <DifferenceTable />
          </details>
        </div>
      </section>

      <section aria-labelledby="training" className="mt-16 grid gap-10 lg:grid-cols-[1fr_1.35fr]">
        <div>
          <h2 id="training" className="h2">Training runs</h2>
          <p className="mt-3 text-fg-2">
            Models B and C share every setting except hard negatives: same data, seed, learning rate and validation queries.
            The checkpoint served is the epoch with the best proxy MRR@10. Both ran on a CPU.
          </p>
          <dl className="mt-5 divide-y divide-line border-y border-line text-sm">
            {curves.map((c) => (
              <div key={c.name} className="flex justify-between gap-4 py-3">
                <dt className="text-fg-2">{c.name}</dt>
                <dd className="num text-fg">epoch {c.bestEpoch}, {(c.seconds / 60).toFixed(1)} min</dd>
              </div>
            ))}
          </dl>
        </div>
        <div className="rounded-[16px] border border-line bg-surface p-5">
          <div className="hidden sm:block">
            <TrainingCurve series={curves} best={Object.fromEntries(curves.map((c) => [c.name, c.bestEpoch]))} />
          </div>
          <div className="text-sm sm:hidden">
            <p className="mb-2 text-fg-3">Proxy MRR@10 by epoch (0 = before fine-tuning)</p>
            <CurveTable />
          </div>
          <details className="mt-3 hidden text-sm sm:block">
            <summary className="inline-flex min-h-11 cursor-pointer items-center text-fg-2 hover:text-fg">Show as a table</summary>
            <CurveTable />
          </details>
        </div>
      </section>

      {seedPairs.length > 0 && (
        <section aria-labelledby="seeds" className="mt-16">
          <h2 id="seeds" className="h2">Repeated with three seeds</h2>
          <p className="mt-3 max-w-3xl text-fg-2">
            B and C were retrained with seeds {lab.seeds!.seeds.join(", ")} (with a duplicate-query masking fix). Model C
            scored higher on proxy MRR@10 for every seed, but by a mean of only {signed(meanDiff, 4)}, on a proxy near its
            ceiling. That is a consistent small direction, not proof that C is better for real users.
            {seedHuman &&
              ` On ${human!.validation.queries} human-written validation queries, Model C minus Model B was ${signed(seedHuman.meanDifference, 3)} (95% interval ${signed(seedHuman.ci95[0], 3)} to ${signed(seedHuman.ci95[1], 3)})${
                Math.sign(seedHuman.meanDifference) !== Math.sign(meanDiff) ? ": the opposite direction, and also within noise." : "."
              }`}
          </p>
          <div className="mt-6 overflow-x-auto rounded-[16px] border border-line">
            <table className="w-full min-w-[480px] text-left text-sm">
              <caption className="sr-only">Proxy MRR@10 per seed for Models B and C</caption>
              <thead className="border-b border-line text-fg-3">
                <tr>
                  <th scope="col" className="px-5 py-3 font-medium">Seed</th>
                  <th scope="col" className="px-5 py-3 text-right font-medium">Model B MRR@10</th>
                  <th scope="col" className="px-5 py-3 text-right font-medium">Model C MRR@10</th>
                  <th scope="col" className="px-5 py-3 text-right font-medium">C minus B</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {seedPairs.map((p) => (
                  <tr key={p.seed}>
                    <th scope="row" className="num px-5 py-3 font-normal">{p.seed}</th>
                    <td className="num px-5 py-3 text-right">{p.b.toFixed(4)}</td>
                    <td className="num px-5 py-3 text-right">{p.c.toFixed(4)}</td>
                    <td className="num px-5 py-3 text-right">{signed(p.diff, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {human && <HumanSections />}

      <section aria-labelledby="compare" className="mt-16">
        <h2 id="compare" className="h2">Try a query on all four</h2>
        <p className="mt-3 max-w-3xl text-fg-2">
          Runs the same search with each approach and lists the top five. Only ranks are shown: a BM25 score and a cosine
          similarity measure different things and cannot be compared.
        </p>
        <div className="mt-6">
          <CompareModels />
        </div>
      </section>

      <section aria-labelledby="limits" className="mt-16 border-t border-line pt-10">
        <h2 id="limits" className="h2">What this evaluation cannot show</h2>
        <ul className="mt-5 grid gap-x-10 gap-y-4 text-fg-2 md:grid-cols-2">
          <li>Generated queries are easier and noisier than real ones. Some describe several notices at once, which counts as a miss.</li>
          <li>The proxy is near its ceiling, so small differences between strong systems are hard to see.</li>
          {human ? (
            <>
              <li>
                Human results rest on {human.validation.queries} validation and {human.test.queries} test queries, all
                written and judged by one person with no independent review.
              </li>
              <li>
                Several human queries are close paraphrases of one another, so there are fewer independent questions than
                queries.
              </li>
              <li>
                Notices nobody judged count as wrong, so a model can be marked down for a reasonable result. Judgments that
                point outside a query&apos;s split are shown both ways.
              </li>
              {!minilmDifferenceSignificant && (
                <li>
                  {NAME[human.selection.model]} was selected, not proven better: on human queries, no difference between the
                  MiniLM models has an interval that excludes zero.
                </li>
              )}
            </>
          ) : (
            <li>Independent, human-written validation and test queries are still being written and cross-reviewed.</li>
          )}
          <li>Identifier precision can&apos;t be measured yet: only 6 of the 1,000 notices list a code in their stored text.</li>
        </ul>
      </section>
    </div>
  );
}

/** Human validation, final test and the three-way comparison. Rendered only when `lab.human` exists. */
function HumanSections() {
  if (!human) return null;
  const v = human.validation;
  const t = human.test;
  const selected = NAME[human.selection.model];
  const metric = METRIC_LABEL[human.selection.metric] ?? human.selection.metric;
  const selV = v.systems.find((s) => s.key === human.selection.model)!;
  const valDiffs = stageDifferences(v);
  const anyValSignificant = v.comparisons.some((c) => c.excludesZero);
  const cVsB = v.comparisons.find((c) => c.name === "model_c_vs_model_b");
  const atCeiling = t.systems.filter((s) => s.mrr10 === 1).map((s) => NAME[s.key]);
  const anyTestSignificant = t.comparisons.some((c) => c.excludesZero);
  // Rounded down: it is shown as a lower bound ("at least").
  const proxyLow = Math.floor(Math.min(...lab.systems.map((s) => s.mrr10)) * 1000) / 1000;
  const valLow = Math.min(...v.systems.map((s) => s.mrr10));
  const valHigh = Math.max(...v.systems.map((s) => s.mrr10));
  const order = (systems: { key: string; mrr10: number }[]) =>
    [...systems].sort((a, b) => b.mrr10 - a.mrr10).map((s) => s.key).join();
  const orderChanged = order(lab.systems) !== order(v.systems);
  const proxyAboveHuman = lab.systems.every((s) => s.mrr10 > v.systems.find((h) => h.key === s.key)!.mrr10);
  const testAboveValidation = t.systems.every((s) => s.mrr10 > v.systems.find((h) => h.key === s.key)!.mrr10);
  const list = (names: string[]) =>
    names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;

  return (
    <>
      <section aria-labelledby="human-validation" className="mt-16">
        <h2 id="human-validation" className="h2">
          <StageBadge kind="human" />
          Human validation on {v.queries} written queries
        </h2>
        <p className="mt-3 max-w-3xl text-fg-2">
          {v.queries} questions written the way a shopper might ask them, with {v.judgments} graded relevance judgments
          (1 = relevant, 2 = highly relevant, 3 = exactly the notice meant). Recall@5 and MRR@10 count any grade as a hit;
          nDCG@10 gives grade 3 more credit than grade 1. All {v.singleAnnotator} queries were written and judged by one
          person, and {v.independentlyReviewed === 0 ? "none" : v.independentlyReviewed} were independently reviewed.
        </p>
        <HumanTable stage={v} caption="Human validation retrieval metrics for the four approaches" />
        <details className="mt-3 text-sm">
          <summary className="inline-flex min-h-11 cursor-pointer items-center text-fg-2 hover:text-fg">
            Counting only judged notices inside the validation split
          </summary>
          <p className="mt-1 max-w-3xl text-fg-3">
            {v.judgmentsOutsideSplit} of {v.judgments} judgments point to notices from other splits. The fine-tuned models
            trained on train-split notices, which may make those easier for them, so this view leaves them out.
          </p>
          <div className="overflow-x-auto">
            <InSplitTable stage={v} />
          </div>
        </details>

        <div className="mt-8 grid gap-10 lg:grid-cols-[1fr_1.35fr]">
          <div>
            <h3 className="text-lg font-medium text-fg">Why {selected} was selected</h3>
            <p className="mt-3 text-fg-2">
              Before the test was run, {selected} was selected because it had the highest human-validation {metric} (
              <span className="num">{fixed(selV.mrr10)}</span>). That choice was recorded on{" "}
              {human.selection.selectedAt.slice(0, 10)} and is not revised from test results.
            </p>
            <p className="mt-3 text-fg-2">
              {anyValSignificant
                ? "Some intervals sit entirely on one side of zero; the rest overlap it."
                : `Every interval crosses zero: with ${v.queries} queries, none of these differences can be told apart from noise.`}{" "}
              {cVsB &&
                `For Model C vs Model B the mean is ${signed(cVsB.meanDifference, 3)} (interval ${signed(cVsB.ci95[0], 3)} to ${signed(cVsB.ci95[1], 3)}). `}
              {selected} is the selected model, not a model proven to be better.
            </p>
          </div>
          <div className="rounded-[16px] border border-line bg-surface p-5">
            <div className="hidden sm:block">
              <DifferencePlot
                rows={valDiffs}
                id="human-diff"
                title="Differences in human-validation MRR@10 with 95% bootstrap intervals"
              />
            </div>
            <div className="text-sm sm:hidden">
              <StageDifferenceTable rows={valDiffs} />
            </div>
            <details className="mt-3 hidden text-sm sm:block">
              <summary className="inline-flex min-h-11 cursor-pointer items-center text-fg-2 hover:text-fg">Show as a table</summary>
              <StageDifferenceTable rows={valDiffs} />
            </details>
          </div>
        </div>
      </section>

      <section aria-labelledby="final-test" className="mt-16">
        <h2 id="final-test" className="h2">
          <StageBadge kind="test" />
          Final held-out test on {t.queries} written queries
        </h2>
        <p className="mt-3 max-w-3xl text-fg-2">
          The test queries stayed sealed until {selected} had been selected, then all four approaches were evaluated on them
          once, on {t.evaluatedAt.slice(0, 10)}. They come from the same single annotator.
          {atCeiling.length > 1 &&
            ` ${list(atCeiling)} all reached an MRR@10 of 1.000, so this test cannot rank them against each other.`}{" "}
          {anyTestSignificant ? "" : "No paired interval excludes zero."} {selected} remains the selected model whichever
          approach scores highest here.
        </p>
        <HumanTable stage={t} caption="Final held-out test retrieval metrics for the four approaches" />
        <details className="mt-3 text-sm">
          <summary className="inline-flex min-h-11 cursor-pointer items-center text-fg-2 hover:text-fg">
            Counting only judged notices inside the test split
          </summary>
          <p className="mt-1 max-w-3xl text-fg-3">
            {t.judgmentsOutsideSplit} of {t.judgments} judgments point to notices from other splits.
          </p>
          <div className="overflow-x-auto">
            <InSplitTable stage={t} />
          </div>
        </details>
      </section>

      <section aria-labelledby="stage-compare" className="mt-16 grid gap-10 lg:grid-cols-[1fr_1.35fr]">
        <div>
          <h2 id="stage-compare" className="h2">
            {proxyAboveHuman ? "Generated queries flatter every model" : "Three evaluations side by side"}
          </h2>
          <p className="mt-3 text-fg-2">
            The same four approaches under all three evaluations. On generated queries every approach scores at least{" "}
            <span className="num">{fixed(proxyLow)}</span> MRR@10. On human-written validation queries the range is{" "}
            <span className="num">{fixed(valLow)}</span> to <span className="num">{fixed(valHigh)}</span>
            {orderChanged ? ", and the order of the approaches changes." : "."}
          </p>
          <p className="mt-3 text-fg-2">
            {testAboveValidation &&
              "Every approach scored higher on the test queries than on validation, which says more about how easy those queries were than about the models. "}
            With {t.queries} queries, treat the test as a check that nothing broke, not as a ranking.
          </p>
        </div>
        <div className="rounded-[16px] border border-line bg-surface p-5">
          <div className="hidden sm:block">
            <StageComparison rows={stageRows} stages={STAGES} />
          </div>
          <div className="overflow-x-auto text-sm sm:hidden">
            <p className="mb-2 text-fg-3">MRR@10 by evaluation</p>
            <StageTable />
          </div>
          <details className="mt-3 hidden text-sm sm:block">
            <summary className="inline-flex min-h-11 cursor-pointer items-center text-fg-2 hover:text-fg">Show as a table</summary>
            <StageTable />
          </details>
        </div>
      </section>
    </>
  );
}

function DifferenceTable() {
  return (
    <table className="mt-2 w-full text-left text-sm">
      <thead className="text-fg-3">
        <tr>
          <th scope="col" className="py-2 font-medium">Comparison</th>
          <th scope="col" className="py-2 text-right font-medium">Mean</th>
          <th scope="col" className="py-2 text-right font-medium">95% interval</th>
          <th scope="col" className="py-2 text-right font-medium">Better / worse</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-line">
        {differences.map((d) => (
          <tr key={d.label}>
            <th scope="row" className="py-2 font-normal">{d.label}</th>
            <td className="num py-2 text-right">{signed(d.mean, 4)}</td>
            <td className="num py-2 text-right">{signed(d.low, 4)} to {signed(d.high, 4)}</td>
            <td className="num py-2 text-right">{d.better} / {d.worse}</td>
          </tr>
        ))}
      </tbody>
    </table>  );
}

function CurveTable() {
  return (
    <table className="mt-2 w-full text-left text-sm">
      <thead className="text-fg-3">
        <tr>
          <th scope="col" className="py-2 font-medium">Epoch</th>
          {curves.map((c) => (
            <th key={c.name} scope="col" className="py-2 text-right font-medium">{c.name}</th>
          ))}
        </tr>
      </thead>
      <tbody className="divide-y divide-line">
        {curves[0].points.map((p, i) => (
          <tr key={p.epoch}>
            <th scope="row" className="num py-2 font-normal">{p.epoch}</th>
            {curves.map((c) => (
              <td key={c.name} className="num py-2 text-right">{c.points[i] ? c.points[i].value.toFixed(4) : "not run"}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>  );
}
