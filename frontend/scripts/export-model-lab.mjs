// Generates src/data/model-lab.json from the committed experiment artifacts.
// Every number shown in /model-lab comes from here; nothing is typed by hand.
// Usage (from frontend/): node scripts/export-model-lab.mjs
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const read = (p) => JSON.parse(readFileSync(join(root, p), "utf-8"));
const need = (obj, key, where) => {
  if (obj == null || !(key in obj)) throw new Error(`Missing "${key}" in ${where}`);
  return obj[key];
};

const proxy = read("experiments/runs/proxy_validation.json");
const results = need(proxy, "results", "proxy_validation.json");
const SYSTEMS = [
  ["bm25", "bm25"],
  ["minilm", "minilm"],
  ["model_b", "minilm_finetuned"],
  ["model_c", "minilm_hard_negative"],
];

const systems = SYSTEMS.map(([key, apiModel]) => {
  const r = need(results, key, "results");
  const mean = need(r, "mean", key);
  const fmr = need(r, "false_match_rate@1", key);
  const byView = Object.fromEntries(
    Object.entries(need(r, "by_view", key)).map(([view, v]) => [
      view.replace(/^pseudo:/, ""),
      { queries: v.num_queries, mrr10: v["mrr@10"], recall5: v["recall@5"] },
    ]),
  );
  return {
    key,
    apiModel,
    recall5: need(mean, "recall@5", key),
    mrr10: need(mean, "mrr@10", key),
    ndcg10: need(mean, "ndcg@10", key),
    fmr1: { value: fmr.value, failures: fmr.numerator, queries: fmr.denominator },
    byView,
  };
});

const comparisons = Object.entries(need(proxy, "comparisons", "proxy_validation.json")).map(
  ([name, c]) => {
    const b = need(c, "bootstrap_mrr@10", name);
    const [treatment, control] = name.split("_vs_");
    if (!treatment || !control) throw new Error(`Unexpected comparison name ${name}`);
    return {
      name,
      treatment,
      control,
      meanDifference: b.mean_difference,
      ci95: b.ci95,
      excludesZero: b.ci_excludes_zero,
      better: b.better,
      worse: b.worse,
      ties: b.ties,
      resamples: b.resamples,
      seed: b.seed,
    };
  },
);

const training = Object.fromEntries(
  ["model-b-v1", "model-c-v1"].map((run) => {
    const s = read(`experiments/runs/${run}/summary.json`);
    const h = read(`experiments/runs/${run}/history.json`);
    return [
      run,
      {
        label: need(s, "experiment_label", run),
        bestEpoch: need(s, "best_epoch", run),
        epochsRun: need(s, "epochs_run", run),
        stoppedEarly: need(s, "stopped_early", run),
        wallClockSeconds: need(s, "wall_clock_seconds", run),
        epochs: need(h, "epochs", run).map((e) => ({
          epoch: e.epoch,
          trainLoss: e.train_loss,
          validationLoss: e.validation_loss,
          proxyMrr10: e.proxy?.["mrr@10"] ?? null,
        })),
      },
    ];
  }),
);

// Multi-seed v2 runs (training artifacts are git-ignored; seeds is null without them).
// Same values as experiments/reports/seeds.md: the selected (best-epoch) checkpoint's proxy.
const SEEDS = [4110, 4111, 4112];
let seeds = null;
try {
  const runs = [];
  for (const model of ["b", "c"]) {
    for (const seed of SEEDS) {
      const dir = `ml/artifacts/models/model-${model}-v2-s${seed}`;
      const s = read(`${dir}/summary.json`);
      const h = read(`${dir}/history.json`);
      const best = need(h, "epochs", dir).find((e) => e.epoch === need(s, "best_epoch", dir));
      if (!best?.proxy) throw new Error(`No proxy metrics for best epoch in ${dir}`);
      runs.push({
        model: model.toUpperCase(),
        seed,
        bestEpoch: s.best_epoch,
        epochsRun: s.epochs_run,
        recall5: best.proxy["recall@5"],
        mrr10: best.proxy["mrr@10"],
        ndcg10: best.proxy["ndcg@10"],
      });
    }
  }
  seeds = { seeds: SEEDS, runs };
} catch (error) {
  console.warn(`Multi-seed runs not exported: ${error.message}`);
}

// Human-written query evaluation (Phase 2B validation + one-time held-out test). The source
// folder is a local, uncommitted evidence folder; its SHA256SUMS is verified before anything is
// read, and ONLY aggregate metrics are exported: no query text, no per-query rows or rankings.
// Without the folder, `human` is null and the page hides those sections.
const HUMAN_DIR = "experiments/runs/human-eval-2026-11-29";
const HUMAN_FILES = {
  selection: "selection_record.json",
  validation: "eval_validation_vd_merged_2026-11-29.json",
  test: "eval_test_vd_merged_2026-11-29.json",
};

function verifiedHumanFiles() {
  const sums = Object.fromEntries(
    readFileSync(join(root, HUMAN_DIR, "SHA256SUMS"), "utf-8")
      .split(/\r?\n/)
      .filter(Boolean)
      .map((line) => {
        const [hash, name] = line.trim().split(/\s+\*?/);
        return [name, hash];
      }),
  );
  const out = {};
  for (const [key, name] of Object.entries(HUMAN_FILES)) {
    const bytes = readFileSync(join(root, HUMAN_DIR, name));
    const actual = createHash("sha256").update(bytes).digest("hex");
    if (!sums[name]) throw new Error(`${name} is not listed in ${HUMAN_DIR}/SHA256SUMS`);
    if (sums[name] !== actual) throw new Error(`Checksum mismatch for ${HUMAN_DIR}/${name}`);
    out[key] = { data: JSON.parse(bytes.toString("utf-8")), sha256: actual };
  }
  return out;
}

const humanSystem = (results, key) => {
  const r = need(results, key, "results");
  const mean = need(r, "mean", key);
  const inSplit = need(r, "mean_in_split_judgments_only", key);
  const fmr = need(r, "false_match_rate@1", key);
  return {
    key,
    recall5: need(mean, "recall@5", key),
    mrr10: need(mean, "mrr@10", key),
    ndcg10: need(mean, "ndcg@10", key),
    fmr1: { value: fmr.value, failures: fmr.numerator, queries: fmr.denominator },
    inSplit: { recall5: inSplit["recall@5"], mrr10: inSplit["mrr@10"], ndcg10: inSplit["ndcg@10"] },
  };
};

function humanStage(report, sha256, expectedSplit) {
  if (report.split !== expectedSplit) throw new Error(`Expected a ${expectedSplit} report, got ${report.split}`);
  const results = need(report, "results", expectedSplit);
  const comp = need(report, "annotation_composition", expectedSplit);
  const systems = SYSTEMS.map(([key]) => humanSystem(results, key));
  for (const s of systems) {
    for (const v of [s.recall5, s.mrr10, s.ndcg10, s.fmr1.value]) {
      if (!(v >= 0 && v <= 1)) throw new Error(`Metric out of range for ${s.key} (${expectedSplit})`);
    }
  }
  return {
    split: expectedSplit,
    finalTest: need(report, "final_test", expectedSplit),
    queries: need(report, "num_queries", expectedSplit),
    judgments: need(report, "num_relevant_judgments", expectedSplit),
    judgmentsOutsideSplit: need(report, "relevant_judgments_outside_query_split", expectedSplit),
    reviewMode: need(comp, "review_mode", expectedSplit),
    independentlyReviewed: need(comp, "independently_reviewed_queries", expectedSplit),
    singleAnnotator: need(comp, "single_annotator_queries", expectedSplit),
    evaluatedAt: need(report, "provenance", expectedSplit).generated_at,
    reportSha256: sha256.slice(0, 12),
    systems,
    comparisons: Object.entries(need(report, "comparisons", expectedSplit)).map(([name, c]) => {
      const b = need(c, "bootstrap_mrr@10", name);
      const [treatment, control] = name.split("_vs_");
      return {
        name, treatment, control, meanDifference: b.mean_difference, ci95: b.ci95,
        excludesZero: b.ci_excludes_zero, better: b.better, worse: b.worse, ties: b.ties,
        resamples: b.resamples, seed: b.seed,
      };
    }),
  };
}

let human = null;
try {
  const files = verifiedHumanFiles();
  const sel = files.selection.data;
  const validation = humanStage(files.validation.data, files.validation.sha256, "validation");
  const test = humanStage(files.test.data, files.test.sha256, "test");
  // The selection record must have been written before the test report was generated.
  const selectedAt = need(sel, "written_at", "selection_record.json");
  if (!(Date.parse(selectedAt) < Date.parse(test.evaluatedAt))) {
    throw new Error("selection_record.json is not older than the test report");
  }
  const validationSplit = files.validation.data.provenance.split_assignment_fingerprint;
  if (validationSplit !== files.test.data.provenance.split_assignment_fingerprint) {
    throw new Error("Validation and test reports use different split assignments");
  }
  human = {
    generatedFrom: `${HUMAN_DIR} (SHA256SUMS verified; aggregates only)`,
    selection: {
      model: need(sel.selected_model, "label", "selected_model"),
      run: need(sel.selected_model, "run", "selected_model"),
      metric: need(sel, "primary_metric", "selection_record.json"),
      selectedAt,
      recordSha256: files.selection.sha256.slice(0, 12),
    },
    splitFingerprint: String(validationSplit).slice(0, 12),
    validation,
    test,
  };
} catch (error) {
  console.warn(`Human-query evaluation not exported: ${error.message}`);
}

const prov = need(proxy, "provenance", "proxy_validation.json");
const out = {
  generatedFrom: "experiments/runs (proxy_validation.json, model-*-v1)",
  label: need(proxy, "label", "proxy_validation.json"),
  queries: need(proxy, "num_queries", "proxy_validation.json"),
  corpusSize: need(proxy, "corpus_size", "proxy_validation.json"),
  evaluatedAt: prov.generated_at,
  splitFrozen: prov.split_frozen,
  splitFingerprint: String(prov.split_assignment_fingerprint).slice(0, 12),
  corpusFingerprint: String(prov.corpus_fingerprint).slice(0, 12),
  systems,
  comparisons,
  training,
  seeds,
  human,
};
writeFileSync(join(root, "frontend/src/data/model-lab.json"), JSON.stringify(out, null, 2) + "\n");
console.log(`model-lab.json: ${systems.length} systems, ${comparisons.length} comparisons`);
