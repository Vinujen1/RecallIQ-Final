"""Presentation figures and tables for the final evaluation, from SAVED reports only.

    python -m reports.evaluation_figures            # from ml/; writes ../experiments/reports/presentation

Reads (nothing is typed in by hand; each output names its sources):
  experiments/runs/human-eval-2026-11-29/   selection record + human validation/test reports,
                                            verified against its SHA256SUMS before use
  experiments/runs/proxy_validation.json    generated-query (PROXY) evaluation
  experiments/runs/model-{b,c}-v1/          training histories (loss curves)
  ml/artifacts/models/model-{b,c}-v2-s*/    multi-seed runs (optional; skipped if absent)

Writes only into the output folder (default experiments/reports/presentation/), never into
existing experiment folders. Dependency-free SVG in the same style and validated palette as
reports/figures.py; every bar carries its value as text (the third palette slot is below 3:1
contrast on white, so values are always labelled) and tables.md repeats every number.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from html import escape
from pathlib import Path

from reports.figures import GRID, INK, MUTED, SERIES, SURFACE, compare_figures, load_run, run_figures
from reports.seeds import collect

REPO = Path(__file__).resolve().parents[2]
HUMAN_DIR = REPO / "experiments" / "runs" / "human-eval-2026-11-29"
HUMAN_FILES = {
    "selection": "selection_record.json",
    "validation": "eval_validation_vd_merged_2026-11-29.json",
    "test": "eval_test_vd_merged_2026-11-29.json",
}
PROXY = REPO / "experiments" / "runs" / "proxy_validation.json"
RUNS = {"model_b": REPO / "experiments" / "runs" / "model-b-v1", "model_c": REPO / "experiments" / "runs" / "model-c-v1"}
SEED_RUNS = REPO / "ml" / "artifacts" / "models"
OUT = REPO / "experiments" / "reports" / "presentation"

MODELS = ("bm25", "minilm", "model_b", "model_c")
NAME = {"bm25": "BM25", "minilm": "Model A", "model_b": "Model B", "model_c": "Model C"}
METRICS = (("recall@5", "Recall@5"), ("mrr@10", "MRR@10"), ("ndcg@10", "nDCG@10"))


class EvidenceError(RuntimeError):
    """A source report is missing or does not match its recorded checksum."""


# --- sources ---------------------------------------------------------------------------

def verified_reports(folder: Path = HUMAN_DIR) -> dict[str, dict]:
    """Load the human-evaluation files after checking each against SHA256SUMS."""
    sums_path = folder / "SHA256SUMS"
    if not sums_path.is_file():
        raise EvidenceError(f"{sums_path} not found")
    sums = {}
    for line in sums_path.read_text("utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.lstrip("*")] = digest
    out = {}
    for key, name in HUMAN_FILES.items():
        path = folder / name
        if name not in sums:
            raise EvidenceError(f"{name} is not listed in {sums_path}")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != sums[name]:
            raise EvidenceError(f"checksum mismatch for {path}")
        out[key] = {"data": json.loads(data.decode("utf-8")), "sha256": digest, "path": path}
    if out["validation"]["data"].get("split") != "validation" or out["test"]["data"].get("split") != "test":
        raise EvidenceError("validation/test reports are not the expected splits")
    if not out["test"]["data"].get("final_test"):
        raise EvidenceError("the test report is not marked final_test")
    return out


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


# --- charts ----------------------------------------------------------------------------

def _svg_open(w: int, h: int, title: str, source: str) -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="Helvetica, Arial, sans-serif" role="img" aria-label="{escape(title)}">',
            f'<title>{escape(title)}</title><desc>Source: {escape(source)}</desc>',
            f'<rect width="{w}" height="{h}" fill="{SURFACE}"/>']


def _bar(x: float, y: float, w: float, h: float, color: str) -> str:
    """Bar anchored to the baseline with a 4px rounded data end (top corners only)."""
    if h <= 0:
        return f'<line x1="{x:.1f}" x2="{x + w:.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="2"/>'
    r = min(4.0, w / 2, h)
    return (f'<path d="M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} '
            f'H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z" fill="{color}"/>')


def grouped_bars(title: str, subtitle: str, categories: list[str],
                 series: list[tuple[str, list[float]]], y_label: str, source: str,
                 y_max: float = 1.0) -> str:
    """Categories on x, up to three series per category on one 0..y_max axis, values labelled."""
    if len(series) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} series (fixed palette order, never cycled)")
    w, h, left, right, top, bottom = 720, 400, 60, 24, 92, 56
    plot_w, plot_h = w - left - right, h - top - bottom
    group = plot_w / len(categories)
    bar_w = min(30.0, (group * 0.72 - 2 * (len(series) - 1)) / len(series))
    span = bar_w * len(series) + 2 * (len(series) - 1)

    def sy(v: float) -> float:
        return top + (1 - v / y_max) * plot_h

    out = _svg_open(w, h, title, source)
    out.append(f'<text x="{left}" y="24" font-size="16" font-weight="600" fill="{INK}">{escape(title)}</text>')
    out.append(f'<text x="{left}" y="44" font-size="12" fill="{MUTED}">{escape(subtitle)}</text>')
    lx = left
    for i, (name, _) in enumerate(series):  # legend (always present for >= 2 series)
        out.append(f'<rect x="{lx}" y="58" width="12" height="12" rx="2" fill="{SERIES[i]}"/>')
        out.append(f'<text x="{lx + 18}" y="68" font-size="12" fill="{INK}">{escape(name)}</text>')
        lx += 44 + 8 * len(name)
    for i in range(5):
        v = y_max * i / 4
        out.append(f'<line x1="{left}" x2="{w - right}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{left - 8}" y="{sy(v) + 4:.1f}" font-size="11" fill="{MUTED}" '
                   f'text-anchor="end">{v:.2f}</text>')
    out.append(f'<text x="14" y="{top + plot_h / 2:.1f}" font-size="12" fill="{MUTED}" text-anchor="middle" '
               f'transform="rotate(-90 14 {top + plot_h / 2:.1f})">{escape(y_label)}</text>')
    for c, label in enumerate(categories):
        x0 = left + c * group + (group - span) / 2
        for s, (name, values) in enumerate(series):
            v = values[c]
            x = x0 + s * (bar_w + 2)
            y = sy(v)
            out.append(f'<g><title>{escape(f"{label}, {name}: {v:.3f}")}</title>'
                       + _bar(x, y, bar_w, top + plot_h - y, SERIES[s]) + "</g>")
            out.append(f'<text x="{x + bar_w / 2:.1f}" y="{y - 5:.1f}" font-size="10" fill="{INK}" '
                       f'text-anchor="middle">{v:.3f}</text>')
        out.append(f'<text x="{left + c * group + group / 2:.1f}" y="{top + plot_h + 22:.1f}" font-size="13" '
                   f'fill="{INK}" text-anchor="middle">{escape(label)}</text>')
    out.append(f'<line x1="{left}" x2="{w - right}" y1="{top + plot_h}" y2="{top + plot_h}" stroke="{MUTED}"/>')
    out.append("</svg>")
    return "\n".join(out)


def interval_plot(title: str, subtitle: str, rows: list[tuple[str, float, float | None, float | None]],
                  x_label: str, source: str) -> str:
    """Single-series dot + 95% interval rows around zero; rows without an interval show a dot only."""
    w, left, right, top, row_h = 720, 250, 48, 64, 40
    h = top + len(rows) * row_h + 56
    values = [v for _, m, lo, hi in rows for v in (m, lo, hi) if v is not None]
    extent = round(max(0.01, *(abs(v) for v in values)) * 1.15 + 0.005, 2)

    def sx(v: float) -> float:
        return left + (v + extent) / (2 * extent) * (w - left - right)

    out = _svg_open(w, h, title, source)
    out.append(f'<text x="16" y="24" font-size="16" font-weight="600" fill="{INK}">{escape(title)}</text>')
    out.append(f'<text x="16" y="44" font-size="12" fill="{MUTED}">{escape(subtitle)}</text>')
    for t in (-extent, -extent / 2, 0.0, extent / 2, extent):
        dash = "" if t == 0 else ' stroke-dasharray="2 4"'
        out.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{top - 4}" y2="{h - 44}" stroke="{GRID}"{dash}/>')
        out.append(f'<text x="{sx(t):.1f}" y="{h - 28}" font-size="11" fill="{MUTED}" text-anchor="middle">'
                   f'{t:+.2f}</text>')
    out.append(f'<line x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{top - 4}" y2="{h - 44}" stroke="{MUTED}" '
               'stroke-width="1.25"/>')
    out.append(f'<text x="{(left + w - right) / 2:.1f}" y="{h - 8}" font-size="12" fill="{MUTED}" '
               f'text-anchor="middle">{escape(x_label)}</text>')
    color = SERIES[0]
    for i, (label, mean, lo, hi) in enumerate(rows):
        cy = top + i * row_h + row_h / 2
        tip = f"{label}: {mean:+.4f}" + (f", 95% interval {lo:+.4f} to {hi:+.4f}" if lo is not None else "")
        out.append(f'<g><title>{escape(tip)}</title>')
        out.append(f'<text x="16" y="{cy + 4:.1f}" font-size="13" fill="{INK}">{escape(label)}</text>')
        if lo is not None and hi is not None:
            out.append(f'<line x1="{sx(lo):.1f}" x2="{sx(hi):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" stroke="{color}" '
                       'stroke-width="2" stroke-linecap="round"/>')
            for end in (lo, hi):
                out.append(f'<line x1="{sx(end):.1f}" x2="{sx(end):.1f}" y1="{cy - 6:.1f}" y2="{cy + 6:.1f}" '
                           f'stroke="{color}" stroke-width="2" stroke-linecap="round"/>')
        out.append(f'<circle cx="{sx(mean):.1f}" cy="{cy:.1f}" r="5" fill="{color}" stroke="{SURFACE}" '
                   'stroke-width="2"/>')
        out.append(f'<text x="{w - 4}" y="{cy + 4:.1f}" font-size="11" fill="{INK}" text-anchor="end">'
                   f'{mean:+.3f}</text></g>')
    out.append("</svg>")
    return "\n".join(out)


# --- assembly --------------------------------------------------------------------------

def _means(report: dict, key: str = "mean") -> dict[str, dict[str, float]]:
    return {m: report["results"][m][key] for m in MODELS}


def _comparison(report: dict, name: str) -> dict | None:
    return (report.get("comparisons", {}).get(name) or {}).get("bootstrap_mrr@10")


def build(out: Path = OUT, human_dir: Path = HUMAN_DIR, proxy_path: Path = PROXY,
          runs: dict[str, Path] | None = None, seed_runs: Path = SEED_RUNS) -> list[Path]:
    reports = verified_reports(human_dir)
    val, test, sel = reports["validation"]["data"], reports["test"]["data"], reports["selection"]["data"]
    proxy = json.loads(proxy_path.read_text("utf-8"))
    selected = sel["selected_model"]["label"]
    labels = [NAME[m] + (" (selected)" if m == selected else "") for m in MODELS]
    nv, nt, np_ = val["num_queries"], test["num_queries"], proxy["num_queries"]
    src_val = f"{_rel(reports['validation']['path'])} (sha256 {reports['validation']['sha256'][:12]})"
    src_test = f"{_rel(reports['test']['path'])} (sha256 {reports['test']['sha256'][:12]})"
    src_proxy = _rel(proxy_path)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def save(name: str, text: str) -> None:
        path = out / name
        path.write_text(text, "utf-8")
        written.append(path)

    pm, vm, tm = _means(proxy), _means(val), _means(test)
    save("01_proxy_vs_human_mrr10.svg", grouped_bars(
        "MRR@10: generated proxy vs human-written queries",
        f"Proxy = {np_} GENERATED validation queries; human validation = {nv}, final test = {nt} "
        "(single annotator)", labels,
        [(f"Proxy ({np_})", [pm[m]["mrr@10"] for m in MODELS]),
         (f"Human validation ({nv})", [vm[m]["mrr@10"] for m in MODELS]),
         (f"Final test ({nt})", [tm[m]["mrr@10"] for m in MODELS])],
        "MRR@10", f"{src_proxy}; {src_val}; {src_test}"))
    save("02_human_validation_metrics.svg", grouped_bars(
        f"Human validation: {nv} single-annotator queries",
        f"Model-selection set: {NAME[selected]} selected on {METRIC_NAME.get(sel['primary_metric'], sel['primary_metric'])} "
        "before testing; no difference is statistically significant",
        labels, [(lbl, [vm[m][k] for m in MODELS]) for k, lbl in METRICS], "score", src_val))
    save("03_final_test_metrics.svg", grouped_bars(
        f"Final held-out test: {nt} single-annotator queries (evaluated once)",
        "Report only: the selection was fixed before this run. Too few queries to rank the models",
        labels, [(lbl, [tm[m][k] for m in MODELS]) for k, lbl in METRICS], "score", src_test))

    val_rows: list[tuple[str, float, float | None, float | None]] = []
    for name in ("model_b_vs_minilm", "model_c_vs_model_b", "model_c_vs_bm25"):
        b = _comparison(val, name)
        if b:
            t, c = name.split("_vs_")
            val_rows.append((f"{NAME[t]} minus {NAME[c]}", b["mean_difference"], *b["ci95"]))
    save("04_human_validation_bootstrap_mrr10.svg", interval_plot(
        f"Human validation: paired differences in MRR@10 ({nv} queries)",
        "Dot = mean difference; line = 95% paired bootstrap interval (10,000 resamples; query sampling only)",
        val_rows, "difference in MRR@10", src_val))

    cb_rows: list[tuple[str, float, float | None, float | None]] = []
    try:
        seeds = collect(seed_runs, "v2")
    except OSError:
        seeds = {}
    for seed in sorted(set(seeds.get("b", {})) & set(seeds.get("c", {}))):
        cb_rows.append((f"Proxy, v2 seed {seed} (point)", seeds["c"][seed]["mrr@10"] - seeds["b"][seed]["mrr@10"],
                        None, None))
    for label, report in ((f"Proxy, v1 ({np_} generated)", proxy), (f"Human validation ({nv})", val),
                          (f"Final test ({nt})", test)):
        b = _comparison(report, "model_c_vs_model_b")
        if b:
            cb_rows.append((label, b["mean_difference"], *b["ci95"]))
    save("05_model_c_minus_b_controlled.svg", interval_plot(
        "Controlled experiment: Model C minus Model B (only hard negatives differ)",
        "MRR@10 difference; seed rows are single points (no interval); right of zero favours Model C",
        cb_rows, "Model C minus Model B, MRR@10",
        f"{src_proxy}; {src_val}; {src_test}; {_rel(seed_runs)}/model-*-v2-s*"))

    loaded = {label: load_run(path) for label, path in (runs or RUNS).items()}
    for label, run in loaded.items():
        run_figures(label, run, out)
        written += [out / f"loss_{label}.svg", out / f"loss_{label}.csv"]
    compare_figures(loaded, out)
    written += [p for p in (out / "validation_loss_compare.svg", out / "proxy_mrr_compare.svg") if p.is_file()]

    save("tables.md", tables(reports, proxy, src_proxy, seeds, written))
    return written


METRIC_NAME = {k: v for k, v in METRICS}


def _f(v: float | None) -> str:
    return "" if v is None else f"{v:.4f}"


def tables(reports: dict, proxy: dict, src_proxy: str, seeds: dict, written: list[Path]) -> str:
    val, test, sel = reports["validation"]["data"], reports["test"]["data"], reports["selection"]["data"]
    selected = sel["selected_model"]["label"]
    lines = ["# Final evaluation tables (generated by `python -m reports.evaluation_figures`; do not edit)", "",
             "Three evaluations, never mixed:", "",
             f"- **PROXY**: {proxy['num_queries']} generated validation queries (`{src_proxy}`). Checkpoint "
             "selection signal; not human judgments.",
             f"- **HUMAN VALIDATION**: {val['num_queries']} human-written queries, single annotator "
             f"(`{_rel(reports['validation']['path'])}`, sha256 `{reports['validation']['sha256']}`).",
             f"- **FINAL TEST**: {test['num_queries']} human-written queries, single annotator, evaluated once "
             f"(`{_rel(reports['test']['path'])}`, sha256 `{reports['test']['sha256']}`).", "",
             f"Selected before the test: **{NAME[selected]}** (`{sel['selected_model']['run']}`), primary metric "
             f"**{METRIC_NAME.get(sel['primary_metric'], sel['primary_metric'])}**, recorded {sel['written_at']} "
             f"(`selection_record.json`, sha256 `{reports['selection']['sha256']}`). Selected, not shown to be "
             "statistically better.", "",
             f"Split assignment `{val['provenance']['split_assignment_fingerprint']}`; corpus "
             f"`{val['provenance']['corpus_fingerprint']}` ({val['corpus_size']} records).", ""]

    def metric_table(title: str, report: dict, key: str = "mean", fmr: bool = True) -> None:
        lines.extend([f"## {title}", "",
                      "| system | Recall@5 | MRR@10 | nDCG@10 |" + (" FMR@1 (n/N) |" if fmr else ""),
                      "|---|---:|---:|---:|" + ("---:|" if fmr else "")])
        for m in MODELS:
            mean = report["results"][m][key]
            row = f"| {NAME[m]}{' (selected)' if m == selected else ''} | " + " | ".join(
                _f(mean[k]) for k, _ in METRICS) + " |"
            if fmr:
                f = report["results"][m]["false_match_rate@1"]
                row += f" {f['value']:.4f} ({f['numerator']}/{f['denominator']}) |"
            lines.append(row)
        lines.append("")

    metric_table(f"PROXY: generated validation queries ({proxy['num_queries']})", proxy)
    metric_table(f"HUMAN VALIDATION ({val['num_queries']} queries, {val['num_relevant_judgments']} judgments)", val)
    metric_table("HUMAN VALIDATION, in-split judgments only "
                 f"({val['relevant_judgments_outside_query_split']} of {val['num_relevant_judgments']} judgments "
                 "point outside the validation split)", val, "mean_in_split_judgments_only", fmr=False)
    metric_table(f"FINAL TEST ({test['num_queries']} queries, {test['num_relevant_judgments']} judgments, run once)",
                 test)
    metric_table("FINAL TEST, in-split judgments only "
                 f"({test['relevant_judgments_outside_query_split']} of {test['num_relevant_judgments']} judgments "
                 "point outside the test split)", test, "mean_in_split_judgments_only", fmr=False)

    lines.extend(["## Paired differences in MRR@10 (95% bootstrap CI over queries; excludes seed variance)", "",
                  "| evaluation | comparison | mean | 95% CI | better / worse / tied | CI excludes 0 |",
                  "|---|---|---:|---|---|---|"])
    for label, report in (("PROXY", proxy), ("HUMAN VALIDATION", val), ("FINAL TEST", test)):
        for name, comp in report.get("comparisons", {}).items():
            b = comp["bootstrap_mrr@10"]
            t, c = name.split("_vs_")
            lines.append(f"| {label} | {NAME[t]} minus {NAME[c]} | {b['mean_difference']:+.4f} | "
                         f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | {b['better']} / {b['worse']} / {b['ties']} | "
                         f"{'yes' if b['ci_excludes_zero'] else 'no'} |")
    lines.append("")
    if seeds.get("b") and seeds.get("c"):
        lines.extend(["## Controlled experiment, multi-seed (PROXY, best-epoch checkpoint)", "",
                      "| seed | Model B MRR@10 | Model C MRR@10 | C minus B |", "|---:|---:|---:|---:|"])
        for seed in sorted(set(seeds["b"]) & set(seeds["c"])):
            b, c = seeds["b"][seed]["mrr@10"], seeds["c"][seed]["mrr@10"]
            lines.append(f"| {seed} | {b:.4f} | {c:.4f} | {c - b:+.4f} |")
        lines.append("")
    lines.extend(["## Limitations to state with these numbers", "",
                  f"- {val['num_queries']} validation and {test['num_queries']} test queries, all written and judged "
                  "by one person (no independent review); some queries are close paraphrases, so there are fewer "
                  "independent questions than queries.",
                  "- Unjudged notices count as non-relevant (judgments may be incomplete).",
                  "- Bootstrap intervals cover query sampling only, not training-seed variance.",
                  "- The proxy is generated from the same templates used for training and is near its ceiling.", "",
                  "## Files", ""])
    lines.extend(f"- `{_rel(p)}`" for p in written)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Final-evaluation presentation figures from saved reports.")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    try:
        written = build(args.out)
    except (EvidenceError, FileNotFoundError, KeyError, ValueError) as error:
        print(f"Figures not generated: {error}")
        return 2
    for path in written:
        print(f"wrote {_rel(path)}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
