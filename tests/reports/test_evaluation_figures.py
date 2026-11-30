"""Final-evaluation figures: read only checksum-verified reports, write only to --out (synthetic data)."""

import hashlib
import json

import pytest

from reports import evaluation_figures as ef

MODELS = ("bm25", "minilm", "model_b", "model_c")


def _report(split, base, n):
    results = {m: {"mean": {"recall@5": base + i / 10, "mrr@10": base + i / 20, "ndcg@10": base},
                   "mean_in_split_judgments_only": {"recall@5": base, "mrr@10": base, "ndcg@10": base},
                   "false_match_rate@1": {"value": 0.5, "numerator": n // 2, "denominator": n}}
               for i, m in enumerate(MODELS)}
    comp = {"bootstrap_mrr@10": {"mean_difference": -0.05, "ci95": [-0.2, 0.1], "ci_excludes_zero": False,
                                 "better": 1, "worse": 2, "ties": n - 3}}
    return {"split": split, "final_test": split == "test", "num_queries": n, "num_relevant_judgments": 2 * n,
            "relevant_judgments_outside_query_split": 1, "corpus_size": 1000, "results": results,
            "comparisons": {"model_c_vs_model_b": comp, "model_b_vs_minilm": comp},
            "provenance": {"split_assignment_fingerprint": "f" * 64, "corpus_fingerprint": "c" * 64}}


def _evidence(folder, tamper=False):
    folder.mkdir()
    files = {
        ef.HUMAN_FILES["selection"]: {"written_at": "2026-01-01T00:00:00+00:00", "primary_metric": "mrr@10",
                                      "selected_model": {"label": "model_b", "run": "model-b-v1"}},
        ef.HUMAN_FILES["validation"]: _report("validation", 0.4, 16),
        ef.HUMAN_FILES["test"]: _report("test", 0.8, 6),
    }
    lines = []
    for name, data in files.items():
        raw = json.dumps(data).encode()
        (folder / name).write_bytes(raw)
        lines.append(f"{hashlib.sha256(raw).hexdigest()} *{name}")
    (folder / "SHA256SUMS").write_text("\n".join(lines) + "\n", "utf-8")
    if tamper:
        (folder / ef.HUMAN_FILES["test"]).write_text(json.dumps(_report("test", 0.9, 6)), "utf-8")
    return folder


def _run(root, name):
    run = root / name
    run.mkdir()
    epochs = [{"epoch": e, "train_loss": None if e == 0 else 0.1 / (e + 1), "validation_loss": 0.2 / (e + 1),
               "validation_loss_in_batch_only": 0.05 / (e + 1), "proxy": {"mrr@10": 0.9 + e / 100}}
              for e in range(3)]
    (run / "history.json").write_text(json.dumps({"epochs": epochs}), "utf-8")
    (run / "summary.json").write_text(json.dumps({"best_epoch": 2}), "utf-8")
    (run / "run_info.json").write_text("{}", "utf-8")
    return run


def test_checksum_mismatch_is_refused(tmp_path):
    with pytest.raises(ef.EvidenceError, match="checksum mismatch"):
        ef.verified_reports(_evidence(tmp_path / "human", tamper=True))


def test_build_writes_labelled_figures_and_tables_only_into_out(tmp_path):
    human = _evidence(tmp_path / "human")
    proxy = tmp_path / "proxy.json"
    proxy.write_text(json.dumps(_report("validation", 0.9, 391)), "utf-8")
    runs = {"model_b": _run(tmp_path, "b"), "model_c": _run(tmp_path, "c")}
    out = tmp_path / "out"
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    written = ef.build(out, human, proxy, runs, tmp_path / "no-seeds")

    assert all(p.parent == out for p in written)
    assert all(p.read_bytes() == data for p, data in before.items())          # sources untouched
    bars = (out / "01_proxy_vs_human_mrr10.svg").read_text("utf-8")
    assert "Proxy (391)" in bars and "Human validation (16)" in bars and "Final test (6)" in bars
    assert "Model B (selected)" in bars and "0.400" in bars                   # every bar value labelled
    table = (out / "tables.md").read_text("utf-8")
    assert "Selected before the test: **Model B**" in table
    assert "| HUMAN VALIDATION | Model C minus Model B | -0.0500 | [-0.2000, +0.1000] | 1 / 2 / 13 | no |" in table
    assert (out / "05_model_c_minus_b_controlled.svg").is_file()


def test_grouped_bars_refuses_more_series_than_palette_slots():
    with pytest.raises(ValueError):
        ef.grouped_bars("t", "s", ["a"], [(str(i), [0.5]) for i in range(4)], "y", "src")
