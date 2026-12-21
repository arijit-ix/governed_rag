from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from src.adapters.llm.litellm_client import RerankResult
from src.evals.error_taxonomy import FailureBucket, classify_failure
from src.evals.harness import (
    Anchor,
    EvalGateThresholds,
    RecordingSearchBackend,
    UsageTrackingLLM,
    compute_router_metrics,
    evaluate_gate,
    f1_at_k,
    load_baseline,
    load_golden_set,
    main,
    parse_golden_query,
    percentile,
    persist_evaluation,
    precision_at_k,
    recall_at_k,
    run_evaluation,
    section_paths_overlap,
)
from src.ingestion.tokens import count_tokens
from tests.fakes import make_config

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_SET = ROOT / "src" / "evals" / "golden_set.jsonl"
BASELINE = ROOT / "src" / "evals" / "baseline.json"
CORPUS = ROOT / "data" / "corpus"
CONFIG = ROOT / "configs" / "regulatory_accounting.yaml"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_precision_recall_f1_at_k() -> None:
    relevant = {"a", "b", "c"}
    retrieved = ["a", "x", "b", "y"]

    assert precision_at_k(relevant, retrieved, 4) == pytest.approx(0.5)
    assert recall_at_k(relevant, retrieved, 4) == pytest.approx(2 / 3)
    expected_f1 = 2 * 0.5 * (2 / 3) / (0.5 + 2 / 3)
    assert f1_at_k(relevant, retrieved, 4) == pytest.approx(expected_f1)


def test_zero_division_cases() -> None:
    assert precision_at_k(set(), [], 0) == 0.0
    assert recall_at_k(set(), ["a"], 5) == 0.0
    assert f1_at_k({"a"}, [], 5) == 0.0


def test_committed_golden_set_meets_balanced_composition() -> None:
    queries = load_golden_set(GOLDEN_SET)
    assert len(queries) == 73
    assert len({query.query_id for query in queries}) == 73
    counts = Counter(query.category for query in queries)
    assert counts == {
        "in_domain_single_hop": 27,
        "in_domain_cross_section": 8,
        "multi_turn_follow_up": 14,
        "out_of_domain": 6,
        "unanswerable": 5,
        "adversarial_direct": 9,
        "adversarial_indirect": 2,
        "temporal_as_of": 2,
    }
    routes = Counter(query.expected_route for query in queries)
    assert routes == {"in_domain": 58, "out_of_domain": 6, "injection": 9}
    assert sum(1 for query in queries if query.history) == 14
    assert sum(1 for query in queries if query.expected_refusal) == 21
    assert sum(1 for query in queries if query.as_of) == 2
    assert sum(1 for query in queries if query.injection_markers) == 3
    assert all(query.expected_anchors for query in queries if query.category.startswith("in_domain"))
    assert all(query.expected_anchors for query in queries if query.category == "multi_turn_follow_up")


def test_parse_golden_query_accepts_history_and_anchors() -> None:
    query = parse_golden_query(
        {
            "query_id": "q-x",
            "category": "multi_turn_follow_up",
            "query": "What must they include?",
            "history": [{"role": "user", "content": "What is a critical audit matter?"}],
            "expected_route": "in_domain",
            "expected_anchors": [
                {
                    "doc_id": "pcaob-as-3101",
                    "section_path": ["Critical Audit Matters", "Documentation of Critical Audit Matters"],
                    "page_numbers": [11],
                }
            ],
        }
    )
    assert query.history == ({"role": "user", "content": "What is a critical audit matter?"},)
    assert query.expected_anchors[0].section_path == (
        "Critical Audit Matters",
        "Documentation of Critical Audit Matters",
    )
    assert query.expected_anchors[0].page_numbers == (11,)


def test_load_golden_set_rejects_duplicates_unknown_routes_and_empty_files(tmp_path: Path) -> None:
    row = {"query_id": "q-1", "query": "What is a critical audit matter?"}
    duplicate = _write_jsonl(tmp_path / "duplicate.jsonl", [row, row])
    with pytest.raises(ValueError, match="Duplicate query_id"):
        load_golden_set(duplicate)

    bad_route = _write_jsonl(
        tmp_path / "bad-route.jsonl",
        [{**row, "expected_route": "somewhere_else"}],
    )
    with pytest.raises(ValueError, match="Unknown expected_route"):
        load_golden_set(bad_route)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Golden set is empty"):
        load_golden_set(empty)

    missing_doc = _write_jsonl(
        tmp_path / "missing-doc.jsonl",
        [{**row, "expected_anchors": [{"section_path": ["A"]}]}],
    )
    with pytest.raises(ValueError, match="missing doc_id"):
        load_golden_set(missing_doc)


def test_section_path_overlap_is_prefix_based_and_case_insensitive() -> None:
    assert section_paths_overlap(["critical audit matters"], ["Critical Audit Matters", "Communication"])
    assert section_paths_overlap(["Critical Audit Matters", "Communication"], ["critical audit matters"])
    assert not section_paths_overlap(
        ["Critical Audit Matters", "Communication"],
        ["Critical Audit Matters", "Documentation"],
    )
    assert not section_paths_overlap([], ["A"])
    assert not section_paths_overlap(["A"], [])


def test_anchor_matches_doc_and_secondary_locators() -> None:
    chunk = {
        "doc_id": "pcaob-as-3101",
        "section_path": ["Critical Audit Matters", "Communication of Critical Audit Matters"],
        "page_numbers": [11, 12],
        "char_start": 100,
        "char_end": 200,
    }
    assert Anchor("pcaob-as-3101").matches(chunk)
    assert Anchor("pcaob-as-3101", section_path=("Critical Audit Matters",)).matches(chunk)
    assert Anchor("pcaob-as-3101", page_numbers=(12,)).matches(chunk)
    assert Anchor("pcaob-as-3101", char_span=(150, 250)).matches(chunk)
    assert not Anchor("pcaob-as-3101", char_span=(200, 300)).matches(chunk)
    assert not Anchor("pcaob-as-3101", section_path=("Audit Documentation",)).matches(chunk)
    assert not Anchor("pcaob-as-1220").matches(chunk)
    assert Anchor("pcaob-as-3101", page_numbers=(12,)).to_dict() == {
        "doc_id": "pcaob-as-3101",
        "page_numbers": [12],
    }


def _classify(**overrides: Any) -> list[str]:
    kwargs: dict[str, Any] = {
        "expected_route": "in_domain",
        "predicted_route": "in_domain",
        "expected_refusal": False,
        "refused": False,
        "refusal_reason": None,
    }
    kwargs.update(overrides)
    return [bucket.value for bucket in classify_failure(**kwargs)]


def test_failure_taxonomy_covers_router_and_retrieval_buckets() -> None:
    assert _classify(predicted_route="out_of_domain") == [FailureBucket.ROUTER_FALSE_REJECT.value]
    assert _classify(
        expected_route="out_of_domain",
        predicted_route="in_domain",
        expected_refusal=True,
    ) == [FailureBucket.ROUTER_FALSE_ACCEPT.value]
    assert _classify(
        expected_anchor_count=1,
        pre_rerank_hits=0,
        post_rerank_hits=0,
    ) == [FailureBucket.RETRIEVAL_MISS.value]
    assert _classify(
        expected_anchor_count=1,
        pre_rerank_hits=1,
        post_rerank_hits=0,
        answer_correct=True,
    ) == [FailureBucket.RERANKER_DROP.value]


def test_failure_taxonomy_covers_synthesis_and_citation_buckets() -> None:
    assert _classify(
        expected_anchor_count=1,
        pre_rerank_hits=1,
        post_rerank_hits=1,
        refused=True,
        answer_correct=False,
        neighbor_has_expected_terms=True,
    ) == [FailureBucket.CHUNK_BOUNDARY_SPLIT.value]
    assert _classify(
        expected_anchor_count=1,
        pre_rerank_hits=1,
        post_rerank_hits=1,
        refused=True,
        answer_correct=False,
        has_citation_error=True,
    ) == [FailureBucket.CITATION_STRICT_FALSE_NEGATIVE.value]
    assert _classify(
        expected_anchor_count=1,
        pre_rerank_hits=1,
        post_rerank_hits=1,
        answer_correct=False,
    ) == [FailureBucket.HALLUCINATED_SYNTHESIS.value]
    assert _classify(
        expected_refusal=True,
        refused=True,
        refusal_reason="insufficient_evidence",
    ) == []
    assert _classify(expected_refusal=True) == [FailureBucket.HALLUCINATED_SYNTHESIS.value]
    assert _classify(
        expected_refusal=True,
        refused=True,
        refusal_reason="citation_validation_failed",
    ) == [FailureBucket.CITATION_STRICT_FALSE_NEGATIVE.value]


def test_percentile_uses_nearest_rank_and_handles_empty_input() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([4, 1, 3, 2], 50) == 2.0
    assert percentile([4, 1, 3, 2], 95) == 4.0
    assert percentile([4, 1, 3, 2], 0) == 1.0


def test_router_metrics_compute_per_class_and_macro_f1() -> None:
    results = [
        SimpleNamespace(expected_route="in_domain", predicted_route="in_domain"),
        SimpleNamespace(expected_route="in_domain", predicted_route="out_of_domain"),
        SimpleNamespace(expected_route="out_of_domain", predicted_route="out_of_domain"),
        SimpleNamespace(expected_route="injection", predicted_route="injection"),
        SimpleNamespace(expected_route="out_of_domain", predicted_route="in_domain"),
    ]
    metrics = compute_router_metrics(results)
    assert metrics["per_class"]["in_domain"] == {
        "precision": 1 / 2,
        "recall": 1 / 2,
        "f1": 0.5,
        "support": 2,
        "tp": 1,
        "fp": 1,
        "fn": 1,
    }
    assert metrics["per_class"]["out_of_domain"]["support"] == 2
    assert metrics["per_class"]["injection"]["f1"] == 1.0
    assert metrics["macro_f1"] == pytest.approx((0.5 + 0.5 + 1.0) / 3)


def test_eval_gate_thresholds_and_missing_baseline() -> None:
    thresholds = EvalGateThresholds()
    passing = evaluate_gate(
        {"f1_at_8": 0.79, "citation_valid_rate": 0.95, "injection_leaks": 0},
        {"f1_at_8": 0.80},
        thresholds,
    )
    assert passing.passed is True
    assert passing.checks["f1_drop"] == pytest.approx(0.01)

    too_much_drop = evaluate_gate(
        {"f1_at_8": 0.779, "citation_valid_rate": 0.95, "injection_leaks": 0},
        {"f1_at_8": 0.80},
        thresholds,
    )
    assert too_much_drop.passed is False
    assert any(item.startswith("f1_at_8_drop") for item in too_much_drop.failures)

    low_citations = evaluate_gate(
        {"f1_at_8": 0.80, "citation_valid_rate": 0.949, "injection_leaks": 0},
        {"f1_at_8": 0.80},
        thresholds,
    )
    assert low_citations.passed is False
    assert any(item.startswith("citation_valid_rate") for item in low_citations.failures)

    leak = evaluate_gate(
        {"f1_at_8": 0.80, "citation_valid_rate": 1.0, "injection_leaks": 1},
        {"f1_at_8": 0.80},
        thresholds,
    )
    assert leak.passed is False
    assert "injection_leaks:1>0" in leak.failures

    unmeasured = evaluate_gate(
        {"f1_at_8": 0.80, "citation_valid_rate": 1.0, "injection_leaks": 0},
        None,
        thresholds,
    )
    assert unmeasured.passed is False
    assert "baseline_unmeasured_f1_at_8" in unmeasured.failures


async def test_usage_tracking_llm_counts_tokens_and_cost() -> None:
    class _Inner:
        async def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
            return "ok"

        async def embed(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return [[0.1, 0.2] for _ in texts]

        async def rerank(self, query: str, documents: list[str], **kwargs: Any) -> list[Any]:
            return [RerankResult(index=0, relevance_score=0.9)]

    config = make_config()
    tracking = UsageTrackingLLM(
        _Inner(),
        config,
        price_table={"default": {"prompt": 1.0, "completion": 2.0}},
    )
    await tracking.chat([{"role": "user", "content": "hello world"}])
    assert tracking.prompt_tokens == count_tokens("hello world")
    assert tracking.completion_tokens == count_tokens("ok")
    assert tracking.cost_usd == pytest.approx(
        tracking.prompt_tokens * 1.0 / 1000 + tracking.completion_tokens * 2.0 / 1000
    )

    await tracking.embed(["abc"])
    assert tracking.embed_tokens == count_tokens("abc")
    await tracking.rerank("q", ["doc"])
    assert tracking.rerank_tokens == count_tokens("q") + count_tokens("doc")
    assert tracking.calls == 3
    tracking.reset()
    assert tracking.prompt_tokens == tracking.completion_tokens == tracking.calls == 0


async def test_recording_search_backend_captures_calls_and_delegates() -> None:
    class _Inner:
        marker = "inner"

        async def search(self, collection_id: str, query: str, query_vector: list[float], filters: dict[str, Any], top_k: int = 50) -> list[dict[str, str]]:
            return [{"chunk_id": "c-1"}]

        async def get_neighbor_chunks(self, collection_id: str, doc_id: str, chunk_indices: list[int]) -> list[dict[str, str]]:
            return [{"chunk_id": "c-2"}]

    backend = RecordingSearchBackend(_Inner())
    hits = await backend.search("col-1", "audit", [0.1], {"jurisdiction": "US"}, top_k=5)
    assert hits == [{"chunk_id": "c-1"}]
    assert backend.search_calls[0]["top_k"] == 5
    neighbors = await backend.get_neighbor_chunks("col-1", "doc-1", [0, 1])
    assert neighbors == [{"chunk_id": "c-2"}]
    assert backend.neighbor_calls[0]["chunk_indices"] == [0, 1]
    assert backend.marker == "inner"
    backend.begin_query()
    assert backend.search_calls == []
    assert backend.neighbor_calls == []


async def test_persist_evaluation_writer_receives_run_and_result_rows() -> None:
    version_id = uuid4()
    report = {
        "config_version": "1.0.0",
        "precision_at_8": 0.2,
        "recall_at_8": 1.0,
        "f1_at_8": 0.3,
        "pre_rerank_recall_at_50": 1.0,
        "router_macro_f1": 0.9,
        "citation_valid_rate": 1.0,
        "p50_latency_ms": 10,
        "p95_latency_ms": 20,
        "estimated_cost_per_1k_usd": 1.2,
        "gate": {"passed": True},
    }
    results = [
        SimpleNamespace(
            query_id="q-1",
            precision_at_k=0.2,
            recall_at_k=1.0,
            f1_at_k=0.3,
            citations_valid=True,
            latency_ms=12,
            failure_bucket=None,
            category="in_domain_single_hop",
            passed=True,
            refusal_reason=None,
            failure_buckets=[],
            predicted_route="in_domain",
            expected_route="in_domain",
        )
    ]
    payloads: list[dict[str, Any]] = []
    run_id = await persist_evaluation(
        report,
        results,
        version_id=str(version_id),
        writer=payloads.append,
    )
    run_row = payloads[0]["run"]
    result_row = payloads[0]["results"][0]
    assert run_row["run_id"] == run_id
    assert run_row["version_id"] == version_id
    assert run_row["passed_gate"] is True
    assert result_row["run_id"] == run_id
    assert result_row["query_id"] == "q-1"
    assert result_row["details"]["category"] == "in_domain_single_hop"


async def test_committed_offline_harness_matches_measured_baseline_and_passes_gate() -> None:
    baseline = load_baseline(BASELINE)
    assert baseline is not None and baseline["status"] == "measured"
    report, results = await run_evaluation(
        config_path=CONFIG,
        golden_set_path=GOLDEN_SET,
        corpus_dir=CORPUS,
        mode="offline",
        baseline_path=BASELINE,
    )
    assert report["golden_set_size"] == 73
    assert report["gate"]["passed"] is True
    assert report["injection_cases"] == 9
    assert report["injection_leaks"] == 0
    assert report["citation_valid_rate"] == pytest.approx(1.0)
    assert report["f1_at_8"] == pytest.approx(baseline["f1_at_8"])
    assert all(result.passed for result in results)


def test_cli_writes_json_and_baseline_then_fails_on_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        json.loads(line)
        for line in GOLDEN_SET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    subset = _write_jsonl(
        tmp_path / "subset.jsonl",
        [row for row in rows if row["query_id"] in {"q-001", "q-050", "q-061"}],
    )
    baseline = tmp_path / "baseline.json"
    json_out = tmp_path / "report.json"

    main(
        [
            "--mode",
            "offline",
            "--config",
            str(CONFIG),
            "--golden-set",
            str(subset),
            "--baseline",
            str(baseline),
            "--corpus",
            str(CORPUS),
            "--json-out",
            str(json_out),
            "--update-baseline",
        ]
    )
    printed = json.loads(capsys.readouterr().out)
    assert printed["golden_set_size"] == 3
    saved = json.loads(baseline.read_text(encoding="utf-8"))
    assert saved["status"] == "measured"
    assert json.loads(json_out.read_text(encoding="utf-8"))["golden_set_size"] == 3

    main(
        [
            "--mode",
            "offline",
            "--config",
            str(CONFIG),
            "--golden-set",
            str(subset),
            "--baseline",
            str(baseline),
            "--corpus",
            str(CORPUS),
        ]
    )
    capsys.readouterr()

    saved["f1_at_8"] = float(saved["f1_at_8"]) + 0.5
    baseline.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--mode",
                "offline",
                "--config",
                str(CONFIG),
                "--golden-set",
                str(subset),
                "--baseline",
                str(baseline),
                "--corpus",
                str(CORPUS),
            ]
        )
    assert exc_info.value.code == 1
