import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import types

import pytest

from app.evaluation import evaluate


def _question(
    question_id="q-1",
    *,
    answerable=True,
    references=None,
    required_facts=None,
):
    return {
        "id": question_id,
        "question": "What is the policy?",
        "answerable": answerable,
        "expected_answer": "The policy answer.",
        "required_facts": (
            ["A required fact"] if required_facts is None else required_facts
        ),
        "relevant_passages": (
            [
                {
                    "source": "sample_1.pdf",
                    "section": "Section 1: Product Terms",
                    "page": 2,
                }
            ]
            if references is None
            else references
        ),
    }


def _dataset(*questions):
    return {
        "schema_version": 1,
        "dataset_id": "unit-test",
        "dataset_version": "1.0.0",
        "questions": list(questions) or [_question()],
    }


def _document(source="sample_1.pdf", page=2, section="Section 1: Product Terms"):
    return SimpleNamespace(
        metadata={"source": source, "page": page, "section": section}
    )


def test_source_and_section_normalization():
    assert evaluate.normalize_source(r"C:\repo\DATA\SAMPLE_1.PDF") == "sample_1.pdf"
    assert (
        evaluate.normalize_section("  SECTION  2:   Interest Rates  ")
        == "section 2: interest rates"
    )
    assert evaluate.normalize_section("Section 2 – Terms") == "section 2 - terms"


def test_retrieval_metrics_deduplicate_source_pages_and_preserve_rank():
    metrics = evaluate.retrieval_metrics(
        [
            {"source": r"backend\data\sample_2.pdf", "page": 8},
            {"source": "SAMPLE_2.PDF", "page": 8},
            {"source": "sample_1.pdf", "page": 2},
        ],
        [{"source": "sample_1.pdf", "section": "S1", "page": 2}],
        k=2,
    )

    assert metrics == {
        "precision_at_k": 0.5,
        "recall_at_k": 1.0,
        "mrr": 0.5,
        "hit_rate_at_k": 1.0,
    }


def test_retrieval_metrics_count_distinct_gold_pages_and_honor_k():
    retrieved = [
        {"source": "sample_1.pdf", "page": 2},
        {"source": "sample_1.pdf", "page": 3},
        {"source": "sample_1.pdf", "page": 4},
    ]
    relevant = [
        {"source": "sample_1.pdf", "page": 2},
        {"source": "sample_1.pdf", "page": 4},
    ]

    assert evaluate.retrieval_metrics(retrieved, relevant, 2) == {
        "precision_at_k": 0.5,
        "recall_at_k": 0.5,
        "mrr": 1.0,
        "hit_rate_at_k": 1.0,
    }


def test_retrieval_metrics_are_zero_for_answerable_no_result():
    assert evaluate.retrieval_metrics([], [{"source": "sample_1.pdf", "page": 2}], 3) == {
        "precision_at_k": 0.0,
        "recall_at_k": 0.0,
        "mrr": 0.0,
        "hit_rate_at_k": 0.0,
    }


def test_retrieval_metrics_missing_page_cannot_match_gold_page():
    assert evaluate.retrieval_metrics(
        [{"source": "sample_1.pdf", "page": None}],
        [{"source": "sample_1.pdf", "page": 2}],
        1,
    ) == {
        "precision_at_k": 0.0,
        "recall_at_k": 0.0,
        "mrr": 0.0,
        "hit_rate_at_k": 0.0,
    }


def test_legacy_comma_separated_pages_metadata_matches_gold_page():
    document = SimpleNamespace(
        metadata={
            "source": "sample_1.pdf",
            "section": "Section 1: Product Terms",
            "pages": "1, 2",
        }
    )

    passages = evaluate._unique_passages([document])

    assert passages == [
        {
            "source": "sample_1.pdf",
            "section": "Section 1: Product Terms",
            "page": 1,
        },
        {
            "source": "sample_1.pdf",
            "section": "Section 1: Product Terms",
            "page": 2,
        },
    ]
    assert evaluate.retrieval_metrics(
        passages,
        [{"source": "sample_1.pdf", "section": "Section 1: Product Terms", "page": 2}],
        k=2,
    ) == {
        "precision_at_k": 0.5,
        "recall_at_k": 1.0,
        "mrr": 0.5,
        "hit_rate_at_k": 1.0,
    }


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_retrieval_metrics_reject_invalid_k(k):
    with pytest.raises(ValueError, match="positive integer"):
        evaluate.retrieval_metrics([], [], k)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda data: data.update(schema_version=2), "schema_version"),
        (lambda data: data["questions"][0].update(extra="bad"), "unexpected"),
        (lambda data: data["questions"][0].update(answerable="yes"), "boolean"),
        (
            lambda data: data["questions"][0]["relevant_passages"][0].update(page=True),
            "positive integer",
        ),
        (
            lambda data: data["questions"][0].update(relevant_passages=[]),
            "must not be empty",
        ),
        (
            lambda data: data["questions"][0].update(
                answerable=False,
                required_facts=["A fact"],
                relevant_passages=[],
            ),
            "must have empty",
        ),
    ],
)
def test_dataset_validation_rejects_malformed_fields(mutate, message):
    dataset = _dataset()
    mutate(dataset)

    with pytest.raises(ValueError, match=message):
        evaluate.evaluate_dataset(dataset, 1, lambda _question, _k: [])


def test_dataset_validation_rejects_duplicate_ids_and_duplicate_labels():
    duplicate_ids = _dataset(_question("same"), _question("same"))
    with pytest.raises(ValueError, match="Duplicate question id"):
        evaluate._validate_dataset(duplicate_ids)

    duplicate_labels = _question(
        references=[
            {
                "source": "sample_1.pdf",
                "section": "Section 1: Product Terms",
                "page": 2,
            },
            {
                "source": "SAMPLE_1.PDF",
                "section": " section 1:  product terms ",
                "page": 2,
            },
        ]
    )
    with pytest.raises(ValueError, match="duplicates a relevant passage"):
        evaluate._validate_dataset(_dataset(duplicate_labels))


def test_evaluate_dataset_reports_page_metrics_and_macro_averages():
    dataset = _dataset(
        _question("first"),
        _question(
            "second",
            references=[{"source": "sample_2.pdf", "section": "Section 2", "page": 3}],
        ),
    )
    calls = []

    def retrieve(question, k):
        calls.append((question, k))
        return [_document("sample_1.pdf", 2), _document("sample_1.pdf", 2)]

    report = evaluate.evaluate_dataset(dataset, k=2, retrieve=retrieve)
    first = report["retrieval"]["questions"][0]

    assert calls == [("What is the policy?", 2), ("What is the policy?", 2)]
    assert report["dataset"]["question_count"] == 2
    assert report["configuration"]["retrieval_metric_granularity"] == "unique_source_page"
    assert first["retrieved_result_count"] == 2
    assert first["retrieved_passages"] == [
        {"source": "sample_1.pdf", "section": "Section 1: Product Terms", "page": 2}
    ]
    assert first["metrics"] == {
        "precision_at_k": 0.5,
        "recall_at_k": 1.0,
        "mrr": 1.0,
        "hit_rate_at_k": 1.0,
    }
    assert report["retrieval"]["aggregate"]["answerable"] == {
        "precision_at_k": 0.25,
        "recall_at_k": 0.5,
        "mrr": 0.5,
        "hit_rate_at_k": 0.5,
    }
    assert len(report["dataset"]["sha256"]) == 64


def test_unanswerable_questions_have_separate_no_result_behavior():
    unknown = _question(
        "unknown",
        answerable=False,
        references=[],
        required_facts=[],
    )
    unknown["question"] = "What is not in the policy?"
    results = iter([[_document()], []])
    report = evaluate.evaluate_dataset(
        _dataset(_question("known"), unknown),
        k=1,
        retrieve=lambda _question, _k: next(results),
    )
    unanswerable = report["retrieval"]["questions"][1]

    assert unanswerable["metrics"] == {
        "precision_at_k": None,
        "recall_at_k": None,
        "mrr": None,
        "hit_rate_at_k": None,
    }
    assert unanswerable["no_result"] is True
    assert report["retrieval"]["aggregate"]["unanswerable_no_result_rate"] == 1.0


def test_malformed_retrieval_metadata_does_not_count_as_an_empty_retrieval():
    report = evaluate.evaluate_dataset(
        _dataset(),
        k=2,
        retrieve=lambda _question, _k: [SimpleNamespace(metadata={"source": "sample_1.pdf"})],
    )

    result = report["retrieval"]["questions"][0]
    assert result["retrieved_result_count"] == 1
    assert result["no_result"] is False
    assert result["retrieved_passages"] == [
        {"source": "sample_1.pdf", "section": None, "page": None}
    ]
    assert result["metrics"]["mrr"] == 0.0


def test_evaluation_uses_only_first_k_results():
    report = evaluate.evaluate_dataset(
        _dataset(),
        k=1,
        retrieve=lambda _question, _k: [
            _document("sample_2.pdf", 1),
            _document("sample_1.pdf", 2),
        ],
    )

    result = report["retrieval"]["questions"][0]
    assert result["retrieved_result_count"] == 1
    assert result["retrieved_passages"] == [
        {"source": "sample_2.pdf", "section": "Section 1: Product Terms", "page": 1}
    ]
    assert result["metrics"]["mrr"] == 0.0


def test_load_benchmark_reports_invalid_json(monkeypatch):
    monkeypatch.setattr(Path, "open", lambda *_args, **_kwargs: io.StringIO("{"))
    with pytest.raises(ValueError, match="invalid JSON"):
        evaluate.load_benchmark("not-used.json")


def test_curated_benchmark_is_versioned_and_covers_six_sources():
    dataset = evaluate.load_benchmark()
    source_names = {
        passage["source"]
        for question in dataset["questions"]
        for passage in question["relevant_passages"]
    }

    assert 20 <= len(dataset["questions"]) <= 30
    assert source_names == {f"sample_{number}.pdf" for number in range(1, 7)}
    assert sum(not q["answerable"] for q in dataset["questions"]) >= 2


def test_answer_review_requires_human_judgment_and_returns_citations():
    calls = []
    doc = _document()

    def generate(question, documents):
        calls.append((question, documents))
        return "Candidate answer, not automatically judged."

    report = evaluate.evaluate_dataset(
        _dataset(),
        k=1,
        retrieve=lambda _question, _k: [doc],
        answer_generator=generate,
        retrieval_config={"search_type": "mmr", "fetch_k": 10},
        answer_config={"provider": "mock", "model": "mock-model", "temperature": 0},
    )

    assert calls == [("What is the policy?", [doc])]
    assert report["configuration"]["retriever"] == {
        "search_type": "mmr",
        "fetch_k": 10,
    }
    assert report["configuration"]["answer_generation"] == {
        "provider": "mock",
        "model": "mock-model",
        "temperature": 0,
    }
    answer_review = report["answer_review"]
    assert answer_review["status"] == "human_review_required"
    assert answer_review["automated_semantic_judging"] is False
    result = answer_review["questions"][0]
    assert result["candidate_answer"] == "Candidate answer, not automatically judged."
    assert result["retrieved_citations"] == [
        {
            "rank": 1,
            "source": "sample_1.pdf",
            "section": "Section 1: Product Terms",
            "page": 2,
        }
    ]
    assert result["human_review"]["correctness"] is None
    assert {item["criterion"] for item in answer_review["rubric"]} == {
        "correctness",
        "groundedness",
        "citation_support",
        "completeness",
    }


def test_answer_review_rejects_non_string_candidate():
    with pytest.raises(ValueError, match="non-string"):
        evaluate.evaluate_dataset(
            _dataset(),
            1,
            lambda _question, _k: [],
            answer_generator=lambda _question, _documents: None,
        )


def test_live_answer_review_fails_without_credentials(monkeypatch):
    from app import config

    monkeypatch.setattr(config, "GEMINI_API_KEY", None)

    with pytest.raises(
        ValueError,
        match="requires LLM_API_KEY or GEMINI_API_KEY",
    ):
        evaluate._live_answer_generator(1)


def test_live_answer_generator_uses_mocked_retrieval_and_chain(monkeypatch):
    from app import config

    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-only")
    documents = [_document()]
    retriever_calls = []
    chain_calls = []

    class MockRetriever:
        def invoke(self, question):
            retriever_calls.append(question)
            return documents

    class MockChain:
        def invoke(self, question):
            chain_calls.append(question)
            return "Mocked candidate"

    def invoke_chain(context):
        assert context.invoke("ignored") == documents
        return MockChain()

    retriever_module = types.ModuleType("app.services.retriever")
    retriever_module.get_retriever = lambda k: (
        retriever_calls.append(("configured_k", k)) or MockRetriever()
    )
    llm_module = types.ModuleType("app.services.llm_service")
    llm_module.invoke_chain = invoke_chain
    monkeypatch.setitem(sys.modules, "app.services.retriever", retriever_module)
    monkeypatch.setitem(sys.modules, "app.services.llm_service", llm_module)

    retrieve, generate = evaluate._live_answer_generator(3)
    retrieved = list(retrieve("Question?", 3))

    assert retrieved == documents
    assert generate("Question?", retrieved) == "Mocked candidate"
    assert retriever_calls == [("configured_k", 3), "Question?"]
    assert chain_calls == ["Question?"]


def test_cli_writes_stable_json_report_to_requested_path(monkeypatch):
    benchmark = Path("benchmark.json")
    output = Path("report.json")
    written = {}

    def write_text(path, content, encoding=None):
        written["path"] = path
        written["content"] = content
        written["encoding"] = encoding
        return len(content)

    monkeypatch.setattr(Path, "write_text", write_text)
    monkeypatch.setattr(
        evaluate,
        "evaluate_benchmark",
        lambda **_kwargs: evaluate.evaluate_dataset(
            _dataset(), 2, lambda _question, _k: [_document()]
        ),
    )

    assert evaluate.main(
        ["--benchmark", str(benchmark), "--k", "2", "--output", str(output)]
    ) == 0
    assert written["path"] == output
    assert written["encoding"] == "utf-8"
    report = json.loads(written["content"])
    assert report["report_schema_version"] == 1
    assert report["configuration"]["k"] == 2
    assert report["gate"] == {"min_mrr": None, "passed": True}


def test_cli_prints_json_to_stdout_and_applies_mrr_gate(capsys, monkeypatch):
    monkeypatch.setattr(
        evaluate,
        "evaluate_benchmark",
        lambda **_kwargs: evaluate.evaluate_dataset(_dataset(), 1, lambda _q, _k: []),
    )

    assert evaluate.main(["--min-mrr", "0.5"]) == 1
    output = json.loads(capsys.readouterr().out)
    assert output["gate"] == {"min_mrr": 0.5, "passed": False}


def test_cli_reports_invalid_data_with_nonzero_exit_and_no_traceback(capsys, monkeypatch):
    monkeypatch.setattr(
        evaluate,
        "evaluate_benchmark",
        lambda **_kwargs: (_ for _ in ()).throw(ValueError("bad benchmark")),
    )

    assert evaluate.main(["--benchmark", "bad.json"]) == 2
    captured = capsys.readouterr()
    assert "bad benchmark" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_rejects_out_of_range_gate(capsys):
    assert evaluate.main(["--min-mrr", "1.2"]) == 2
    assert "--min-mrr must be between 0 and 1" in capsys.readouterr().err
