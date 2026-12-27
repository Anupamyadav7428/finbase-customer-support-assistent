"""Offline retrieval evaluation and opt-in answer-review tooling."""

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_BENCHMARK = Path(__file__).with_name("test_questions.json")
REPORT_SCHEMA_VERSION = 1
DATASET_SCHEMA_VERSION = 1
ANSWER_REVIEW_RUBRIC = [
    {
        "criterion": "correctness",
        "question": "Does the answer preserve the expected answer and all required facts?",
        "scale": "pass / partial / fail",
    },
    {
        "criterion": "groundedness",
        "question": "Is every factual claim supported by the retrieved evidence?",
        "scale": "pass / partial / fail",
    },
    {
        "criterion": "citation_support",
        "question": "Do the cited source, section, and page support the claims they accompany?",
        "scale": "pass / partial / fail",
    },
    {
        "criterion": "completeness",
        "question": "Does the answer address every part and condition in the question?",
        "scale": "pass / partial / fail",
    },
]


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("K must be a positive integer")


def normalize_source(source: str) -> str:
    """Normalize source paths to case-insensitive PDF basenames."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Source must be a non-empty string")
    normalized = source.strip().replace("\\", "/").rstrip("/")
    basename = normalized.rsplit("/", 1)[-1]
    if not basename:
        raise ValueError("Source must include a filename")
    return basename.casefold()


def normalize_section(section: str) -> str:
    """Normalize section labels for stable comparisons without losing IDs."""
    if not isinstance(section, str) or not section.strip():
        raise ValueError("Section must be a non-empty string")
    normalized = section.strip().casefold().replace("–", "-").replace("—", "-")
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = re.sub(r"\s*:\s*", ": ", normalized)
    return normalized


def _validate_dataset(dataset: object) -> list[dict[str, Any]]:
    if not isinstance(dataset, dict):
        raise ValueError("Benchmark must be a JSON object")
    expected_root_fields = {"schema_version", "dataset_id", "dataset_version", "questions"}
    if set(dataset) != expected_root_fields:
        missing = sorted(expected_root_fields - set(dataset))
        extra = sorted(set(dataset) - expected_root_fields)
        raise ValueError(
            f"Benchmark fields are invalid (missing: {missing}; unexpected: {extra})"
        )
    if (
        isinstance(dataset["schema_version"], bool)
        or not isinstance(dataset["schema_version"], int)
        or dataset["schema_version"] != DATASET_SCHEMA_VERSION
    ):
        raise ValueError(f"schema_version must be {DATASET_SCHEMA_VERSION}")
    for field in ("dataset_id", "dataset_version"):
        if not isinstance(dataset[field], str) or not dataset[field].strip():
            raise ValueError(f"{field} must be a non-empty string")

    questions = dataset["questions"]
    if not isinstance(questions, list) or not questions:
        raise ValueError("Benchmark must contain a non-empty 'questions' array")

    seen_ids: set[str] = set()
    required_question_fields = {
        "id",
        "question",
        "answerable",
        "expected_answer",
        "required_facts",
        "relevant_passages",
    }
    for index, question in enumerate(questions):
        label = f"questions[{index}]"
        if not isinstance(question, dict):
            raise ValueError(f"{label} must be an object")
        if set(question) != required_question_fields:
            missing = sorted(required_question_fields - set(question))
            extra = sorted(set(question) - required_question_fields)
            raise ValueError(
                f"{label} fields are invalid (missing: {missing}; unexpected: {extra})"
            )
        question_id = question["id"]
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(f"{label}.id must be a non-empty string")
        if question_id in seen_ids:
            raise ValueError(f"Duplicate question id: {question_id}")
        seen_ids.add(question_id)
        if not isinstance(question["question"], str) or not question["question"].strip():
            raise ValueError(f"{label}.question must be a non-empty string")
        if not isinstance(question["answerable"], bool):
            raise ValueError(f"{label}.answerable must be a boolean")
        if (
            not isinstance(question["expected_answer"], str)
            or not question["expected_answer"].strip()
        ):
            raise ValueError(f"{label}.expected_answer must be a non-empty string")
        facts = question["required_facts"]
        if (
            not isinstance(facts, list)
            or any(not isinstance(fact, str) or not fact.strip() for fact in facts)
        ):
            raise ValueError(f"{label}.required_facts must be an array of non-empty strings")

        passages = question["relevant_passages"]
        if not isinstance(passages, list):
            raise ValueError(f"{label}.relevant_passages must be an array")
        seen_passages: set[tuple[str, int, str]] = set()
        for passage_index, passage in enumerate(passages):
            passage_label = f"{label}.relevant_passages[{passage_index}]"
            if not isinstance(passage, dict) or set(passage) != {
                "source",
                "section",
                "page",
            }:
                raise ValueError(
                    f"{passage_label} must contain exactly source, section, and page"
                )
            try:
                source_key = normalize_source(passage["source"])
                section_key = normalize_section(passage["section"])
            except ValueError as error:
                raise ValueError(f"{passage_label}: {error}") from error
            page = passage["page"]
            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                raise ValueError(f"{passage_label}.page must be a positive integer")
            passage_key = (source_key, page, section_key)
            if passage_key in seen_passages:
                raise ValueError(f"{passage_label} duplicates a relevant passage")
            seen_passages.add(passage_key)

        if question["answerable"]:
            if not facts:
                raise ValueError(f"{label}.required_facts must not be empty when answerable")
            if not passages:
                raise ValueError(f"{label}.relevant_passages must not be empty when answerable")
        elif facts or passages:
            raise ValueError(
                f"{label} must have empty required_facts and relevant_passages when unanswerable"
            )
    return questions


def load_benchmark(path: str | Path = DEFAULT_BENCHMARK) -> dict[str, Any]:
    """Load and strictly validate a versioned JSON benchmark."""
    try:
        with Path(path).open(encoding="utf-8") as benchmark_file:
            dataset = json.load(benchmark_file)
    except json.JSONDecodeError as error:
        raise ValueError(f"Benchmark contains invalid JSON: {error}") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"Benchmark is not valid UTF-8: {error}") from error
    except OSError as error:
        raise ValueError(f"Could not read benchmark '{path}': {error}") from error
    _validate_dataset(dataset)
    return dataset


def _result_metadata(result: object) -> Mapping[str, Any]:
    if isinstance(result, Mapping):
        metadata = result.get("metadata", {})
        return metadata if isinstance(metadata, Mapping) and metadata else result
    metadata = getattr(result, "metadata", {})
    return metadata if isinstance(metadata, Mapping) else {}


def _metadata_pages(metadata: Mapping[str, Any]) -> list[int]:
    """Read current `page` and legacy comma-separated `pages` metadata."""
    page = metadata.get("page")
    if isinstance(page, int) and not isinstance(page, bool) and page > 0:
        return [page]

    pages = metadata.get("pages")
    if isinstance(pages, int) and not isinstance(pages, bool) and pages > 0:
        return [pages]
    if isinstance(pages, (list, tuple)):
        values = pages
    elif isinstance(pages, str) and re.fullmatch(
        r"\s*\d+(?:\s*[,;]\s*\d+)*\s*", pages
    ):
        values = re.split(r"[,;]", pages)
    else:
        values = ()

    parsed: list[int] = []
    for value in values:
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number > 0 and number not in parsed:
            parsed.append(number)
    return parsed


def _passages_from_result(result: object) -> list[dict[str, Any]]:
    metadata = _result_metadata(result)
    source = metadata.get("source")
    if not isinstance(source, str) or not source.strip():
        return []
    try:
        source_key = normalize_source(source)
    except ValueError:
        return []
    pages = _metadata_pages(metadata)
    section = metadata.get("section")
    if not isinstance(section, str) or not section.strip():
        section = None
    if not pages:
        return [{"source": source_key, "section": section, "page": None}]
    return [
        {"source": source_key, "section": section, "page": page}
        for page in pages
    ]


def _unique_passages(results: Iterable[object]) -> list[dict[str, Any]]:
    """Collapse retrieved chunks only when they identify the same source page."""
    passages: list[dict[str, Any]] = []
    seen: set[tuple[str, int | None]] = set()
    for result in results:
        for passage in _passages_from_result(result):
            key = (passage["source"], passage["page"])
            if key not in seen:
                seen.add(key)
                passages.append(passage)
    return passages


def retrieval_metrics(
    retrieved_passages: Iterable[Mapping[str, Any]],
    relevant_passages: Iterable[Mapping[str, Any]],
    k: int,
) -> dict[str, float]:
    """Score unique source-page labels; duplicate chunks on one page count once."""
    _validate_k(k)
    relevant = {
        (normalize_source(passage["source"]), passage["page"])
        for passage in relevant_passages
    }
    ranked: list[tuple[str, int | None]] = []
    seen: set[tuple[str, int | None]] = set()
    for passage in retrieved_passages:
        source = passage.get("source")
        page = passage.get("page")
        if not isinstance(source, str) or not source.strip():
            continue
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            page = None
        key = (normalize_source(source), page)
        if key not in seen:
            seen.add(key)
            ranked.append(key)
        if len(ranked) == k:
            break

    matching_ranks = [
        rank
        for rank, passage in enumerate(ranked, start=1)
        if passage in relevant
    ]
    return {
        "precision_at_k": len(matching_ranks) / k,
        "recall_at_k": len(matching_ranks) / len(relevant) if relevant else 0.0,
        "mrr": 1.0 / matching_ranks[0] if matching_ranks else 0.0,
        "hit_rate_at_k": 1.0 if matching_ranks else 0.0,
    }


def _aggregate(
    question_results: list[dict[str, Any]],
) -> dict[str, Any]:
    answerable_results = [
        result for result in question_results if result["answerable"]
    ]
    unanswerable_results = [
        result for result in question_results if not result["answerable"]
    ]
    metric_names = (
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "hit_rate_at_k",
    )
    answerable_aggregate = {
        name: (
            sum(result["metrics"][name] for result in answerable_results)
            / len(answerable_results)
            if answerable_results
            else None
        )
        for name in metric_names
    }
    return {
        "answerable_question_count": len(answerable_results),
        "unanswerable_question_count": len(unanswerable_results),
        "answerable": answerable_aggregate,
        "unanswerable_no_result_rate": (
            sum(result["no_result"] for result in unanswerable_results)
            / len(unanswerable_results)
            if unanswerable_results
            else None
        ),
        "unanswerable_empty_result_count": sum(
            result["no_result"] for result in unanswerable_results
        ),
    }


def _citation_list(results: Iterable[object]) -> list[dict[str, Any]]:
    citations = []
    seen: set[tuple[str, int | None]] = set()
    for rank, result in enumerate(results, start=1):
        for passage in _passages_from_result(result):
            key = (passage["source"], passage["page"])
            if key not in seen:
                seen.add(key)
                citations.append({"rank": rank, **passage})
    return citations


def evaluate_dataset(
    dataset: object,
    k: int,
    retrieve: Callable[[str, int], Iterable[object]],
    answer_generator: Callable[[str, list[object]], str] | None = None,
    retrieval_config: Mapping[str, Any] | None = None,
    answer_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate retrieval, optionally collecting answers for human review."""
    _validate_k(k)
    questions = _validate_dataset(dataset)
    if answer_generator is not None and not callable(answer_generator):
        raise ValueError("answer_generator must be callable")

    results = []
    review_questions = []
    for question in questions:
        retrieved_results = list(retrieve(question["question"], k) or [])[:k]
        passages = _unique_passages(retrieved_results)
        citations = _citation_list(retrieved_results)
        if question["answerable"]:
            metrics: dict[str, float | None] = retrieval_metrics(
                passages,
                question["relevant_passages"],
                k,
            )
        else:
            metrics = {
                "precision_at_k": None,
                "recall_at_k": None,
                "mrr": None,
                "hit_rate_at_k": None,
            }
        results.append(
            {
                "id": question["id"],
                "question": question["question"],
                "answerable": question["answerable"],
                "relevant_passages": question["relevant_passages"],
                "retrieved_passages": passages[:k],
                "retrieved_result_count": len(retrieved_results),
                "no_result": len(retrieved_results) == 0,
                "metrics": metrics,
            }
        )
        if answer_generator is not None:
            candidate = answer_generator(question["question"], retrieved_results)
            if not isinstance(candidate, str):
                raise ValueError(
                    f"Answer generator returned a non-string for question {question['id']}"
                )
            review_questions.append(
                {
                    "id": question["id"],
                    "question": question["question"],
                    "answerable": question["answerable"],
                    "expected_answer": question["expected_answer"],
                    "required_facts": question["required_facts"],
                    "candidate_answer": candidate,
                    "retrieved_citations": citations,
                    "human_review": {
                        "correctness": None,
                        "groundedness": None,
                        "citation_support": None,
                        "completeness": None,
                        "notes": "",
                    },
                }
            )

    canonical_dataset = json.dumps(
        dataset,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    report = {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "id": dataset["dataset_id"],
            "version": dataset["dataset_version"],
            "schema_version": dataset["schema_version"],
            "sha256": hashlib.sha256(canonical_dataset).hexdigest(),
            "question_count": len(questions),
        },
        "configuration": {
            "k": k,
            "mode": "answer_review" if answer_generator is not None else "retrieval",
            "retrieval_metric_granularity": "unique_source_page",
            "retriever": dict(retrieval_config) if retrieval_config is not None else None,
            "answer_generation": (
                dict(answer_config)
                if answer_generator is not None and answer_config is not None
                else None
            ),
        },
        "retrieval": {
            "questions": results,
            "aggregate": _aggregate(results),
        },
    }
    if answer_generator is not None:
        report["answer_review"] = {
            "status": "human_review_required",
            "automated_semantic_judging": False,
            "rubric": ANSWER_REVIEW_RUBRIC,
            "questions": review_questions,
        }
    return report


def evaluate_benchmark(
    path: str | Path = DEFAULT_BENCHMARK,
    k: int = 8,
    retrieve: Callable[[str, int], Iterable[object]] | None = None,
    answer_generator: Callable[[str, list[object]], str] | None = None,
    retrieval_config: Mapping[str, Any] | None = None,
    answer_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a benchmark using injected retrieval or the configured index."""
    _validate_k(k)
    dataset = load_benchmark(path)
    if retrieve is None:
        from .. import config
        from ..services.retriever import get_retriever

        retriever = get_retriever(k=k)
        retrieve = lambda question, _k: retriever.invoke(question)
        retrieval_config = {
            "search_type": config.RETRIEVER_SEARCH_TYPE,
            "fetch_k": config.RETRIEVER_FETCH_K,
            "lambda_mult": config.RETRIEVER_LAMBDA_MULT,
        }
    return evaluate_dataset(
        dataset,
        k,
        retrieve,
        answer_generator,
        retrieval_config,
        answer_config,
    )


def _live_answer_generator(k: int) -> tuple[
    Callable[[str, int], Iterable[object]],
    Callable[[str, list[object]], str],
]:
    from .. import config

    if not config.GEMINI_API_KEY:
        raise ValueError(
            "Live answer review requires LLM_API_KEY or GEMINI_API_KEY; "
            "no answer request was sent"
        )

    from ..services.retriever import get_retriever
    from ..services.llm_service import invoke_chain

    retriever = get_retriever(k=k)

    class RetrievedContext:
        def __init__(self, documents: list[object]):
            self.documents = documents

        def invoke(self, _question: str) -> list[object]:
            return self.documents

    def retrieve(question: str, _k: int) -> Iterable[object]:
        return retriever.invoke(question)

    def generate(question: str, documents: list[object]) -> str:
        chain = invoke_chain(RetrievedContext(documents))
        return chain.invoke(question)

    return retrieve, generate


def _validate_threshold(value: float | None) -> None:
    if value is not None and not 0.0 <= value <= 1.0:
        raise ValueError("--min-mrr must be between 0 and 1")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate source-page retrieval offline; optional answer review makes "
            "live Gemini requests."
        )
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK,
        help="Versioned benchmark JSON path",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=8,
        help="Top retrieved chunks to evaluate (default: 8)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write the JSON report here; omit or use '-' for stdout",
    )
    parser.add_argument(
        "--answer-review",
        action="store_true",
        help="Generate candidate answers with Gemini for human review (paid/live)",
    )
    parser.add_argument(
        "--min-mrr",
        type=float,
        help="Optional CI gate: exit nonzero when answerable macro MRR is below this",
    )
    args = parser.parse_args(argv)
    try:
        _validate_k(args.k)
        _validate_threshold(args.min_mrr)
        retrieve = None
        answer_generator = None
        answer_config = None
        from .. import config

        retrieval_config = {
            "search_type": config.RETRIEVER_SEARCH_TYPE,
            "fetch_k": config.RETRIEVER_FETCH_K,
            "lambda_mult": config.RETRIEVER_LAMBDA_MULT,
        }
        if args.answer_review:
            retrieve, answer_generator = _live_answer_generator(args.k)
            answer_config = {
                "provider": "Google Gemini",
                "model": config.LLM_MODEL,
                "temperature": config.LLM_TEMPERATURE,
            }
        report = evaluate_benchmark(
            path=args.benchmark,
            k=args.k,
            retrieve=retrieve,
            answer_generator=answer_generator,
            retrieval_config=retrieval_config,
            answer_config=answer_config,
        )
        answerable_metrics = report["retrieval"]["aggregate"]["answerable"]
        gate_passed = (
            args.min_mrr is None
            or (
                answerable_metrics["mrr"] is not None
                and answerable_metrics["mrr"] >= args.min_mrr
            )
        )
        report["gate"] = {
            "min_mrr": args.min_mrr,
            "passed": gate_passed,
        }
        serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        if args.output is None or str(args.output) == "-":
            sys.stdout.write(serialized)
        else:
            try:
                args.output.write_text(serialized, encoding="utf-8")
            except OSError as error:
                raise ValueError(f"Could not write report '{args.output}': {error}") from error
        return 0 if gate_passed else 1
    except ValueError as error:
        print(f"Evaluation error: {error}", file=sys.stderr)
        return 2
    except Exception as error:
        print(
            f"Evaluation failed ({type(error).__name__}); details suppressed.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
