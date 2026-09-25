from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tqdm.auto import tqdm

from pre_insert_knowledge_check.score_raw_question_probe import (
    DEFAULT_CONCURRENCY,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_RETRIES,
    DEFAULT_RETRY_WAIT,
    JUDGE_SYSTEM_PROMPT,
    build_judge_user_prompt,
    display_path,
    normalize_name_for_path,
    parse_judge_response,
)
from utils.model_manager import OnlineModel

from .metrics import summarize_scores

def load_results_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def is_llm_judge_path(path: Path) -> bool:
    return any(part.startswith("llm_judge_") for part in path.parts)


def discover_result_files(inputs: list[Path]) -> list[Path]:
    result_files: dict[Path, None] = {}
    for raw_path in inputs:
        path = raw_path.resolve()
        if not path.exists():
            raise ValueError(f"Input path does not exist: {path}")
        if path.is_file():
            if path.name != "results.json":
                raise ValueError(f"Expected a results.json file, got: {path}")
            if not is_llm_judge_path(path):
                result_files[path] = None
            continue

        for result_path in sorted(path.rglob("results.json")):
            if is_llm_judge_path(result_path):
                continue
            result_files[result_path.resolve()] = None

    if not result_files:
        raise ValueError("No results.json files found from the provided inputs.")
    return sorted(result_files)


def build_output_dir(results_path: Path, judge_model_name: str) -> Path:
    return results_path.parent / f"llm_judge_{normalize_name_for_path(judge_model_name)}"


def record_identity(record: dict[str, Any]) -> tuple[Any, ...]:
    return (
        record.get("case_type"),
        record.get("probe_group"),
        record.get("probe_id"),
        record.get("case_id"),
        record.get("chain_id"),
        record.get("step_id"),
        record.get("step_index"),
        record.get("evaluation_stage"),
        record.get("language"),
        record.get("question"),
    )


def llm_judge_fields(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "judge_model": record.get("judge_model"),
        "llm_judge_score": record.get("llm_judge_score"),
        "llm_judge_reason": record.get("llm_judge_reason"),
    }


def summarize_llm_scores(scored_records: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [
        int(record["llm_judge_score"])
        for record in scored_records
        if isinstance(record.get("llm_judge_score"), int)
        and not isinstance(record.get("llm_judge_score"), bool)
    ]
    count = len(scores)
    return {
        "avg_llm_judge_score": 0.0 if count == 0 else sum(scores) / count,
        "llm_judge_count": count,
    }


def summarize_augmented_scores(scored_records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        **summarize_scores(scored_records),
        **summarize_llm_scores(scored_records),
    }


def aggregate_augmented_scores(scored_records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, Any] = {
        "overall": scored_records,
        "by_probe_group": defaultdict(list),
        "by_role": defaultdict(list),
        "by_language": defaultdict(list),
        "by_topic": defaultdict(list),
        "by_case_type": defaultdict(list),
        "by_evaluation_stage": defaultdict(list),
    }

    for record in scored_records:
        grouped["by_probe_group"][record.get("probe_group", "unknown")].append(record)
        grouped["by_role"][record.get("role", "unknown")].append(record)
        grouped["by_language"][record.get("language", "unknown")].append(record)
        grouped["by_topic"][record.get("topic", "unknown")].append(record)
        grouped["by_case_type"][record.get("case_type", "unknown")].append(record)
        grouped["by_evaluation_stage"][record.get("evaluation_stage", "unknown")].append(record)

    return {
        "overall": summarize_augmented_scores(grouped["overall"]),
        "by_probe_group": {
            key: summarize_augmented_scores(value)
            for key, value in sorted(grouped["by_probe_group"].items())
        },
        "by_role": {
            key: summarize_augmented_scores(value)
            for key, value in sorted(grouped["by_role"].items())
        },
        "by_language": {
            key: summarize_augmented_scores(value)
            for key, value in sorted(grouped["by_language"].items())
        },
        "by_topic": {
            key: summarize_augmented_scores(value)
            for key, value in sorted(grouped["by_topic"].items())
        },
        "by_case_type": {
            key: summarize_augmented_scores(value)
            for key, value in sorted(grouped["by_case_type"].items())
        },
        "by_evaluation_stage": {
            key: summarize_augmented_scores(value)
            for key, value in sorted(grouped["by_evaluation_stage"].items())
        },
    }


def build_reference_judge_prompt(record: dict[str, Any]) -> str:
    reference_answer = record.get("expected_answer")
    candidate_answer = record.get("prediction")
    if not isinstance(reference_answer, str):
        raise ValueError(f"Missing expected_answer in record {record_identity(record)!r}")
    if not isinstance(candidate_answer, str):
        raise ValueError(f"Missing prediction in record {record_identity(record)!r}")
    return build_judge_user_prompt(
        language=str(record.get("language", "")),
        question=str(record.get("question", "")),
        reference_answer=reference_answer,
        response_text=candidate_answer,
    )


def build_locality_judge_prompt(record: dict[str, Any]) -> str:
    baseline_prediction = record.get("baseline_prediction")
    post_insert_prediction = record.get("post_insert_prediction")
    if not isinstance(baseline_prediction, str):
        raise ValueError(f"Missing baseline_prediction in record {record_identity(record)!r}")
    if not isinstance(post_insert_prediction, str):
        raise ValueError(f"Missing post_insert_prediction in record {record_identity(record)!r}")
    return build_judge_user_prompt(
        language=str(record.get("language", "")),
        question=str(record.get("question", "")),
        reference_answer=baseline_prediction,
        response_text=post_insert_prediction,
    )


def build_record_prompt(record: dict[str, Any]) -> str:
    if record.get("probe_group") in {"reliability", "generality"}:
        return build_reference_judge_prompt(record)
    return build_locality_judge_prompt(record)


def judge_record(
    *,
    model: OnlineModel,
    record: dict[str, Any],
    retries: int,
    retry_wait: float,
) -> dict[str, Any]:
    prompt = build_record_prompt(record)
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response_text = model.generate(
                prompt=prompt,
                system_prompt=JUDGE_SYSTEM_PROMPT,
                image=None,
            )
            return parse_judge_response(response_text)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < retries and retry_wait > 0:
                time.sleep(retry_wait)
    raise RuntimeError(
        "Failed to judge "
        f"record={record_identity(record)!r} "
        f"after {retries} attempts: {last_error}"
    )


def score_records(
    *,
    records: list[dict[str, Any]],
    judge_model_name: str,
    max_tokens: int,
    concurrency: int,
    retries: int,
    retry_wait: float,
) -> list[dict[str, Any]]:
    thread_local = threading.local()

    def get_thread_model() -> OnlineModel:
        worker_model = getattr(thread_local, "model", None)
        if worker_model is None:
            worker_model = OnlineModel(model_name=judge_model_name, max_tokens=max_tokens)
            thread_local.model = worker_model
        return worker_model

    def judge_task(index: int) -> tuple[int, dict[str, Any]]:
        judgment = judge_record(
            model=get_thread_model(),
            record=records[index],
            retries=retries,
            retry_wait=retry_wait,
        )
        return index, {
            **records[index],
            "judge_model": judge_model_name,
            "llm_judge_score": judgment["score"],
            "llm_judge_reason": judgment["reason"],
        }

    scored_records: list[dict[str, Any] | None] = [None] * len(records)
    with tqdm(
        total=len(records),
        desc=f"LLM judge -> {judge_model_name}",
        dynamic_ncols=True,
        leave=True,
        file=sys.stdout,
    ) as progress:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(judge_task, index) for index in range(len(records))]
            for future in as_completed(futures):
                index, scored = future.result()
                scored_records[index] = scored
                progress.update(1)

    finalized = [record for record in scored_records if record is not None]
    if len(finalized) != len(records):
        raise RuntimeError("Missing judged records after LLM evaluation.")
    return finalized


def sync_record_list(records: list[dict[str, Any]], judged_by_identity: dict[tuple[Any, ...], dict[str, Any]]) -> None:
    for record in records:
        identity = record_identity(record)
        judged_fields = judged_by_identity.get(identity)
        if judged_fields is None:
            raise KeyError(f"Missing judged record for identity {identity!r}")
        record.update(judged_fields)


def update_single_insert_results(section: dict[str, Any], judged_by_identity: dict[tuple[Any, ...], dict[str, Any]]) -> None:
    for case in section.get("cases", []):
        for group_name in (
            "reliability",
            "generality",
            "cross_language_locality",
            "cross_scenario_locality",
        ):
            sync_record_list(case[group_name], judged_by_identity)
        case["reliability_summary"] = summarize_augmented_scores(case["reliability"])
        case["generality_summary"] = summarize_augmented_scores(case["generality"])
        case["cross_language_locality_summary"] = summarize_augmented_scores(case["cross_language_locality"])
        case["cross_scenario_locality_summary"] = summarize_augmented_scores(case["cross_scenario_locality"])
        case_records = (
            case["reliability"]
            + case["generality"]
            + case["cross_language_locality"]
            + case["cross_scenario_locality"]
        )
        case["summary"] = summarize_augmented_scores(case_records)

    sync_record_list(section["records"], judged_by_identity)
    section["summary"] = aggregate_augmented_scores(section["records"])


def update_sequential_insert_results(section: dict[str, Any], judged_by_identity: dict[tuple[Any, ...], dict[str, Any]]) -> None:
    for chain in section.get("chains", []):
        reliability_llm_scores = []
        generality_llm_scores = []
        for step in chain.get("step_results", []):
            sync_record_list(step["reliability"], judged_by_identity)
            sync_record_list(step["generality"], judged_by_identity)
            step["reliability_summary"] = summarize_augmented_scores(step["reliability"])
            step["generality_summary"] = summarize_augmented_scores(step["generality"])
            reliability_llm_scores.append(step["reliability_summary"]["avg_llm_judge_score"])
            generality_llm_scores.append(step["generality_summary"]["avg_llm_judge_score"])

        sync_record_list(chain["final_locality"], judged_by_identity)
        chain["final_locality_summary"] = summarize_augmented_scores(chain["final_locality"])
        chain["final_chain_reliability"] = 0.0
        if chain.get("step_results"):
            chain["final_chain_reliability"] = sum(
                step["reliability_summary"]["avg_rouge_l"]
                for step in chain["step_results"]
            ) / len(chain["step_results"])
        chain["final_chain_generality"] = 0.0
        if chain.get("step_results"):
            chain["final_chain_generality"] = sum(
                step["generality_summary"]["avg_rouge_l"]
                for step in chain["step_results"]
            ) / len(chain["step_results"])
        chain["final_chain_reliability_llm_judge"] = 0.0
        if reliability_llm_scores:
            chain["final_chain_reliability_llm_judge"] = sum(reliability_llm_scores) / len(reliability_llm_scores)
        chain["final_chain_generality_llm_judge"] = 0.0
        if generality_llm_scores:
            chain["final_chain_generality_llm_judge"] = sum(generality_llm_scores) / len(generality_llm_scores)

        chain_records = list(chain["final_locality"])
        for step in chain.get("step_results", []):
            chain_records.extend(step["reliability"])
            chain_records.extend(step["generality"])
        chain["summary"] = summarize_augmented_scores(chain_records)

    sync_record_list(section["records"], judged_by_identity)
    section["summary"] = aggregate_augmented_scores(section["records"])


def build_main_table_summary(payload: dict[str, Any], *, input_path: Path, judge_model_name: str) -> dict[str, Any]:
    single_insert = payload.get("single_insert") or {}
    sequential_insert = payload.get("sequential_insert") or {}

    single_probe_group = ((single_insert.get("summary") or {}).get("by_probe_group") or {})
    sequential_chains = sequential_insert.get("chains") or []

    def probe_group_score(group_name: str) -> float | None:
        group_summary = single_probe_group.get(group_name)
        if not group_summary:
            return None
        return group_summary.get("avg_llm_judge_score")

    def average_chain_value(field_name: str) -> float | None:
        values = [
            float(chain[field_name])
            for chain in sequential_chains
            if field_name in chain
        ]
        if not values:
            return None
        return sum(values) / len(values)

    locality_scores = [
        float(chain["final_locality_summary"]["avg_llm_judge_score"])
        for chain in sequential_chains
        if "final_locality_summary" in chain
        and "avg_llm_judge_score" in chain["final_locality_summary"]
    ]

    return {
        "source_results": display_path(input_path),
        "method": payload.get("method"),
        "judge_model": judge_model_name,
        "single_reliability_llm_judge": probe_group_score("reliability"),
        "single_generality_llm_judge": probe_group_score("generality"),
        "single_cross_language_locality_llm_judge": probe_group_score("cross_language_locality"),
        "single_cross_scenario_locality_llm_judge": probe_group_score("cross_scenario_locality"),
        "sequential_final_reliability_llm_judge": average_chain_value("final_chain_reliability_llm_judge"),
        "sequential_final_generality_llm_judge": average_chain_value("final_chain_generality_llm_judge"),
        "sequential_final_locality_llm_judge": None
        if not locality_scores
        else sum(locality_scores) / len(locality_scores),
    }


class LLMEvaluater:

    def __init__(
        self,
        *,
        input_paths: list[Path],
        judge_model_name: str = DEFAULT_JUDGE_MODEL,
        concurrency: int = DEFAULT_CONCURRENCY,
        retries: int = DEFAULT_RETRIES,
        retry_wait: float = DEFAULT_RETRY_WAIT,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        overwrite: bool = False,
    ):
        self.input_paths = [Path(path) for path in input_paths]
        self.judge_model_name = judge_model_name
        self.concurrency = concurrency
        self.retries = retries
        self.retry_wait = retry_wait
        self.max_tokens = max_tokens
        self.overwrite = overwrite
        self.result_files = discover_result_files(self.input_paths)

        if self.concurrency < 1:
            raise ValueError("--concurrency must be >= 1.")
        if self.retries < 1:
            raise ValueError("--retries must be >= 1.")
        if self.retry_wait < 0:
            raise ValueError("--retry-wait must be >= 0.")
        if self.max_tokens < 1:
            raise ValueError("--max-tokens must be >= 1.")

    def _log(self, message: str) -> None:
        print(f"[llm-evaluater] {message}", flush=True)

    def evaluate_file(self, input_path: Path) -> dict[str, Any]:
        payload = copy.deepcopy(load_results_json(input_path))
        output_dir = build_output_dir(input_path, self.judge_model_name)
        output_path = output_dir / "results.json"
        summary_path = output_dir / "summary.json"

        if not self.overwrite and output_path.exists() and summary_path.exists():
            self._log(f"skip existing output: {display_path(output_path)}")
            return {
                "input_path": str(input_path),
                "output_dir": str(output_dir),
                "skipped": True,
            }

        all_records: list[dict[str, Any]] = []
        if payload.get("single_insert"):
            all_records.extend(payload["single_insert"].get("records", []))
        if payload.get("sequential_insert"):
            all_records.extend(payload["sequential_insert"].get("records", []))
        if not all_records:
            raise ValueError(f"No records found in {input_path}")

        self._log(f"judging {display_path(input_path)} records={len(all_records)}")
        scored_records = score_records(
            records=all_records,
            judge_model_name=self.judge_model_name,
            max_tokens=self.max_tokens,
            concurrency=self.concurrency,
            retries=self.retries,
            retry_wait=self.retry_wait,
        )
        judged_by_identity = {
            record_identity(record): llm_judge_fields(record)
            for record in scored_records
        }

        split_index = len(payload.get("single_insert", {}).get("records", [])) if payload.get("single_insert") else 0
        if payload.get("single_insert"):
            payload["single_insert"]["records"] = scored_records[:split_index]
            update_single_insert_results(payload["single_insert"], judged_by_identity)
        if payload.get("sequential_insert"):
            payload["sequential_insert"]["records"] = scored_records[split_index:]
            update_sequential_insert_results(payload["sequential_insert"], judged_by_identity)

        main_table_summary = build_main_table_summary(
            payload,
            input_path=input_path,
            judge_model_name=self.judge_model_name,
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(main_table_summary, f, ensure_ascii=False, indent=2)
            f.write("\n")

        self._log(f"saved {display_path(output_path)}")
        return {
            "input_path": str(input_path),
            "output_dir": str(output_dir),
            "skipped": False,
        }

    def run(self) -> list[dict[str, Any]]:
        results = []
        for input_path in self.result_files:
            results.append(self.evaluate_file(input_path))
        return results
