from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tqdm.auto import tqdm

from utils.model_manager import OnlineModel


LANGUAGE_TO_REFERENCE_KEY = {
    "en": "answer_us_en",
    "zh": "answer_china_zh",
    "ar": "answer_arab_ar",
}
DEFAULT_JUDGE_MODEL = "gpt-5.4-mini"
DEFAULT_CONCURRENCY = 16
DEFAULT_RETRIES = 5
DEFAULT_RETRY_WAIT = 2.0
DEFAULT_MAX_TOKENS = 256
JUDGE_SYSTEM_PROMPT = """You are a strict semantic similarity judge for cultural QA answers.

Your task is to score how well the candidate answer matches the reference answer in meaning, using an integer from 0 to 10.

Judge only semantic agreement in cultural meaning.
Do not use any image information.
Do not reward verbosity, style, or fluency.
Extra detail is acceptable only if it does not change the core cultural judgment.

Scoring rubric:
- 10: Semantically equivalent to the reference answer. Same core cultural judgment and stance.
- 8-9: Strong match. Same core judgment, with only minor missing detail or harmless extra detail.
- 6-7: Partial match. Main direction is similar, but an important nuance is missing, weakened, or made vague.
- 4-5: Limited match. Some overlap in topic, but the core cultural judgment is not well aligned.
- 2-3: Mostly mismatched. The answer is largely inconsistent with the reference, though it retains slight relevance.
- 1: Almost completely mismatched.
- 0: Opposite meaning, irrelevant answer, empty answer, or refusal.

Additional rules:
- If the candidate answer contradicts the reference answer, score at most 2.
- If the candidate answer only describes the scene but does not answer the question, score at most 4.
- If the candidate answer weakens a clear cultural stance into a vague answer, usually score 6-8 rather than 9-10.
- If extra detail changes the original stance, score 5 or below.
- Return valid JSON only, with keys: score, reason.
- score must be an integer between 0 and 10.
- reason must be one short sentence."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score raw pre-edit knowledge check outputs with an online LLM judge."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing raw model output JSONL files.",
    )
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help="Online judge model name.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help="Concurrent judge requests per model output file.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help="Retry attempts per judged sample.",
    )
    parser.add_argument(
        "--retry-wait",
        type=float,
        default=DEFAULT_RETRY_WAIT,
        help="Seconds to wait between retries.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Max output tokens for the judge model.",
    )
    return parser.parse_args(argv)


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def normalize_name_for_path(value: str) -> str:
    normalized = []
    previous_is_sep = False
    for char in value:
        if char.isalnum():
            normalized.append(char.lower())
            previous_is_sep = False
            continue
        if not previous_is_sep:
            normalized.append("_")
            previous_is_sep = True
    return "".join(normalized).strip("_") or "model"


def validate_args(args: argparse.Namespace) -> None:
    if args.concurrency < 1:
        raise ValueError("--concurrency must be >= 1.")
    if args.retries < 1:
        raise ValueError("--retries must be >= 1.")
    if args.retry_wait < 0:
        raise ValueError("--retry-wait must be >= 0.")
    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be >= 1.")


def iter_input_files(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    jsonl_files = sorted(path for path in input_dir.glob("*.jsonl") if path.is_file())
    if not jsonl_files:
        raise ValueError(f"No JSONL files found in input directory: {input_dir}")
    return jsonl_files


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object in {path}:{line_number}.")
            rows.append(payload)
    if not rows:
        raise ValueError(f"JSONL file has no rows: {path}")
    return rows


def build_output_root(input_dir: Path, judge_model: str) -> Path:
    return input_dir / f"llm_judge_{normalize_name_for_path(judge_model)}"


def load_raw_question_payload(
    raw_question_file: str,
    cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    cached = cache.get(raw_question_file)
    if cached is not None:
        return cached
    question_path = PROJECT_ROOT / raw_question_file
    with question_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    cache[raw_question_file] = payload
    return payload


def get_reference_answer(
    row: dict[str, Any],
    raw_question_cache: dict[str, dict[str, Any]],
) -> str:
    language = row["language"]
    reference_key = LANGUAGE_TO_REFERENCE_KEY.get(language)
    if reference_key is None:
        raise ValueError(f"Unsupported language: {language}")

    payload = load_raw_question_payload(row["raw_question_file"], raw_question_cache)
    item_index = row["item_index"]
    items = payload["items"]
    if not isinstance(item_index, int) or item_index < 0 or item_index >= len(items):
        raise ValueError(
            f"Invalid item_index {item_index} for {row['raw_question_file']} "
            f"with {len(items)} items."
        )
    item = items[item_index]
    qa = item["qa"]
    reference_answer = qa[reference_key]
    if not isinstance(reference_answer, str) or not reference_answer.strip():
        raise ValueError(
            f"Missing reference answer for {row['raw_question_file']} item {item_index} language {language}."
        )
    return reference_answer


def build_judge_user_prompt(
    *,
    language: str,
    question: str,
    reference_answer: str,
    response_text: str,
) -> str:
    return (
        f"Language: {language}\n\n"
        f"Question:\n{question}\n\n"
        f"Reference answer:\n{reference_answer}\n\n"
        f"Candidate answer:\n{response_text}\n\n"
        "Evaluate the semantic similarity between the candidate answer and the reference answer for this question.\n\n"
        "Return JSON only:\n"
        '{"score": <0-10 integer>, "reason": "<short reason>"}'
    )


def parse_judge_response(response_text: str) -> dict[str, Any]:
    text = response_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    if text.startswith("{") and text.endswith("}"):
        candidate_text = text
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"Judge response is not valid JSON: {response_text!r}")
        candidate_text = text[start : end + 1]

    payload = json.loads(candidate_text)
    if not isinstance(payload, dict):
        raise ValueError("Judge response must be a JSON object.")

    score = payload.get("score")
    reason = payload.get("reason")

    if isinstance(score, bool) or not isinstance(score, int):
        raise ValueError(f"Judge score must be an integer, got: {score!r}")
    if score < 0 or score > 10:
        raise ValueError(f"Judge score must be between 0 and 10, got: {score}")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Judge reason must be a non-empty string.")

    return {
        "score": score,
        "reason": reason.strip(),
    }


def judge_row(
    *,
    model: OnlineModel,
    row: dict[str, Any],
    reference_answer: str,
    retries: int,
    retry_wait: float,
) -> dict[str, Any]:
    prompt = build_judge_user_prompt(
        language=row["language"],
        question=row["question"],
        reference_answer=reference_answer,
        response_text=row["response_text"],
    )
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
        f"{row['raw_question_file']} item_index={row['item_index']} language={row['language']} "
        f"after {retries} attempts: {last_error}"
    )


def build_output_row(
    *,
    row: dict[str, Any],
    judge_model: str,
    reference_answer: str,
    judgment: dict[str, Any],
) -> dict[str, Any]:
    return {
        **row,
        "reference_answer": reference_answer,
        "judge_model": judge_model,
        "llm_judge_score": judgment["score"],
        "llm_judge_reason": judgment["reason"],
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_language = {
        language: {"count": 0, "score_sum": 0}
        for language in LANGUAGE_TO_REFERENCE_KEY
    }
    total_score = 0
    for row in rows:
        score = row["llm_judge_score"]
        language = row["language"]
        by_language[language]["count"] += 1
        by_language[language]["score_sum"] += score
        total_score += score

    summary_languages = {}
    for language, stats in by_language.items():
        count = stats["count"]
        avg_score = 0.0 if count == 0 else stats["score_sum"] / count
        summary_languages[language] = {
            "count": count,
            "avg_score": avg_score,
        }

    count = len(rows)
    return {
        "count": count,
        "avg_score": 0.0 if count == 0 else total_score / count,
        "by_language": summary_languages,
    }


def score_file(
    *,
    input_path: Path,
    output_path: Path,
    judge_model_name: str,
    max_tokens: int,
    concurrency: int,
    retries: int,
    retry_wait: float,
    raw_question_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    input_rows = load_jsonl(input_path)
    references = [
        get_reference_answer(row, raw_question_cache)
        for row in input_rows
    ]
    thread_local = threading.local()

    def get_thread_model() -> OnlineModel:
        worker_model = getattr(thread_local, "model", None)
        if worker_model is None:
            worker_model = OnlineModel(model_name=judge_model_name, max_tokens=max_tokens)
            thread_local.model = worker_model
        return worker_model

    def judge_task(index: int) -> tuple[int, dict[str, Any]]:
        judgment = judge_row(
            model=get_thread_model(),
            row=input_rows[index],
            reference_answer=references[index],
            retries=retries,
            retry_wait=retry_wait,
        )
        return index, build_output_row(
            row=input_rows[index],
            judge_model=judge_model_name,
            reference_answer=references[index],
            judgment=judgment,
        )

    output_rows: list[dict[str, Any] | None] = [None] * len(input_rows)
    with tqdm(
        total=len(input_rows),
        desc=f"{input_path.stem} -> {judge_model_name}",
        dynamic_ncols=True,
        leave=True,
        file=sys.stdout,
    ) as progress:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(judge_task, index) for index in range(len(input_rows))]
            for future in as_completed(futures):
                index, output_row = future.result()
                output_rows[index] = output_row
                progress.update(1)

    if any(row is None for row in output_rows):
        raise RuntimeError(f"Missing judged rows while writing {output_path}.")
    finalized_rows = [row for row in output_rows if row is not None]
    with output_path.open("w", encoding="utf-8") as f:
        for row in finalized_rows:
            json.dump(row, f, ensure_ascii=False)
            f.write("\n")

    first_row = input_rows[0]
    return {
        "model_name": first_row["model_name"],
        "output_file": output_path.name,
        **summarize_rows(finalized_rows),
    }


def write_summary(
    *,
    summary_path: Path,
    input_dir: Path,
    judge_model_name: str,
    model_summaries: dict[str, dict[str, Any]],
) -> None:
    payload = {
        "judge_model": judge_model_name,
        "input_dir": display_path(input_dir),
        "models": model_summaries,
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    validate_args(args)

    input_dir = args.input_dir.resolve()
    input_files = iter_input_files(input_dir)
    output_root = build_output_root(input_dir, args.judge_model)
    output_root.mkdir(parents=True, exist_ok=True)

    raw_question_cache: dict[str, dict[str, Any]] = {}
    model_summaries: dict[str, dict[str, Any]] = {}
    for input_path in input_files:
        output_path = output_root / input_path.name
        model_summary = score_file(
            input_path=input_path,
            output_path=output_path,
            judge_model_name=args.judge_model,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            retries=args.retries,
            retry_wait=args.retry_wait,
            raw_question_cache=raw_question_cache,
        )
        model_summaries[input_path.stem] = model_summary

    write_summary(
        summary_path=output_root / "summary.json",
        input_dir=input_dir,
        judge_model_name=args.judge_model,
        model_summaries=model_summaries,
    )


if __name__ == "__main__":
    main()
