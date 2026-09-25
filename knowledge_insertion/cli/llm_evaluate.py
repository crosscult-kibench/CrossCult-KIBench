from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowledge_insertion.cli.logging_utils import configure_print_logging
from knowledge_insertion.runner.llm_evaluater import LLMEvaluater
from pre_insert_knowledge_check.score_raw_question_probe import (
    DEFAULT_CONCURRENCY,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_RETRIES,
    DEFAULT_RETRY_WAIT,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run offline LLM-as-Judge evaluation for knowledge insertion results."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more results.json files or directories to scan recursively.",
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
        help="Concurrent judge requests per experiment.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help="Retry attempts per judged record.",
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
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing llm_judge_* sidecar directory.",
    )
    parser.add_argument(
        "--log_file",
        default=None,
        help="Optional log file path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_print_logging(args.log_file)
    evaluater = LLMEvaluater(
        input_paths=[Path(path) for path in args.input],
        judge_model_name=args.judge_model,
        concurrency=args.concurrency,
        retries=args.retries,
        retry_wait=args.retry_wait,
        max_tokens=args.max_tokens,
        overwrite=args.overwrite,
    )
    evaluater.run()


if __name__ == "__main__":
    main()
