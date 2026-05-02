import argparse
import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowledge_insertion.cli.logging_utils import configure_print_logging
from knowledge_insertion.dataset.dataset import SequentialDataset, SingleInsertDataset


def parse_args():
    from knowledge_insertion.inserters.registry import list_registered_methods

    parser = argparse.ArgumentParser(description="Evaluate a trained knowledge insertion method.")
    parser.add_argument("--method", required=True, choices=list_registered_methods())
    parser.add_argument(
        "--model_path",
        default=None,
        help="Optional HF model path or name. Defaults to saved inserter config.",
    )
    parser.add_argument("--inserter_dir", required=True, help="Saved inserter directory.")
    parser.add_argument("--single_json", default=None, help="Single-insert benchmark JSON.")
    parser.add_argument("--sequential_json", default=None, help="Sequential-insert benchmark JSON.")
    parser.add_argument("--output_file", required=True, help="Where to write the result JSON.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    parser.add_argument("--log_file", default=None, help="Optional log file path.")
    return parser.parse_args()


def _build_loader(dataset, batch_size: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=max(batch_size, 1),
        shuffle=False,
        collate_fn=dataset.collate_fn,
    )


def main():
    args = parse_args()
    configure_print_logging(args.log_file)
    from knowledge_insertion.inserters.registry import get_inserter_class
    from knowledge_insertion.runner import Evaluater

    inserter_cls = get_inserter_class(args.method)
    print(f"[evaluate-cli] loading inserter: {args.inserter_dir}", flush=True)
    inserter = inserter_cls.from_pretrained(
        model_path=args.model_path,
        inserter_dir=args.inserter_dir,
        device=args.device,
    )

    results = {
        "method": args.method,
        "single_insert": None,
        "sequential_insert": None,
    }

    single_loader = None
    if args.single_json:
        print(f"[evaluate-cli] loading single dataset: {args.single_json}", flush=True)
        single_dataset = SingleInsertDataset.from_json(args.single_json)
        single_loader = _build_loader(single_dataset, args.batch_size)
        print(f"[evaluate-cli] single dataset ready: cases={len(single_dataset)}", flush=True)

    sequential_loader = None
    if args.sequential_json:
        print(f"[evaluate-cli] loading sequential dataset: {args.sequential_json}", flush=True)
        sequential_dataset = SequentialDataset.from_json(args.sequential_json)
        sequential_loader = _build_loader(sequential_dataset, args.batch_size)
        print(
            f"[evaluate-cli] sequential dataset ready: cases={len(sequential_dataset)}",
            flush=True,
        )

    print("[evaluate-cli] starting evaluation", flush=True)
    evaluated = Evaluater(
        inserter=inserter,
        single_loader=single_loader,
        sequential_loader=sequential_loader,
        max_new_tokens=args.max_new_tokens,
        max_eval_batches=args.max_eval_batches,
    ).run()
    results["single_insert"] = evaluated["single_insert"]
    results["sequential_insert"] = evaluated["sequential_insert"]

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[evaluate-cli] saving results: {args.output_file}", flush=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"[evaluate-cli] saved results: {args.output_file}", flush=True)


if __name__ == "__main__":
    main()
