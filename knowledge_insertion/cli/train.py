import argparse
import json
import os
import sys
from pathlib import Path

from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowledge_insertion.dataset.dataset import SingleInsertDataset
from knowledge_insertion.cli.logging_utils import configure_print_logging


def _configure_torch_threads_from_env() -> None:
    num_threads = os.environ.get("KI_TORCH_NUM_THREADS")
    interop_threads = os.environ.get("KI_TORCH_INTEROP_THREADS")
    if num_threads is None and interop_threads is None:
        return
    import torch

    if num_threads is not None:
        torch.set_num_threads(max(1, int(num_threads)))
    if interop_threads is not None:
        torch.set_num_interop_threads(max(1, int(interop_threads)))


def parse_args():
    from knowledge_insertion.inserters.registry import list_registered_methods

    parser = argparse.ArgumentParser(description="Train a knowledge insertion method.")
    parser.add_argument("--method", required=True, choices=list_registered_methods())
    parser.add_argument("--model_path", required=True, help="HF model path or name.")
    parser.add_argument("--train_single_json", required=True, help="Single-insert benchmark JSON.")
    parser.add_argument("--val_single_json", default=None, help="Optional single-insert evaluation benchmark JSON.")
    parser.add_argument("--output_dir", required=True, help="Directory to save the trained inserter.")
    parser.add_argument("--device", default="auto", help="cpu/cuda/auto.")
    parser.add_argument("--max_tokens", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--log_file", default=None, help="Optional log file path.")
    parser.add_argument(
        "--config_json",
        default="{}",
        help="Method config as a JSON object string.",
    )
    return parser.parse_args()


def _build_loader(dataset: SingleInsertDataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=max(batch_size, 1),
        shuffle=shuffle,
        collate_fn=dataset.collate_fn,
    )


def main():
    _configure_torch_threads_from_env()
    args = parse_args()
    configure_print_logging(args.log_file)
    from knowledge_insertion.inserters.registry import get_inserter_class
    from knowledge_insertion.model_loader.hf_model import InsertedModel
    from knowledge_insertion.runner import Trainer

    inserter_cls = get_inserter_class(args.method)

    config = json.loads(args.config_json)
    print(f"[train-cli] loading base model: {args.model_path}", flush=True)
    inserted_model = InsertedModel(
        model_path=args.model_path,
        max_tokens=args.max_tokens,
        device=args.device,
    )
    print(f"[train-cli] building inserter: method={args.method}", flush=True)
    inserter = inserter_cls(inserted_model=inserted_model, config=config)

    print(f"[train-cli] loading train dataset: {args.train_single_json}", flush=True)
    train_dataset = SingleInsertDataset.from_json(args.train_single_json)
    train_loader = _build_loader(train_dataset, batch_size=args.batch_size, shuffle=True)
    print(
        f"[train-cli] train dataset ready: cases={len(train_dataset)}, batch_size={args.batch_size}, max_train_batches={args.max_train_batches}",
        flush=True,
    )
    val_loader = None
    if args.val_single_json:
        print(f"[train-cli] loading val dataset: {args.val_single_json}", flush=True)
        val_dataset = SingleInsertDataset.from_json(args.val_single_json)
        val_loader = _build_loader(val_dataset, batch_size=args.batch_size, shuffle=False)
        print(f"[train-cli] val dataset ready: cases={len(val_dataset)}", flush=True)

    print("[train-cli] starting trainer.run()", flush=True)
    Trainer(
        inserter,
        train_loader=train_loader,
        val_loader=val_loader,
        max_train_batches=args.max_train_batches,
    ).run()
    print(f"[train-cli] saving inserter: {args.output_dir}", flush=True)
    inserter.save(args.output_dir)
    print(f"[train-cli] saved inserter: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
