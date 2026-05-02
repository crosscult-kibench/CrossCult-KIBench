__all__ = [
    "BenchmarkProbe",
    "InsertCase",
    "InsertedModel",
    "LossResult",
    "RunResult",
    "Trainer",
    "Evaluater",
    "SequentialInsertChain",
    "SequentialInsertStep",
    "SingleInsertCase",
    "TextEncoder",
    "TextEncoderConfig",
    "get_inserter_class",
    "list_registered_methods",
    "BaseInserter",
    "PreInsertInserter",
]


def __getattr__(name):
    if name in {
        "BenchmarkProbe",
        "InsertCase",
        "SequentialInsertChain",
        "SequentialInsertStep",
        "SingleInsertCase",
    }:
        from . import dataset

        return getattr(dataset, name)
    if name in {"BaseInserter", "LossResult", "RunResult", "PreInsertInserter"}:
        from . import inserters

        return getattr(inserters, name)
    if name in {"Trainer", "Evaluater"}:
        from . import runner

        return getattr(runner, name)
    if name in {"InsertedModel", "TextEncoder", "TextEncoderConfig"}:
        from . import model_loader

        return getattr(model_loader, name)
    if name in {"get_inserter_class", "list_registered_methods"}:
        from . import inserters

        return getattr(inserters, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
