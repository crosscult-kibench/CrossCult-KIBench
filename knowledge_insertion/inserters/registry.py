from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from knowledge_insertion.inserters.base import BaseInserter


METHOD_IMPORTS = {
    "finetune": ("knowledge_insertion.inserters.finetune", "FineTuneInserter"),
    "ike": ("knowledge_insertion.inserters.ike", "IKEInserter"),
    "mcki": ("knowledge_insertion.inserters.mcki", "MCKIInserter"),
    "mend": ("knowledge_insertion.inserters.mend", "MENDInserter"),
    "mscke": ("knowledge_insertion.inserters.mscke", "MSCKEInserter"),
    "pre_insert": ("knowledge_insertion.inserters.pre_insert", "PreInsertInserter"),
    "serac": ("knowledge_insertion.inserters.serac", "SERACInserter"),
}


def list_registered_methods() -> list[str]:
    return sorted(METHOD_IMPORTS)


def get_inserter_class(method_name: str) -> type["BaseInserter"]:
    normalized = method_name.lower()
    if normalized not in METHOD_IMPORTS:
        raise KeyError(f"Unknown method: {method_name}. Available: {', '.join(list_registered_methods())}")

    module_name, class_name = METHOD_IMPORTS[normalized]
    module = import_module(module_name)
    inserter_cls = getattr(module, class_name)
    return inserter_cls
