from knowledge_insertion.dataset.records import InsertCase
from knowledge_insertion.inserters.base import BaseInserter


class PreInsertInserter(BaseInserter):
    method_name = "pre_insert"

    def insert(self, case: InsertCase) -> None:
        del case
        return None
