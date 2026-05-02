import json
from pathlib import Path


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
