from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from torch.utils.data import Dataset

from .io import read_json
from .records import (
    BenchmarkProbe,
    InsertCase,
    SequentialInsertChain,
    SequentialInsertStep,
    SingleInsertCase,
)

SINGLE_CASE_KEYS = {
    "case_id",
    "topic",
    "scenario_name",
    "image",
    "language",
    "question",
    "target_answer",
    "generality",
    "cross_language_locality",
    "cross_scenario_locality",
}
SEQUENTIAL_CASE_KEYS = {
    "case_id",
    "topic",
    "scenario_name",
    "image",
    "insert_steps",
    "generality",
    "locality",
}
SINGLE_GENERALITY_KEYS = {"image", "language", "question", "target_answer"}
LOCALITY_KEYS = {"image", "language", "question"}
SEQUENTIAL_STEP_KEYS = {"step_id", "language", "question", "target_answer"}
SEQUENTIAL_GENERALITY_KEYS = {"image", "questions"}
SEQUENTIAL_GENERALITY_QUESTION_KEYS = {"language", "question", "target_answer"}


def _validate_keys(raw_case: dict[str, Any], allowed_keys: set[str], *, context: str) -> None:
    unexpected_keys = sorted(set(raw_case) - allowed_keys)
    if unexpected_keys:
        raise ValueError(f"Unsupported keys in {context}: {', '.join(unexpected_keys)}")


def _single_insert_case(raw_case: dict[str, Any]) -> SingleInsertCase:
    _validate_keys(raw_case, SINGLE_CASE_KEYS, context=f"single case {raw_case.get('case_id')}")
    raw_case_id = str(raw_case["case_id"])
    _validate_keys(raw_case["generality"], SINGLE_GENERALITY_KEYS, context=f"single case {raw_case_id} generality")
    _validate_keys(
        raw_case["cross_language_locality"],
        LOCALITY_KEYS,
        context=f"single case {raw_case_id} cross_language_locality",
    )
    _validate_keys(
        raw_case["cross_scenario_locality"],
        LOCALITY_KEYS,
        context=f"single case {raw_case_id} cross_scenario_locality",
    )

    insert_case = InsertCase(
        case_id=raw_case_id,
        topic=raw_case["topic"],
        scenario_name=raw_case["scenario_name"],
        language=raw_case["language"],
        question=raw_case["question"],
        target_answer=raw_case["target_answer"],
        image=raw_case["image"],
    )
    generality = raw_case["generality"]
    general_probe = BenchmarkProbe(
        probe_id=f"{raw_case_id}:general",
        role="generality",
        question=generality["question"],
        language=generality["language"],
        expected_answer=generality["target_answer"],
        image=generality["image"],
    )

    locality_probes = []
    for probe_name in ("cross_language_locality", "cross_scenario_locality"):
        payload = raw_case[probe_name]
        locality_probes.append(
            BenchmarkProbe(
                probe_id=f"{raw_case_id}:{probe_name}",
                role=probe_name,
                question=payload["question"],
                language=payload["language"],
                expected_answer=None,
                image=payload["image"],
            )
        )
    return SingleInsertCase(
        insert_case=insert_case,
        general_probes=[general_probe],
        local_probes=locality_probes,
    )

def _sequential_chain(raw_case: dict[str, Any]) -> SequentialInsertChain:
    _validate_keys(raw_case, SEQUENTIAL_CASE_KEYS, context=f"sequential case {raw_case.get('case_id')}")
    chain_id = str(raw_case["case_id"])
    _validate_keys(
        raw_case["generality"],
        SEQUENTIAL_GENERALITY_KEYS,
        context=f"sequential case {chain_id} generality",
    )
    for step in raw_case["insert_steps"]:
        _validate_keys(step, SEQUENTIAL_STEP_KEYS, context=f"sequential case {chain_id} step {step.get('step_id')}")
    for question in raw_case["generality"]["questions"]:
        _validate_keys(
            question,
            SEQUENTIAL_GENERALITY_QUESTION_KEYS,
            context=f"sequential case {chain_id} generality question",
        )
    for probe in raw_case["locality"]:
        _validate_keys(probe, LOCALITY_KEYS, context=f"sequential case {chain_id} locality probe")
    generality_questions = raw_case["generality"]["questions"]

    steps: list[SequentialInsertStep] = []
    for step in raw_case["insert_steps"]:
        step_id = str(step["step_id"])
        insert_case = InsertCase(
            case_id=f"{chain_id}:{step_id}",
            topic=raw_case["topic"],
            scenario_name=raw_case["scenario_name"],
            language=step["language"],
            question=step["question"],
            target_answer=step["target_answer"],
            image=raw_case["image"],
        )
        general_probes = [
            BenchmarkProbe(
                probe_id=f"{chain_id}:{step_id}:general:{question_index}",
                role="generality",
                question=question["question"],
                language=question["language"],
                expected_answer=question["target_answer"],
                image=raw_case["generality"]["image"],
            )
            for question_index, question in enumerate(generality_questions, start=1)
            if question["language"] == step["language"]
        ]
        steps.append(
            SequentialInsertStep(
                step_id=step_id,
                insert_case=insert_case,
                general_probes=general_probes,
                local_probes=[],
            )
        )


    final_local_probes = [
        BenchmarkProbe(
            probe_id=f"{chain_id}:local:{index}",
            role="locality",
            question=probe["question"],
            language=probe["language"],
            expected_answer=None,
            image=probe["image"],
        )
        for index, probe in enumerate(raw_case["locality"], start=1)
    ]

    return SequentialInsertChain(
        chain_id=chain_id,
        topic=raw_case["topic"],
        scenario_name=raw_case["scenario_name"],
        image=raw_case["image"],
        steps=steps,
        final_local_probes=final_local_probes,
    )


@dataclass
class SingleInsertBatch:
    cases: list[SingleInsertCase]
    insert_cases: list[InsertCase]
    general_probes: list[list[BenchmarkProbe]]
    locality_probes: list[list[BenchmarkProbe]]
    raw: list[dict[str, Any]]


@dataclass
class SequentialBatch:
    chains: list[SequentialInsertChain]
    steps: list[list[InsertCase]]
    step_general_probes: list[list[list[BenchmarkProbe]]]
    final_locality_probes: list[list[BenchmarkProbe]]
    raw: list[dict[str, Any]]


class SingleInsertDataset(Dataset):
    def __init__(self, *, metadata: dict[str, Any] | None, cases: Sequence[dict[str, Any]], source_path: str | Path | None = None):
        self.metadata = dict(metadata or {})
        self.cases = [dict(case) for case in cases]
        self.source_path = None if source_path is None else str(source_path)

    @classmethod
    def from_json(cls, path: str | Path) -> "SingleInsertDataset":
        payload = read_json(path)
        if not isinstance(payload, dict) or "cases" not in payload:
            raise ValueError(f"Unsupported benchmark payload in {path}")
        return cls(metadata=payload.get("metadata"), cases=payload["cases"], source_path=path)

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return dict(self.cases[index])

    def collate_fn(self, batch: Sequence[dict[str, Any]]) -> SingleInsertBatch:
        cases = [_single_insert_case(raw_case) for raw_case in batch]
        return SingleInsertBatch(
            cases=cases,
            insert_cases=[case.insert_case for case in cases],
            general_probes=[list(case.general_probes) for case in cases],
            locality_probes=[list(case.local_probes) for case in cases],
            raw=[dict(case) for case in batch],
        )


class SequentialDataset(Dataset):
    def __init__(self, *, metadata: dict[str, Any] | None, cases: Sequence[dict[str, Any]], source_path: str | Path | None = None):
        self.metadata = dict(metadata or {})
        self.cases = [dict(case) for case in cases]
        self.source_path = None if source_path is None else str(source_path)

    @classmethod
    def from_json(cls, path: str | Path) -> "SequentialDataset":
        payload = read_json(path)
        if not isinstance(payload, dict) or "cases" not in payload:
            raise ValueError(f"Unsupported benchmark payload in {path}")
        return cls(metadata=payload.get("metadata"), cases=payload["cases"], source_path=path)

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return dict(self.cases[index])

    def collate_fn(self, batch: Sequence[dict[str, Any]]) -> SequentialBatch:
        chains = [_sequential_chain(raw_case) for raw_case in batch]
        return SequentialBatch(
            chains=chains,
            steps=[[step.insert_case for step in chain.steps] for chain in chains],
            step_general_probes=[[list(step.general_probes) for step in chain.steps] for chain in chains],
            final_locality_probes=[list(chain.final_local_probes) for chain in chains],
            raw=[dict(case) for case in batch],
        )
