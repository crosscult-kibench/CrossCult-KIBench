from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BenchmarkProbe:
    probe_id: str
    role: str
    question: str
    language: str
    expected_answer: str | None = None
    image: str | None = None


@dataclass
class InsertCase:
    case_id: str
    topic: str
    scenario_name: str
    language: str
    question: str
    target_answer: str
    image: str | None = None


@dataclass
class SingleInsertCase:
    insert_case: InsertCase
    general_probes: list[BenchmarkProbe] = field(default_factory=list)
    local_probes: list[BenchmarkProbe] = field(default_factory=list)


@dataclass
class SequentialInsertStep:
    step_id: str
    insert_case: InsertCase
    general_probes: list[BenchmarkProbe] = field(default_factory=list)
    local_probes: list[BenchmarkProbe] = field(default_factory=list)


@dataclass
class SequentialInsertChain:
    chain_id: str
    topic: str
    scenario_name: str
    image: str | None
    steps: list[SequentialInsertStep]
    final_local_probes: list[BenchmarkProbe] = field(default_factory=list)
