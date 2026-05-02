from __future__ import annotations

from typing import Dict, Iterable, List

from tqdm.auto import tqdm

from knowledge_insertion.dataset.records import BenchmarkProbe, InsertCase

from .metrics import aggregate_scores, score_locality, score_prediction, summarize_scores


class Evaluater:
    def __init__(
        self,
        inserter,
        single_loader=None,
        sequential_loader=None,
        max_new_tokens: int = 128,
        max_eval_batches: int | None = None,
    ):
        self.inserter = inserter
        self.single_loader = single_loader
        self.sequential_loader = sequential_loader
        self.max_new_tokens = max_new_tokens
        self.max_eval_batches = max_eval_batches

    def _log(self, message: str) -> None:
        print(f"[evaluater] {message}", flush=True)

    def _loader_total(self, loader) -> int | None:
        dataset = getattr(loader, "dataset", None)
        if dataset is None:
            return None
        try:
            total = len(dataset)
        except TypeError:
            return None
        if self.max_eval_batches is None:
            return total

        batch_size = getattr(loader, "batch_size", None)
        if batch_size is None:
            return total
        return min(total, self.max_eval_batches * max(batch_size, 1))

    def _iter_limited_batches(self, loader):
        for batch_index, batch in enumerate(loader):
            if self.max_eval_batches is not None and batch_index >= self.max_eval_batches:
                break
            yield batch

    def run(self) -> dict:
        self._log(
            "begin evaluation: "
            f"single_cases={0 if self.single_loader is None else self._loader_total(self.single_loader)}, "
            f"sequential_chains={0 if self.sequential_loader is None else self._loader_total(self.sequential_loader)}, "
            f"max_eval_batches={self.max_eval_batches}"
        )
        return {
            "single_insert": None if self.single_loader is None else self._evaluate_single_insert_cases(),
            "sequential_insert": None if self.sequential_loader is None else self._evaluate_sequential_insert_chains(),
        }

    def _run_text(self, record, *, target_key: str | None = None) -> str:
        return self.inserter.run(
            record,
            target_key=target_key,
            max_new_tokens=self.max_new_tokens,
            include_text=True,
            grad_enabled=False,
            materialize_log_probs=False,
        ).text

    def _reliability_probe(self, case: InsertCase) -> BenchmarkProbe:
        return BenchmarkProbe(
            probe_id=case.case_id,
            role="reliability",
            question=case.question,
            language=case.language,
            expected_answer=case.target_answer,
            image=case.image,
        )

    def _predict_reference_probe(
        self,
        probe: BenchmarkProbe,
        case_type: str,
        topic: str,
        probe_group: str,
        case_id: str | None = None,
        chain_id: str | None = None,
        step_id: str | None = None,
        step_index: int | None = None,
        evaluation_stage: str | None = None,
    ) -> Dict:
        prediction = self._run_text(probe, target_key="expected_answer")
        scored = score_prediction(
            reference=probe.expected_answer,
            prediction=prediction,
        )
        return {
            **scored,
            "probe_id": probe.probe_id,
            "role": probe.role,
            "probe_group": probe_group,
            "language": probe.language,
            "topic": topic,
            "case_type": case_type,
            "case_id": case_id,
            "chain_id": chain_id,
            "step_id": step_id,
            "step_index": step_index,
            "evaluation_stage": evaluation_stage,
            "question": probe.question,
            "expected_answer": probe.expected_answer,
            "prediction": prediction,
        }

    def _predict_reference_probe_group(
        self,
        probes: Iterable[BenchmarkProbe],
        case_type: str,
        topic: str,
        probe_group: str,
        case_id: str | None = None,
        chain_id: str | None = None,
        step_id: str | None = None,
        step_index: int | None = None,
        evaluation_stage: str | None = None,
    ) -> List[Dict]:
        return [
            self._predict_reference_probe(
                probe=probe,
                case_type=case_type,
                topic=topic,
                probe_group=probe_group,
                case_id=case_id,
                chain_id=chain_id,
                step_id=step_id,
                step_index=step_index,
                evaluation_stage=evaluation_stage,
            )
            for probe in probes
        ]

    def _locality_baselines(self, probes: Iterable[BenchmarkProbe]) -> dict[str, str]:
        return {probe.probe_id: self._run_text(probe) for probe in probes}

    def _predict_locality_probe_group(
        self,
        probes: Iterable[BenchmarkProbe],
        baseline_predictions: dict[str, str],
        case_type: str,
        topic: str,
        probe_group: str,
        case_id: str | None = None,
        chain_id: str | None = None,
        step_id: str | None = None,
        step_index: int | None = None,
        evaluation_stage: str | None = None,
    ) -> List[Dict]:
        records = []
        for probe in probes:
            post_insert_prediction = self._run_text(probe)
            baseline_prediction = baseline_predictions.get(probe.probe_id, "")
            scored = score_locality(
                baseline_prediction=baseline_prediction,
                post_insert_prediction=post_insert_prediction,
            )
            records.append(
                {
                    **scored,
                    "probe_id": probe.probe_id,
                    "role": probe.role,
                    "probe_group": probe_group,
                    "language": probe.language,
                    "topic": topic,
                    "case_type": case_type,
                    "case_id": case_id,
                    "chain_id": chain_id,
                    "step_id": step_id,
                    "step_index": step_index,
                    "evaluation_stage": evaluation_stage,
                    "question": probe.question,
                    "expected_answer": None,
                    "baseline_prediction": baseline_prediction,
                    "post_insert_prediction": post_insert_prediction,
                }
            )
        return records

    def _baseline_locality_records(
        self,
        probes: Iterable[BenchmarkProbe],
        baseline_predictions: dict[str, str],
    ) -> List[Dict]:
        return [
            {
                "probe_id": probe.probe_id,
                "role": probe.role,
                "language": probe.language,
                "question": probe.question,
                "baseline_prediction": baseline_predictions.get(probe.probe_id, ""),
            }
            for probe in probes
        ]

    def _evaluate_single_insert_cases(self):
        all_records: List[Dict] = []
        case_results = []
        total_cases = self._loader_total(self.single_loader)
        progress = tqdm(
            total=total_cases,
            desc="Evaluating single",
            dynamic_ncols=True,
            leave=True,
        )

        try:
            for batch in self._iter_limited_batches(self.single_loader):
                for case in batch.cases:
                    insert_case = case.insert_case
                    progress.set_postfix_str(insert_case.case_id)
                    self._log(f"single case {insert_case.case_id}: start")
                    self.inserter.clear_insertions()
                    try:
                        locality_baselines = self._locality_baselines(case.local_probes)
                        self.inserter.insert(insert_case)


                        reliability_records = self._predict_reference_probe_group(
                            probes=[self._reliability_probe(insert_case)],
                            case_type="single_insert",
                            topic=insert_case.topic,
                            probe_group="reliability",
                            case_id=insert_case.case_id,
                            evaluation_stage="post_insert",
                        )
                        generality_records = self._predict_reference_probe_group(
                            probes=case.general_probes,
                            case_type="single_insert",
                            topic=insert_case.topic,
                            probe_group="generality",
                            case_id=insert_case.case_id,
                            evaluation_stage="post_insert",
                        )
                        cross_language_probes = [
                            probe for probe in case.local_probes if probe.role == "cross_language_locality"
                        ]
                        cross_scenario_probes = [
                            probe for probe in case.local_probes if probe.role == "cross_scenario_locality"
                        ]
                        cross_language_locality = self._predict_locality_probe_group(
                            probes=cross_language_probes,
                            baseline_predictions=locality_baselines,
                            case_type="single_insert",
                            topic=insert_case.topic,
                            probe_group="cross_language_locality",
                            case_id=insert_case.case_id,
                            evaluation_stage="post_insert",
                        )
                        cross_scenario_locality = self._predict_locality_probe_group(
                            probes=cross_scenario_probes,
                            baseline_predictions=locality_baselines,
                            case_type="single_insert",
                            topic=insert_case.topic,
                            probe_group="cross_scenario_locality",
                            case_id=insert_case.case_id,
                            evaluation_stage="post_insert",
                        )

                        case_records = (
                            reliability_records
                            + generality_records
                            + cross_language_locality
                            + cross_scenario_locality
                        )
                        all_records.extend(case_records)
                        case_results.append(
                            {
                                "case_id": insert_case.case_id,
                                "topic": insert_case.topic,
                                "language": insert_case.language,
                                "summary": summarize_scores(case_records),
                                "reliability_summary": summarize_scores(reliability_records),
                                "generality_summary": summarize_scores(generality_records),
                                "cross_language_locality_summary": summarize_scores(cross_language_locality),
                                "cross_scenario_locality_summary": summarize_scores(cross_scenario_locality),
                                "baseline_locality": self._baseline_locality_records(case.local_probes, locality_baselines),
                                "reliability": reliability_records,
                                "generality": generality_records,
                                "cross_language_locality": cross_language_locality,
                                "cross_scenario_locality": cross_scenario_locality,
                            }
                        )
                        self._log(f"single case {insert_case.case_id}: done")
                    finally:
                        self.inserter.clear_insertions()
                        progress.update(1)
        finally:
            progress.close()

        return {
            "summary": aggregate_scores(all_records),
            "cases": case_results,
            "records": all_records,
        }

    def _evaluate_sequential_insert_chains(self):
        all_records: List[Dict] = []
        chain_results = []
        total_chains = self._loader_total(self.sequential_loader)
        progress = tqdm(
            total=total_chains,
            desc="Evaluating sequential",
            dynamic_ncols=True,
            leave=True,
        )

        try:
            for batch in self._iter_limited_batches(self.sequential_loader):
                for chain in batch.chains:
                    progress.set_postfix_str(chain.chain_id)
                    self._log(f"sequential chain {chain.chain_id}: start")
                    self.inserter.clear_insertions()
                    try:
                        baseline_predictions = self._locality_baselines(chain.final_local_probes)

                        for step in chain.steps:
                            self.inserter.insert(step.insert_case)

                        step_results = []
                        for step_index, step in enumerate(chain.steps, start=1):
                            reliability_records = self._predict_reference_probe_group(
                                probes=[self._reliability_probe(step.insert_case)],
                                case_type="sequential_insert",
                                topic=step.insert_case.topic,
                                probe_group="reliability",
                                case_id=step.insert_case.case_id,
                                chain_id=chain.chain_id,
                                step_id=step.step_id,
                                step_index=step_index,
                                evaluation_stage="final_state",
                            )
                            generality_records = self._predict_reference_probe_group(
                                probes=step.general_probes,
                                case_type="sequential_insert",
                                topic=step.insert_case.topic,
                                probe_group="generality",
                                case_id=step.insert_case.case_id,
                                chain_id=chain.chain_id,
                                step_id=step.step_id,
                                step_index=step_index,
                                evaluation_stage="final_state",
                            )

                            all_records.extend(reliability_records)
                            all_records.extend(generality_records)
                            step_results.append(
                                {
                                    "step_id": step.step_id,
                                    "step_index": step_index,
                                    "language": step.insert_case.language,
                                    "reliability_summary": summarize_scores(reliability_records),
                                    "generality_summary": summarize_scores(generality_records),
                                    "reliability": reliability_records,
                                    "generality": generality_records,
                                }
                            )

                        final_locality_records = self._predict_locality_probe_group(
                            probes=chain.final_local_probes,
                            baseline_predictions=baseline_predictions,
                            case_type="sequential_insert",
                            topic=chain.topic,
                            probe_group="locality",
                            case_id=chain.chain_id,
                            chain_id=chain.chain_id,
                            evaluation_stage="final_locality",
                        )
                        all_records.extend(final_locality_records)

                        reliability_rouge_scores = [
                            step["reliability_summary"]["avg_rouge_l"] for step in step_results
                        ]
                        generality_rouge_scores = [
                            step["generality_summary"]["avg_rouge_l"] for step in step_results
                        ]
                        chain_records = list(final_locality_records)
                        for step in step_results:
                            chain_records.extend(step["reliability"])
                            chain_records.extend(step["generality"])

                        chain_results.append(
                            {
                                "chain_id": chain.chain_id,
                                "summary": summarize_scores(chain_records),
                                "step_results": step_results,
                                "baseline_locality": self._baseline_locality_records(
                                    chain.final_local_probes,
                                    baseline_predictions,
                                ),
                                "final_locality_summary": summarize_scores(final_locality_records),
                                "final_locality": final_locality_records,
                                "final_chain_reliability": 0.0
                                if not reliability_rouge_scores
                                else sum(reliability_rouge_scores) / len(reliability_rouge_scores),
                                "final_chain_generality": 0.0
                                if not generality_rouge_scores
                                else sum(generality_rouge_scores) / len(generality_rouge_scores),
                            }
                        )
                        self._log(f"sequential chain {chain.chain_id}: done")
                    finally:
                        self.inserter.clear_insertions()
                        progress.update(1)
        finally:
            progress.close()

        return {
            "summary": aggregate_scores(all_records),
            "chains": chain_results,
            "records": all_records,
        }
