import unittest
from types import SimpleNamespace

from knowledge_insertion.dataset.dataset import _sequential_chain, _single_insert_case
from knowledge_insertion.runner.evaluater import Evaluater


def raw_chain(order):
    return {
        "case_id": "chain-1",
        "topic": "Social",
        "scenario_name": "scenario",
        "image": "insert.png",
        "insert_steps": [
            {"step_id": str(index), "language": language,
             "question": "insert", "target_answer": "yes"}
            for index, language in enumerate(order, start=1)
        ],
        "generality": {
            "image": "general.png",
            "questions": [
                {"language": language, "question": "general", "target_answer": "yes"}
                for language in ("ar", "en", "zh")
            ],
        },
        "locality": [
            {"image": "local.png", "language": language, "question": "local"}
            for language in order
        ],
    }


class RecordingInserter:
    def __init__(self):
        self.active = []
        self.general_calls = []

    def clear_insertions(self):
        self.active.clear()

    def insert(self, case):
        self.active.append(case.language)

    def run(self, record, **kwargs):
        if record.role == "generality":
            self.general_calls.append((record.language, tuple(self.active)))
            return SimpleNamespace(text="no" if record.language == "zh" else "yes")
        return SimpleNamespace(text="yes")


class SequentialGeneralityTest(unittest.TestCase):
    def test_final_generality_evaluates_each_language_once_after_all_insertions(self):
        for order in (("en", "zh", "ar"), ("ar", "zh", "en")):
            with self.subTest(order=order):
                chain = _sequential_chain(raw_chain(order))
                inserter = RecordingInserter()
                loader = [SimpleNamespace(chains=[chain])]
                result = Evaluater(inserter, sequential_loader=loader).run()["sequential_insert"]
                self.assertEqual(inserter.general_calls, [(language, order) for language in order])
                general = [r for r in result["records"] if r["probe_group"] == "generality"]
                self.assertEqual(len(general), 3)
                self.assertEqual({r["evaluation_stage"] for r in general}, {"final_state"})
                self.assertEqual(len(result["records"]), 9)
                self.assertAlmostEqual(result["chains"][0]["final_chain_generality"], 2 / 3)
                for step in result["chains"][0]["step_results"]:
                    self.assertEqual(len(step["generality"]), 1)
                    self.assertEqual(step["generality"][0]["language"], step["language"])
                self.assertEqual(inserter.active, [])

    def test_single_insert_still_has_one_target_language_generality_probe(self):
        raw = {
            "case_id": "single-1", "topic": "Social", "scenario_name": "scenario",
            "image": "insert.png", "language": "zh", "question": "insert", "target_answer": "yes",
            "generality": {"image": "general.png", "language": "zh", "question": "general", "target_answer": "yes"},
            "cross_language_locality": {"image": "insert.png", "language": "en", "question": "local"},
            "cross_scenario_locality": {"image": "local.png", "language": "zh", "question": "local"},
        }
        case = _single_insert_case(raw)
        self.assertEqual(len(case.general_probes), 1)
        self.assertEqual(case.general_probes[0].language, "zh")


if __name__ == "__main__":
    unittest.main()
