from __future__ import annotations

import json
import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rag_plan_qwen3


class SkillCatalogTests(unittest.TestCase):
    def _skills(self) -> list[dict]:
        return json.loads(rag_plan_qwen3.SKILLS_JSON_PATH.read_text(encoding="utf-8"))

    def _recoveries(self) -> list[dict]:
        return json.loads(
            rag_plan_qwen3.RECOVERY_TEMPLATES_JSON_PATH.read_text(encoding="utf-8")
        )

    def test_catalog_is_project_local_and_contains_six_executors(self) -> None:
        self.assertEqual(
            rag_plan_qwen3.SKILLS_JSON_PATH,
            ROOT / "skills" / "atomic_skills.json",
        )
        skills = self._skills()
        self.assertEqual(
            {skill["action"] for skill in skills},
            {"pick", "place", "push", "press", "pull", "rotate"},
        )
        self.assertEqual(len(skills), 6)

    def test_each_catalog_entry_has_an_executable_contract(self) -> None:
        skills = self._skills()
        for skill in skills:
            self.assertTrue(skill["parameters"])
            self.assertIn(skill["action"], skill["function_call"])
            self.assertTrue(skill["description"])
            self.assertTrue(skill["aliases"])
            self.assertTrue(skill["applicable_scenarios"])
            self.assertTrue(skill["preconditions"])
            self.assertTrue(skill["success_conditions"])
            self.assertTrue(skill["forbidden_conditions"])
            self.assertTrue(skill["confusable_with"])
            self.assertTrue(skill["examples"])
            self.assertTrue(skill["recovery_template_ids"])
            self.assertTrue(skill["executor"].endswith(f".{skill['action']}"))

    def test_planner_context_exposes_action_names(self) -> None:
        context = rag_plan_qwen3._load_skills_context()
        for action in ("pick", "place", "push", "press", "pull", "rotate"):
            self.assertIn(f"动作名: {action}", context)
        self.assertIn("前置条件:", context)
        self.assertIn("易混淆技能区别:", context)

    def test_recovery_catalog_has_four_bounded_templates(self) -> None:
        self.assertEqual(
            rag_plan_qwen3.RECOVERY_TEMPLATES_JSON_PATH,
            ROOT / "skills" / "recovery_templates.json",
        )
        recoveries = self._recoveries()
        self.assertEqual(
            {item["failure_type"] for item in recoveries},
            {
                "target_unreachable",
                "grasp_failed",
                "no_expected_state_change",
                "unsatisfied_precondition",
            },
        )
        self.assertEqual(len(recoveries), 4)
        for template in recoveries:
            self.assertEqual(template["max_retries"], 1)
            self.assertFalse(template["automatic_execution"])
            self.assertTrue(template["trigger_signals"])
            self.assertTrue(template["verification"])
            self.assertTrue(template["abort_conditions"])
            self.assertEqual(
                [step["order"] for step in template["recovery_steps"]],
                list(range(1, len(template["recovery_steps"]) + 1)),
            )

    def test_skill_recovery_references_are_valid_and_applicable(self) -> None:
        recoveries = {item["id"]: item for item in self._recoveries()}
        for skill in self._skills():
            for recovery_id in skill["recovery_template_ids"]:
                self.assertIn(recovery_id, recoveries)
                self.assertIn(skill["action"], recoveries[recovery_id]["applicable_skills"])

    def test_planner_context_exposes_recovery_guidance(self) -> None:
        context = rag_plan_qwen3._load_recovery_context()
        for recovery_id in (
            "recover_unreachable_target",
            "recover_grasp_failure",
            "recover_no_expected_state_change",
            "recover_unsatisfied_precondition",
        ):
            self.assertIn(f"模板ID: {recovery_id}", context)
        self.assertIn("最多重试: 1", context)


if __name__ == "__main__":
    unittest.main()
