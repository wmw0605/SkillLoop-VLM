from __future__ import annotations

import json
import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from catalog_retrieval import retrieve_entries
import rag_plan_qwen3


class CatalogRetrievalTests(unittest.TestCase):
    def test_action_key_schema_adapter_preserves_action_order(self) -> None:
        raw = {"steps": [
            {"rotate": "红色方块", "angle_degrees": 90},
            {"pick": ["红色方块", -0.01, None]},
            {"place": [0.3, 0.1, 0.79]},
            {"press": {"target_label": "红色按钮"}},
        ]}
        normalized, changed = rag_plan_qwen3._normalize_step_schema(raw)
        self.assertTrue(changed)
        self.assertEqual(
            [step["action"] for step in normalized["steps"]],
            ["rotate", "pick", "place", "press"],
        )
        self.assertEqual(normalized["steps"][1]["target_label"], "红色方块")
        self.assertEqual(normalized["steps"][2]["place_xyz"], [0.3, 0.1, 0.79])
        self.assertNotIn("action", raw["steps"][0])

    @classmethod
    def setUpClass(cls) -> None:
        cls.skills = json.loads(
            rag_plan_qwen3.SKILLS_JSON_PATH.read_text(encoding="utf-8")
        )
        cls.recoveries = json.loads(
            rag_plan_qwen3.RECOVERY_TEMPLATES_JSON_PATH.read_text(encoding="utf-8")
        )

    def test_each_explicit_skill_instruction_ranks_expected_action_first(self) -> None:
        cases = {
            "抓起红色方块": "pick",
            "把苹果放入盘子": "place",
            "把红色方块向右推6厘米": "push",
            "按下红色按钮": "press",
            "把方块向我拉6厘米": "pull",
            "将长条物体逆时针旋转30度": "rotate",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                hits = retrieve_entries(query, self.skills, top_k=3)
                self.assertEqual(hits[0][0]["action"], expected)

    def test_compound_pick_place_query_retrieves_both_skills(self) -> None:
        hits = retrieve_entries(
            "抓起红色方块并放到绿色区域", self.skills, top_k=3
        )
        self.assertTrue({"pick", "place"}.issubset({entry["action"] for entry, _ in hits}))

    def test_failure_feedback_ranks_matching_recovery_first(self) -> None:
        cases = {
            "IK求解失败，目标位置不可达": "target_unreachable",
            "夹爪闭合后物体滑落": "grasp_failed",
            "按钮没有产生状态变化": "no_expected_state_change",
            "Place前没有已夹持目标": "unsatisfied_precondition",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                hits = retrieve_entries(query, self.recoveries, top_k=2)
                self.assertEqual(hits[0][0]["failure_type"], expected)

    def test_topk_mode_limits_context_and_omits_recovery_without_feedback(self) -> None:
        skill_context, recovery_context, report = (
            rag_plan_qwen3._retrieve_catalog_contexts(
                task="按下红色按钮",
                feedback="",
                mode="topk",
                skill_top_k=2,
                recovery_top_k=1,
            )
        )
        self.assertEqual(len(report["selected_skills"]), 2)
        self.assertEqual(report["selected_skills"][0]["id"], "atomic_press")
        self.assertEqual(report["selected_recoveries"], [])
        self.assertEqual(recovery_context, "")
        self.assertIn("动作名: press", skill_context)
        self.assertLess(
            report["context_chars"]["skills"],
            report["catalog_text_chars"]["skills"],
        )

    def test_topk_mode_retrieves_recovery_only_when_feedback_exists(self) -> None:
        _, recovery_context, report = rag_plan_qwen3._retrieve_catalog_contexts(
            task="抓起红色方块",
            feedback="夹爪闭合后物体滑落",
            mode="topk",
            skill_top_k=3,
            recovery_top_k=1,
        )
        self.assertEqual(
            report["selected_recoveries"][0]["id"], "recover_grasp_failure"
        )
        self.assertIn("模板ID: recover_grasp_failure", recovery_context)

    def test_task_only_ablation_omits_failure_feedback_from_recovery_query(self) -> None:
        _, _, structured = rag_plan_qwen3._retrieve_catalog_contexts(
            task="抓起红色方块",
            feedback="夹爪闭合后物体滑落",
            mode="topk",
            skill_top_k=3,
            recovery_top_k=2,
            recovery_query_mode="structured",
        )
        _, _, task_only = rag_plan_qwen3._retrieve_catalog_contexts(
            task="抓起红色方块",
            feedback="夹爪闭合后物体滑落",
            mode="topk",
            skill_top_k=3,
            recovery_top_k=2,
            recovery_query_mode="task_only",
        )
        self.assertIn("失败反馈", structured["recovery_query"])
        self.assertEqual(task_only["recovery_query"], "抓起红色方块")
        self.assertEqual(task_only["feedback"], "夹爪闭合后物体滑落")
        self.assertEqual(task_only["recovery_query_mode"], "task_only")

    def test_all_mode_is_full_static_prompt_baseline(self) -> None:
        _, _, report = rag_plan_qwen3._retrieve_catalog_contexts(
            task="按下按钮",
            feedback="",
            mode="all",
            skill_top_k=1,
            recovery_top_k=1,
        )
        self.assertEqual(len(report["selected_skills"]), 6)
        self.assertEqual(len(report["selected_recoveries"]), 0)

    def test_matched_random_has_equal_card_counts_and_is_query_independent(self) -> None:
        _, _, first = rag_plan_qwen3._retrieve_catalog_contexts(
            task="按下按钮",
            feedback="按钮没有产生状态变化",
            mode="matched_random",
            skill_top_k=4,
            recovery_top_k=2,
            retrieval_seed=17,
        )
        _, _, second = rag_plan_qwen3._retrieve_catalog_contexts(
            task="抓起苹果",
            feedback="夹爪闭合后物体滑落",
            mode="matched_random",
            skill_top_k=4,
            recovery_top_k=2,
            retrieval_seed=17,
        )
        self.assertEqual(len(first["selected_skills"]), 4)
        self.assertEqual(len(first["selected_recoveries"]), 2)
        self.assertEqual(first["selected_skills"], second["selected_skills"])
        self.assertEqual(first["selected_recoveries"], second["selected_recoveries"])
        self.assertEqual(first["retrieval_seed"], 17)

    def test_all_mode_adds_recoveries_only_after_feedback(self) -> None:
        _, _, report = rag_plan_qwen3._retrieve_catalog_contexts(
            task="按下按钮",
            feedback="按钮没有产生状态变化",
            mode="all",
            skill_top_k=1,
            recovery_top_k=1,
        )
        self.assertEqual(len(report["selected_skills"]), 6)
        self.assertEqual(len(report["selected_recoveries"]), 4)

    def test_nonpositive_topk_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            retrieve_entries("抓取", self.skills, top_k=0)


if __name__ == "__main__":
    unittest.main()
