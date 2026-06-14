#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试第一版规则风险评估模型。

测试重点不是证明医学结论，而是保证工程逻辑稳定：
- 静止、敲击、准备等阶段不会被当成正式风险动作。
- 高冲击下台阶会输出高风险。
- 标准深蹲作为参考动作时保持低风险。
- 输出表必须包含报告和前端需要的解释字段。
"""

from __future__ import annotations

import unittest

import pandas as pd

from scripts.risk_assessment import build_risk_assessment


def make_summary_fixture() -> pd.DataFrame:
    """构造最小阶段汇总表，覆盖低风险、高风险和非评估段。"""

    return pd.DataFrame(
        [
            {
                "start_s": 0.0,
                "end_s": 1.0,
                "duration_s": 1.0,
                "label": "静止等待",
                "sample_count_total": 20,
                "acc_norm_max_g": 1.0,
                "gyro_norm_max_dps": 5.0,
                "thigh_angle_x_range_deg": 1.0,
                "shank_angle_x_range_deg": 1.0,
                "relative_angle_pair_count": 10,
                "relative_angle_x_range_deg": 1.0,
                "relative_angle_y_range_deg": 1.0,
                "relative_angle_z_range_deg": 1.0,
            },
            {
                "start_s": 1.0,
                "end_s": 2.0,
                "duration_s": 1.0,
                "label": "标准深蹲",
                "sample_count_total": 20,
                "acc_norm_max_g": 1.2,
                "gyro_norm_max_dps": 120.0,
                "thigh_angle_x_range_deg": 45.0,
                "shank_angle_x_range_deg": 60.0,
                "relative_angle_pair_count": 10,
                "relative_angle_x_range_deg": 40.0,
                "relative_angle_y_range_deg": 10.0,
                "relative_angle_z_range_deg": 10.0,
            },
            {
                "start_s": 2.0,
                "end_s": 3.0,
                "duration_s": 1.0,
                "label": "高冲击下台阶",
                "sample_count_total": 20,
                "acc_norm_max_g": 6.0,
                "gyro_norm_max_dps": 700.0,
                "thigh_angle_x_range_deg": 30.0,
                "shank_angle_x_range_deg": 100.0,
                "relative_angle_pair_count": 10,
                "relative_angle_x_range_deg": 100.0,
                "relative_angle_y_range_deg": 80.0,
                "relative_angle_z_range_deg": 120.0,
            },
            {
                "start_s": 3.0,
                "end_s": 4.0,
                "duration_s": 1.0,
                "label": "柔和下台阶后半段",
                "sample_count_total": 20,
                "acc_norm_max_g": 2.0,
                "gyro_norm_max_dps": 250.0,
                "thigh_angle_x_range_deg": 25.0,
                "shank_angle_x_range_deg": 55.0,
                "relative_angle_pair_count": 10,
                "relative_angle_x_range_deg": 50.0,
                "relative_angle_y_range_deg": 40.0,
                "relative_angle_z_range_deg": 40.0,
            },
        ]
    )


class RiskAssessmentTest(unittest.TestCase):
    """规则风险模型测试集合。"""

    def test_non_evaluated_segment_is_marked_explicitly(self) -> None:
        """静止阶段应被标成非评估段。"""

        result = build_risk_assessment(make_summary_fixture())
        static_row = result[result["label"] == "静止等待"].iloc[0]

        self.assertEqual(static_row["risk_level"], "非评估段")
        self.assertEqual(static_row["risk_score"], 0)

    def test_standard_squat_stays_low_risk(self) -> None:
        """标准深蹲在示例数据中应作为低风险参考。"""

        result = build_risk_assessment(make_summary_fixture())
        standard_row = result[result["label"] == "标准深蹲"].iloc[0]

        self.assertEqual(standard_row["risk_level"], "低风险")
        self.assertIn("标准深蹲参考动作", standard_row["risk_reason"])

    def test_high_impact_stair_is_high_risk(self) -> None:
        """高冲击下台阶应触发高风险规则。"""

        result = build_risk_assessment(make_summary_fixture())
        high_impact_row = result[result["label"] == "高冲击下台阶"].iloc[0]

        self.assertEqual(high_impact_row["risk_level"], "高风险")
        self.assertGreaterEqual(high_impact_row["risk_score"], 70)
        self.assertIn("加速度峰值", high_impact_row["risk_reason"])

    def test_result_contains_explanation_fields(self) -> None:
        """输出表必须包含报告和前端会读取的解释字段。"""

        result = build_risk_assessment(make_summary_fixture())

        self.assertIn("risk_reason", result.columns)
        self.assertIn("suggestion", result.columns)
        self.assertTrue(result["risk_reason"].astype(str).str.len().min() > 0)
        self.assertTrue(result["suggestion"].astype(str).str.len().min() > 0)


if __name__ == "__main__":
    unittest.main()
