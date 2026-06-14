#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试前端演示 JSON 导出逻辑。

这组测试保证前端即将读取的数据结构稳定：
- meta 中必须包含风险计数。
- evaluated_segments 只能包含正式评估动作。
- segments 必须保留完整阶段，方便画完整时间轴。
"""

from __future__ import annotations

import unittest

import pandas as pd

from scripts.export_demo_data import build_demo_payload


class ExportDemoDataTest(unittest.TestCase):
    """前端演示数据导出测试集合。"""

    def test_build_demo_payload_keeps_timeline_and_evaluated_segments(self) -> None:
        """JSON payload 应同时保留完整时间轴和正式评估动作。"""

        timeline_df = pd.DataFrame(
            [
                {"start_s": 0.0, "end_s": 1.0, "label": "静止等待", "notes": "测试"},
                {"start_s": 1.0, "end_s": 2.0, "label": "标准深蹲", "notes": "测试"},
            ]
        )
        summary_df = pd.DataFrame(
            [
                {"start_s": 0.0, "end_s": 1.0, "label": "静止等待", "acc_norm_max_g": 1.0},
                {"start_s": 1.0, "end_s": 2.0, "label": "标准深蹲", "acc_norm_max_g": 1.2},
            ]
        )
        risk_df = pd.DataFrame(
            [
                {
                    "start_s": 0.0,
                    "end_s": 1.0,
                    "label": "静止等待",
                    "risk_score": 0,
                    "risk_level": "非评估段",
                    "risk_reason": "测试",
                },
                {
                    "start_s": 1.0,
                    "end_s": 2.0,
                    "label": "标准深蹲",
                    "risk_score": 20,
                    "risk_level": "低风险",
                    "risk_reason": "测试",
                },
            ]
        )

        payload = build_demo_payload(timeline_df, summary_df, risk_df)

        self.assertEqual(payload["meta"]["timeline_segment_count"], 2)
        self.assertEqual(payload["meta"]["evaluated_segment_count"], 1)
        self.assertEqual(payload["meta"]["risk_counts"]["low"], 1)
        self.assertEqual(len(payload["segments"]), 2)
        self.assertEqual(len(payload["evaluated_segments"]), 1)


if __name__ == "__main__":
    unittest.main()
