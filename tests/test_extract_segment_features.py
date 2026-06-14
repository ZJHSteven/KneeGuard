#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试 `scripts/extract_segment_features.py` 的核心数据处理逻辑。

这里不直接依赖真实大文件，而是用很小的合成数据覆盖关键边界：

1. 时间轴正常读取。
2. 时间轴重叠时报错。
3. 原始数据能按阶段和设备切成特征表。
4. 汇总表能够生成每个阶段一行的结果。

这样做的目的，是保证后续修改风险公式或模型时，底层切片逻辑不会被误伤。
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.extract_segment_features import (
    SHANK_DEVICE,
    THIGH_DEVICE,
    build_segment_features,
    build_segment_summary,
    load_timeline,
)


def make_raw_fixture() -> pd.DataFrame:
    """构造最小双 IMU 数据。

    每个设备各有 4 个采样点，时间覆盖 0 到 1.5 秒。这样可以测试两个阶段、
    两台设备和基础统计量是否都能正常输出。
    """

    rows = []
    for device_name in [THIGH_DEVICE, SHANK_DEVICE]:
        for index, t in enumerate([0.0, 0.5, 1.0, 1.5]):
            rows.append(
                {
                    "t": t,
                    "设备名称": device_name,
                    "加速度X(g)": 1.0 + index,
                    "加速度Y(g)": 0.0,
                    "加速度Z(g)": 0.0,
                    "角速度X(°/s)": 10.0 + index,
                    "角速度Y(°/s)": 0.0,
                    "角速度Z(°/s)": 0.0,
                    "角度X(°)": 90.0 + index,
                    "角度Y(°)": 5.0 + index,
                    "角度Z(°)": -10.0 - index,
                }
            )
    return pd.DataFrame(rows)


def write_timeline(path: Path, rows: list[dict[str, object]]) -> None:
    """写出测试时间轴 CSV。"""

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["start_s", "end_s", "label", "notes"])
        writer.writeheader()
        writer.writerows(rows)


class ExtractSegmentFeaturesTest(unittest.TestCase):
    """特征提取脚本的单元测试集合。"""

    def test_load_timeline_accepts_valid_rows(self) -> None:
        """正常时间轴应当被解析成两个阶段。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "timeline.csv"
            write_timeline(
                path,
                [
                    {"start_s": 0.0, "end_s": 1.0, "label": "阶段A", "notes": "测试"},
                    {"start_s": 1.0, "end_s": 2.0, "label": "阶段B", "notes": "测试"},
                ],
            )

            segments = load_timeline(path)

        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0].label, "阶段A")

    def test_load_timeline_rejects_overlapping_rows(self) -> None:
        """重叠时间轴会导致样本重复归属，必须直接报错。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "timeline.csv"
            write_timeline(
                path,
                [
                    {"start_s": 0.0, "end_s": 1.2, "label": "阶段A", "notes": "测试"},
                    {"start_s": 1.0, "end_s": 2.0, "label": "阶段B", "notes": "测试"},
                ],
            )

            with self.assertRaises(ValueError):
                load_timeline(path)

    def test_build_segment_features_creates_one_row_per_segment_and_device(self) -> None:
        """两个阶段乘以两个设备，应当得到四行特征。"""

        raw_df = make_raw_fixture()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "timeline.csv"
            write_timeline(
                path,
                [
                    {"start_s": 0.0, "end_s": 1.0, "label": "阶段A", "notes": "测试"},
                    {"start_s": 1.0, "end_s": 2.0, "label": "阶段B", "notes": "测试"},
                ],
            )
            segments = load_timeline(path)

        features = build_segment_features(raw_df, segments)

        self.assertEqual(len(features), 4)
        self.assertEqual(set(features["device_role"]), {"大腿", "小腿"})
        self.assertTrue((features["sample_count"] == 2).all())
        self.assertIn("acc_norm_max_g", features.columns)
        self.assertIn("gyro_norm_max_dps", features.columns)

    def test_build_segment_summary_creates_one_row_per_segment(self) -> None:
        """汇总表应当把两台设备合并成每个阶段一行。"""

        raw_df = make_raw_fixture()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "timeline.csv"
            write_timeline(
                path,
                [
                    {"start_s": 0.0, "end_s": 1.0, "label": "阶段A", "notes": "测试"},
                    {"start_s": 1.0, "end_s": 2.0, "label": "阶段B", "notes": "测试"},
                ],
            )
            segments = load_timeline(path)

        features = build_segment_features(raw_df, segments)
        summary = build_segment_summary(raw_df, segments, features)

        self.assertEqual(len(summary), 2)
        self.assertIn("relative_angle_x_range_deg", summary.columns)
        self.assertIn("relative_angle_pair_count", summary.columns)
        self.assertTrue((summary["sample_count_total"] == 4).all())


if __name__ == "__main__":
    unittest.main()
