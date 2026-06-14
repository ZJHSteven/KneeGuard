#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
导出 Web 演示系统可直接读取的 KneeGuard 样例数据。

前端页面不应该同时解析时间轴 CSV、特征 CSV 和风险 CSV。原因很简单：
前端越薄，演示越稳定；数据结构越固定，后续接图表和 3D 动画越省事。

本脚本把当前已经生成的三类结果合并成一个 JSON：

- meta：数据集名称、设备映射和阶段数量。
- timeline：原始时间轴，用于画时间条。
- segments：带特征、风险等级、解释和建议的动作阶段列表。
- evaluated_segments：只保留正式评估动作，方便首页展示风险概览。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


TIMELINE_FILE = Path("docs") / "时间轴.csv"
SUMMARY_FILE = Path("data") / "processed" / "segment_summary.csv"
RISK_FILE = Path("data") / "processed" / "risk_assessment.csv"
OUTPUT_FILE = Path("web") / "public" / "demo-data.json"

THIGH_DEVICE = "WT901BLE67(5105087A77A7)"
SHANK_DEVICE = "WT901BLE67(CE4C42A4D02D)"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""

    parser = argparse.ArgumentParser(description="导出前端演示 JSON 数据。")
    parser.add_argument("--timeline", default=str(TIMELINE_FILE), help="时间轴 CSV 路径。")
    parser.add_argument("--summary", default=str(SUMMARY_FILE), help="阶段汇总 CSV 路径。")
    parser.add_argument("--risk", default=str(RISK_FILE), help="风险评估 CSV 路径。")
    parser.add_argument("--output", default=str(OUTPUT_FILE), help="前端 JSON 输出路径。")
    return parser.parse_args()


def read_csv(path: Path, required_columns: set[str]) -> pd.DataFrame:
    """读取 CSV 并检查必要列。"""

    if not path.exists():
        raise FileNotFoundError(f"找不到输入文件：{path}")
    df = pd.read_csv(path)
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise ValueError(f"{path} 缺少必要列：{missing_columns}")
    return df


def clean_value(value: Any) -> Any:
    """把 pandas/numpy 类型转换成 JSON 更稳定的普通 Python 类型。"""

    if pd.isna(value):
        return None
    if isinstance(value, float):
        return round(value, 6)
    if hasattr(value, "item"):
        return value.item()
    return value


def row_to_dict(row: pd.Series) -> dict[str, Any]:
    """把一行 pandas 数据转换成普通字典。"""

    return {key: clean_value(value) for key, value in row.to_dict().items()}


def build_demo_payload(timeline_df: pd.DataFrame, summary_df: pd.DataFrame, risk_df: pd.DataFrame) -> dict[str, Any]:
    """组装前端演示 JSON。

    risk_df 已经包含阶段特征和风险输出，因此 segments 以 risk_df 为主。
    timeline_df 单独保留，是为了前端后续可以画完整时间条，包括非评估段。
    """

    timeline = [row_to_dict(row) for _, row in timeline_df.iterrows()]
    segments = [row_to_dict(row) for _, row in risk_df.iterrows()]
    evaluated_segments = [segment for segment in segments if segment.get("risk_level") != "非评估段"]

    high_risk_count = sum(1 for segment in evaluated_segments if segment.get("risk_level") == "高风险")
    medium_risk_count = sum(1 for segment in evaluated_segments if segment.get("risk_level") == "中风险")
    low_risk_count = sum(1 for segment in evaluated_segments if segment.get("risk_level") == "低风险")

    return {
        "meta": {
            "project": "KneeGuard",
            "sample_file": "20260614224658.txt",
            "thigh_device": THIGH_DEVICE,
            "shank_device": SHANK_DEVICE,
            "timeline_segment_count": int(len(timeline_df)),
            "summary_segment_count": int(len(summary_df)),
            "evaluated_segment_count": int(len(evaluated_segments)),
            "risk_counts": {
                "high": int(high_risk_count),
                "medium": int(medium_risk_count),
                "low": int(low_risk_count),
            },
        },
        "timeline": timeline,
        "segments": segments,
        "evaluated_segments": evaluated_segments,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """写出前端 JSON 文件。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    """命令行入口。"""

    args = parse_args()
    timeline_df = read_csv(Path(args.timeline), {"start_s", "end_s", "label", "notes"})
    summary_df = read_csv(Path(args.summary), {"start_s", "end_s", "label", "acc_norm_max_g"})
    risk_df = read_csv(Path(args.risk), {"start_s", "end_s", "label", "risk_score", "risk_level", "risk_reason"})

    payload = build_demo_payload(timeline_df, summary_df, risk_df)
    output_path = Path(args.output)
    write_json(output_path, payload)

    print("前端演示数据导出完成：")
    print(f"- 输出文件：{output_path}")
    print(f"- 时间轴阶段数：{payload['meta']['timeline_segment_count']}")
    print(f"- 正式评估阶段数：{payload['meta']['evaluated_segment_count']}")
    print(f"- 高风险阶段数：{payload['meta']['risk_counts']['high']}")


if __name__ == "__main__":
    main()
