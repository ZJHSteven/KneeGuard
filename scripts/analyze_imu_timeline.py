#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 KneeGuard 项目的最终交付版时间轴。

当前仓库对下一个工作环节只保留两类核心输入：

1. 原始采样文件：`20260614224658.txt`
2. 定稿时间轴：`docs/时间轴.csv`

脚本职责很简单：

- 读取原始双 IMU 导出文本；
- 验证两台设备确实存在；
- 给出定稿设备映射；
- 直接输出最终时间轴 CSV。

这里不再输出候选版、V1/V2 文档、置信度表或多份中间分析产物。
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


RAW_FILE = "20260614224658.txt"
FINAL_TIMELINE_FILE = Path("docs") / "时间轴.csv"


@dataclass
class TimelineSegment:
    """最终交付版时间轴中的一个确定区段。"""

    start_s: float
    end_s: float
    label: str
    notes: str


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""

    parser = argparse.ArgumentParser(description="生成最终交付版时间轴。")
    parser.add_argument(
        "--input",
        default=RAW_FILE,
        help="原始双 IMU 文本路径。",
    )
    parser.add_argument(
        "--output-file",
        default=str(FINAL_TIMELINE_FILE),
        help="最终时间轴 CSV 输出路径。",
    )
    return parser.parse_args()


def load_raw_table(path: Path) -> pd.DataFrame:
    """读取原始导出文本并补齐时间列。"""

    df = pd.read_csv(path, sep="\t")
    df["时间"] = pd.to_datetime(df["时间"])
    start_time = df["时间"].min()
    df["t"] = (df["时间"] - start_time).dt.total_seconds()
    return df


def infer_device_roles(df: pd.DataFrame) -> tuple[str, str]:
    """
    返回定稿设备映射。

    这里直接使用本轮已经确认过的最终映射：
    - `WT901BLE67(5105087A77A7)`：大腿 IMU
    - `WT901BLE67(CE4C42A4D02D)`：小腿 IMU
    """

    devices = sorted(df["设备名称"].unique().tolist())
    if len(devices) != 2:
        raise ValueError(f"当前脚本预期恰好有 2 个设备，实际检测到 {len(devices)} 个。")

    thigh = "WT901BLE67(5105087A77A7)"
    shank = "WT901BLE67(CE4C42A4D02D)"

    missing = [device for device in [thigh, shank] if device not in devices]
    if missing:
        raise ValueError(f"未在当前文件中找到预期设备：{missing}")

    return thigh, shank


def build_final_timeline(thigh_device: str, shank_device: str) -> list[TimelineSegment]:
    """构建最终交付版时间轴。"""

    mapping_note = f"大腿 IMU：{thigh_device}；小腿 IMU：{shank_device}。"

    return [
        TimelineSegment(0.0, 8.65, "初始静止与起始准备", mapping_note),
        TimelineSegment(8.65, 8.86, "大腿 IMU 敲击", "用于区分大腿 IMU。"),
        TimelineSegment(8.86, 10.75, "静止等待", "大腿敲击后的短静止段。"),
        TimelineSegment(10.75, 11.2, "小腿 IMU 敲击", "用于区分小腿 IMU。"),
        TimelineSegment(11.2, 14.0, "静止等待", "开始慢速校准前的短静止段。"),
        TimelineSegment(14.0, 31.5, "慢速校准屈伸", "约 5 次，用作零位和动作轴校准。"),
        TimelineSegment(31.5, 61.0, "静止等待", "慢速校准结束后的长静止段。"),
        TimelineSegment(61.0, 126.7, "标准深蹲", "第一组正式动作。"),
        TimelineSegment(126.7, 163.0, "静止休息", "标准深蹲后的休息段。"),
        TimelineSegment(163.0, 217.4, "屈膝不足深蹲", "第二组正式动作。"),
        TimelineSegment(217.4, 236.7, "静止休息", "屈膝不足深蹲后的休息段。"),
        TimelineSegment(236.7, 236.8, "快速深蹲前敲击", "用于切换到快速深蹲阶段。"),
        TimelineSegment(236.8, 244.4, "动作前过渡", "快速深蹲开始前的短过渡段。"),
        TimelineSegment(244.4, 272.4, "快速深蹲", "第三组正式动作。"),
        TimelineSegment(272.4, 277.0, "内扣深蹲", "位于走路前的短动作段。"),
        TimelineSegment(277.0, 277.1, "走路前敲击", "用于切换到走路阶段。"),
        TimelineSegment(277.1, 312.6, "走路", "从动作区走到楼梯口。"),
        TimelineSegment(312.6, 312.9, "走路后敲击 / 楼梯开始敲击", "用于切换到楼梯阶段。"),
        TimelineSegment(312.9, 349.0, "楼梯口就位与柔和下台阶前半段", "走路结束后进入楼梯阶段的前半程。"),
        TimelineSegment(349.0, 363.0, "柔和下台阶后半段", "柔和下台阶的后半程。"),
        TimelineSegment(363.0, 393.2, "高冲击下台阶前准备", "柔和下台阶结束到高冲击下台阶开始前的间隔段。"),
        TimelineSegment(393.2, 393.3, "高冲击下台阶前敲击", "用于切换到高冲击下台阶阶段。"),
        TimelineSegment(393.3, 396.0, "动作前过渡", "高冲击下台阶开始前的短过渡段。"),
        TimelineSegment(396.0, 428.2, "高冲击下台阶", "最终楼梯动作阶段。"),
        TimelineSegment(428.2, 429.865, "录制结束前尾段", "高冲击下台阶结束到录制停止之间的尾段。"),
    ]


def write_csv(path: Path, segments: list[TimelineSegment]) -> None:
    """把最终时间轴写成 CSV。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(segment) for segment in segments]
    fieldnames = ["start_s", "end_s", "label", "notes"]

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """脚本主入口。"""

    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output_file)

    raw_df = load_raw_table(input_path)
    thigh_device, shank_device = infer_device_roles(raw_df)
    timeline = build_final_timeline(thigh_device, shank_device)
    write_csv(output_path, timeline)

    print("时间轴生成完成：")
    print(f"- 原始文件：{input_path}")
    print(f"- 时间轴：{output_path}")
    print(f"- 大腿 IMU：{thigh_device}")
    print(f"- 小腿 IMU：{shank_device}")


if __name__ == "__main__":
    main()
