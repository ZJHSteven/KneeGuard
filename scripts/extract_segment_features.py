#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 KneeGuard 原始双 IMU 数据中提取动作阶段特征。

本脚本是后续规则风险模型、机器学习模型和报告图表的共同数据入口。
它做的事情分成四步：

1. 读取原始采样文本，并把所有时间转换成“从录制开始算起的秒数”。
2. 读取 `docs/时间轴.csv`，把每一行理解成一个确定的动作阶段。
3. 按“动作阶段 + IMU 设备”切片，计算加速度、角速度和姿态角统计特征。
4. 输出两个 CSV：
   - `segment_features.csv`：每个阶段、每个设备各一行。
   - `segment_summary.csv`：每个阶段汇总一行，便于报告快速引用。

注意：这里先提取稳健的基础特征，不急着把风险公式写死。原因是后续规则模型、
机器学习模型和图表展示都需要同一份干净特征表作为输入。
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


RAW_FILE = Path("20260614224658.txt")
TIMELINE_FILE = Path("docs") / "时间轴.csv"
OUTPUT_DIR = Path("data") / "processed"
FEATURES_FILE = OUTPUT_DIR / "segment_features.csv"
SUMMARY_FILE = OUTPUT_DIR / "segment_summary.csv"

THIGH_DEVICE = "WT901BLE67(5105087A77A7)"
SHANK_DEVICE = "WT901BLE67(CE4C42A4D02D)"

ACC_COLUMNS = ["加速度X(g)", "加速度Y(g)", "加速度Z(g)"]
GYRO_COLUMNS = ["角速度X(°/s)", "角速度Y(°/s)", "角速度Z(°/s)"]
ANGLE_COLUMNS = ["角度X(°)", "角度Y(°)", "角度Z(°)"]


@dataclass(frozen=True)
class TimelineSegment:
    """时间轴中的一个动作阶段。

    start_s 和 end_s 使用相对秒数，label 是后续报告和模型使用的动作标签，
    notes 保留人工标注说明，便于从输出表追溯原始判断。
    """

    start_s: float
    end_s: float
    label: str
    notes: str


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    默认参数直接服务当前仓库；如果后续加入更多采样文件，也可以通过命令行
    指定其他输入路径和输出目录。
    """

    parser = argparse.ArgumentParser(description="提取双 IMU 动作阶段特征。")
    parser.add_argument("--input", default=str(RAW_FILE), help="原始 IMU 文本路径。")
    parser.add_argument("--timeline", default=str(TIMELINE_FILE), help="时间轴 CSV 路径。")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help="特征输出目录。")
    return parser.parse_args()


def load_raw_data(path: Path) -> pd.DataFrame:
    """读取原始 IMU 数据，并补充相对时间列。

    输入：
    - path：维特智能导出的制表符分隔文本。

    输出：
    - pandas.DataFrame，额外包含 `t` 列，表示从录制开始起算的秒数。
    """

    if not path.exists():
        raise FileNotFoundError(f"找不到原始采样文件：{path}")

    df = pd.read_csv(path, sep="\t")
    required_columns = {"时间", "设备名称", *ACC_COLUMNS, *GYRO_COLUMNS, *ANGLE_COLUMNS}
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise ValueError(f"原始数据缺少必要列：{missing_columns}")

    df["时间"] = pd.to_datetime(df["时间"])
    start_time = df["时间"].min()
    df["t"] = (df["时间"] - start_time).dt.total_seconds()
    return df.sort_values(["t", "设备名称"]).reset_index(drop=True)


def load_timeline(path: Path) -> list[TimelineSegment]:
    """读取时间轴 CSV，并做基础边界检查。

    时间轴是后续所有切片的“标签真值”。如果这里出现倒序、空标签或时间重叠，
    后续特征表会整体失真，所以在入口处直接报错。
    """

    if not path.exists():
        raise FileNotFoundError(f"找不到时间轴文件：{path}")

    segments: list[TimelineSegment] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        expected_fields = {"start_s", "end_s", "label", "notes"}
        if set(reader.fieldnames or []) != expected_fields:
            raise ValueError(f"时间轴表头必须是 {sorted(expected_fields)}，实际是 {reader.fieldnames}")

        for row_index, row in enumerate(reader, start=2):
            start_s = float(row["start_s"])
            end_s = float(row["end_s"])
            label = row["label"].strip()
            notes = row["notes"].strip()

            if not label:
                raise ValueError(f"时间轴第 {row_index} 行缺少 label。")
            if end_s <= start_s:
                raise ValueError(f"时间轴第 {row_index} 行 end_s 必须大于 start_s。")
            if segments and start_s < segments[-1].end_s:
                raise ValueError(f"时间轴第 {row_index} 行与上一段发生重叠。")

            segments.append(TimelineSegment(start_s=start_s, end_s=end_s, label=label, notes=notes))

    if not segments:
        raise ValueError("时间轴为空，无法进行切片。")

    return segments


def vector_norm(df: pd.DataFrame, columns: Iterable[str]) -> pd.Series:
    """计算三轴向量模长。

    加速度和角速度都是三轴数据。把三轴合成模长后，可以更直观地比较不同动作
    的总体冲击强度和总体旋转强度。
    """

    squared_sum = None
    for column in columns:
        current = df[column].astype(float) ** 2
        squared_sum = current if squared_sum is None else squared_sum + current
    return squared_sum.apply(math.sqrt)


def device_role(device_name: str) -> str:
    """把设备名称翻译成报告里使用的身体部位角色。"""

    if device_name == THIGH_DEVICE:
        return "大腿"
    if device_name == SHANK_DEVICE:
        return "小腿"
    return "未知"


def safe_std(series: pd.Series) -> float:
    """计算标准差；当样本不足时返回 0，避免输出 NaN 干扰后续模型。"""

    if len(series) < 2:
        return 0.0
    return float(series.std())


def extract_features_for_slice(
    segment: TimelineSegment,
    device_name: str,
    device_df: pd.DataFrame,
) -> dict[str, object]:
    """计算单个“动作阶段 + 设备”的特征。

    输入：
    - segment：当前动作阶段。
    - device_name：当前 IMU 设备名称。
    - device_df：该设备在当前阶段内的所有采样点。

    输出：
    - 一个普通字典，后续直接写入 CSV。字段尽量扁平，便于表格、模型和前端读取。
    """

    row: dict[str, object] = {
        "start_s": segment.start_s,
        "end_s": segment.end_s,
        "duration_s": round(segment.end_s - segment.start_s, 6),
        "label": segment.label,
        "notes": segment.notes,
        "device_name": device_name,
        "device_role": device_role(device_name),
        "sample_count": int(len(device_df)),
    }

    if device_df.empty:
        row.update(
            {
                "actual_start_s": "",
                "actual_end_s": "",
                "sample_rate_hz": 0.0,
                "acc_norm_mean_g": 0.0,
                "acc_norm_std_g": 0.0,
                "acc_norm_max_g": 0.0,
                "gyro_norm_mean_dps": 0.0,
                "gyro_norm_std_dps": 0.0,
                "gyro_norm_max_dps": 0.0,
                "angle_x_range_deg": 0.0,
                "angle_y_range_deg": 0.0,
                "angle_z_range_deg": 0.0,
            }
        )
        return row

    actual_start = float(device_df["t"].min())
    actual_end = float(device_df["t"].max())
    actual_duration = max(actual_end - actual_start, 0.001)
    acc_norm = vector_norm(device_df, ACC_COLUMNS)
    gyro_norm = vector_norm(device_df, GYRO_COLUMNS)

    row.update(
        {
            "actual_start_s": round(actual_start, 6),
            "actual_end_s": round(actual_end, 6),
            "sample_rate_hz": round(len(device_df) / actual_duration, 6),
            "acc_norm_mean_g": round(float(acc_norm.mean()), 6),
            "acc_norm_std_g": round(safe_std(acc_norm), 6),
            "acc_norm_max_g": round(float(acc_norm.max()), 6),
            "gyro_norm_mean_dps": round(float(gyro_norm.mean()), 6),
            "gyro_norm_std_dps": round(safe_std(gyro_norm), 6),
            "gyro_norm_max_dps": round(float(gyro_norm.max()), 6),
            "angle_x_range_deg": round(float(device_df["角度X(°)"].max() - device_df["角度X(°)"].min()), 6),
            "angle_y_range_deg": round(float(device_df["角度Y(°)"].max() - device_df["角度Y(°)"].min()), 6),
            "angle_z_range_deg": round(float(device_df["角度Z(°)"].max() - device_df["角度Z(°)"].min()), 6),
        }
    )
    return row


def build_segment_features(raw_df: pd.DataFrame, segments: list[TimelineSegment]) -> pd.DataFrame:
    """按时间轴生成“动作阶段 + 设备”特征表。"""

    devices = sorted(raw_df["设备名称"].unique().tolist())
    if THIGH_DEVICE not in devices or SHANK_DEVICE not in devices:
        raise ValueError(f"当前数据必须包含已定稿的大腿和小腿 IMU，实际设备为：{devices}")

    rows: list[dict[str, object]] = []
    for segment in segments:
        # 左闭右开可以避免一个采样点刚好落在边界时被重复计入两个阶段。
        segment_df = raw_df[(raw_df["t"] >= segment.start_s) & (raw_df["t"] < segment.end_s)]
        for device_name in devices:
            device_df = segment_df[segment_df["设备名称"] == device_name]
            rows.append(extract_features_for_slice(segment, device_name, device_df))

    return pd.DataFrame(rows)


def relative_angle_ranges(raw_df: pd.DataFrame, segment: TimelineSegment) -> dict[str, float]:
    """计算单个阶段内“大腿 IMU - 小腿 IMU”的相对姿态角范围。

    这里使用 `merge_asof` 做最近时间点对齐。两台蓝牙 IMU 的采样时间不是严格同一行，
    如果直接按行号相减，会把不同时刻的姿态硬配在一起；最近邻时间对齐能更接近真实
    的同一瞬间姿态差。
    """

    segment_df = raw_df[(raw_df["t"] >= segment.start_s) & (raw_df["t"] < segment.end_s)]
    thigh_df = segment_df[segment_df["设备名称"] == THIGH_DEVICE].sort_values("t")
    shank_df = segment_df[segment_df["设备名称"] == SHANK_DEVICE].sort_values("t")

    empty_result = {
        "relative_angle_x_range_deg": 0.0,
        "relative_angle_y_range_deg": 0.0,
        "relative_angle_z_range_deg": 0.0,
        "relative_angle_pair_count": 0,
    }
    if thigh_df.empty or shank_df.empty:
        return empty_result

    aligned = pd.merge_asof(
        thigh_df[["t", *ANGLE_COLUMNS]],
        shank_df[["t", *ANGLE_COLUMNS]],
        on="t",
        direction="nearest",
        tolerance=0.08,
        suffixes=("_thigh", "_shank"),
    ).dropna()

    if aligned.empty:
        return empty_result

    result: dict[str, float] = {"relative_angle_pair_count": int(len(aligned))}
    for axis_name, column in zip(["x", "y", "z"], ANGLE_COLUMNS):
        diff = aligned[f"{column}_thigh"] - aligned[f"{column}_shank"]
        result[f"relative_angle_{axis_name}_range_deg"] = round(float(diff.max() - diff.min()), 6)
    return result


def build_segment_summary(
    raw_df: pd.DataFrame,
    segments: list[TimelineSegment],
    features_df: pd.DataFrame,
) -> pd.DataFrame:
    """把双设备特征压成每个动作阶段一行的汇总表。

    汇总表主要给报告和前端概览使用。它不替代详细特征表，因为详细模型仍然需要
    区分大腿和小腿 IMU。
    """

    rows: list[dict[str, object]] = []
    for segment in segments:
        segment_features = features_df[
            (features_df["start_s"] == segment.start_s) & (features_df["end_s"] == segment.end_s)
        ]
        thigh_features = segment_features[segment_features["device_role"] == "大腿"]
        shank_features = segment_features[segment_features["device_role"] == "小腿"]
        relative_ranges = relative_angle_ranges(raw_df, segment)

        rows.append(
            {
                "start_s": segment.start_s,
                "end_s": segment.end_s,
                "duration_s": round(segment.end_s - segment.start_s, 6),
                "label": segment.label,
                "sample_count_total": int(segment_features["sample_count"].sum()),
                "acc_norm_max_g": round(float(segment_features["acc_norm_max_g"].max()), 6),
                "gyro_norm_max_dps": round(float(segment_features["gyro_norm_max_dps"].max()), 6),
                "thigh_angle_x_range_deg": (
                    round(float(thigh_features["angle_x_range_deg"].iloc[0]), 6)
                    if not thigh_features.empty
                    else 0.0
                ),
                "shank_angle_x_range_deg": (
                    round(float(shank_features["angle_x_range_deg"].iloc[0]), 6)
                    if not shank_features.empty
                    else 0.0
                ),
                **relative_ranges,
            }
        )
    return pd.DataFrame(rows)


def write_outputs(output_dir: Path, features_df: pd.DataFrame, summary_df: pd.DataFrame) -> tuple[Path, Path]:
    """写出特征表和汇总表。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    features_path = output_dir / "segment_features.csv"
    summary_path = output_dir / "segment_summary.csv"
    features_df.to_csv(features_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    return features_path, summary_path


def main() -> None:
    """命令行入口：读取数据、提取特征、写出结果。"""

    args = parse_args()
    raw_df = load_raw_data(Path(args.input))
    segments = load_timeline(Path(args.timeline))
    features_df = build_segment_features(raw_df, segments)
    summary_df = build_segment_summary(raw_df, segments, features_df)
    features_path, summary_path = write_outputs(Path(args.output_dir), features_df, summary_df)

    print("动作阶段特征提取完成：")
    print(f"- 特征明细：{features_path}")
    print(f"- 阶段汇总：{summary_path}")
    print(f"- 阶段数量：{len(segments)}")
    print(f"- 特征行数：{len(features_df)}")


if __name__ == "__main__":
    main()
