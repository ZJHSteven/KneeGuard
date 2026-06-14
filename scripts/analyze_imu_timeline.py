#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
这个脚本用于分析 KneeGuard 项目的双 IMU 原始导出文本，并生成：

1. 设备身份的首轮推断结果（哪个更像大腿，哪个更像小腿）；
2. 敲击 marker 候选事件；
3. 宏观动作阶段；
4. 结合用户口述整理后的“候选时间轴”表；
5. 一份 JSON 摘要，便于后续建模或继续二次处理。

设计原则说明：

- 这里的目标不是“绝对真值重建”，而是“尽量从原始数据里找出高置信度结构”。
- 当前数据只有 1 次录制，而且用户已经明确说明动作次数、静止时长、部分动作顺序存在记忆误差，
  所以脚本输出会刻意保留“置信度”和“待复核说明”，避免把不确定段伪装成精确标签。
- 后续如果有视频或第二次采集数据，这个脚本的时间轴候选结果可以继续修正。
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


RAW_FILE = "20260614224658.txt"
OUTPUT_DIR = Path("docs") / "v2" / "analysis_outputs"


@dataclass
class MarkerCluster:
    """表示一次敲击或单侧突发事件的聚类结果。"""

    device_id: str
    start_s: float
    end_s: float
    sample_count: int
    max_gyro: float
    note: str


@dataclass
class TimelineSegment:
    """
    表示一个最终写入时间轴表的候选区段。

    confidence 用于区分：
    - high：有明显信号依据，且与用户口述较一致；
    - medium：信号结构明确，但动作细分仍有一定不确定性；
    - low：只能作为提示，建议结合视频或二次采集复核。
    """

    start_s: float
    end_s: float
    label: str
    confidence: str
    basis: str
    notes: str


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""

    parser = argparse.ArgumentParser(description="分析双 IMU 时间轴并输出候选结果。")
    parser.add_argument(
        "--input",
        default=RAW_FILE,
        help="原始导出文本路径，默认为 20260614224658.txt。",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="分析输出目录。",
    )
    return parser.parse_args()


def load_raw_table(path: Path) -> pd.DataFrame:
    """
    读取原始双 IMU 导出文本，并补齐常用分析列。

    这里优先保留每一行原始记录，因为后续：
    - 需要按设备拆开；
    - 需要看原始时间戳；
    - 需要同时计算加速度模长、角速度模长等派生特征。
    """

    df = pd.read_csv(path, sep="\t")
    df["时间"] = pd.to_datetime(df["时间"])

    # 加速度模长偏离 1g 的程度，常用于看冲击或突发敲击。
    df["acc_norm"] = np.sqrt(
        df["加速度X(g)"] ** 2 + df["加速度Y(g)"] ** 2 + df["加速度Z(g)"] ** 2
    )
    df["acc_delta"] = (df["acc_norm"] - 1.0).abs()

    # 三轴角速度模长，常用于看动作段和敲击 marker。
    df["gyro_norm"] = np.sqrt(
        df["角速度X(°/s)"] ** 2 + df["角速度Y(°/s)"] ** 2 + df["角速度Z(°/s)"] ** 2
    )

    start_time = df["时间"].min()
    df["t"] = (df["时间"] - start_time).dt.total_seconds()
    return df


def build_resampled_table(df: pd.DataFrame, devices: list[str]) -> pd.DataFrame:
    """
    把两个设备重采样到统一的 100 ms 时间网格上，方便做双侧对比。

    说明：
    - 原始文本虽然已经差不多同步，但两个设备的采样时间戳仍是交错的；
    - 如果不对齐到统一时间网格，就很难稳定比较“某一时刻是谁在剧烈运动”；
    - 100 ms 对当前约 10 Hz 的数据已经足够细，同时不会制造过多插值噪声。
    """

    time_index = pd.date_range(
        df["时间"].min().floor("100ms"),
        df["时间"].max().ceil("100ms"),
        freq="100ms",
    )
    aligned = pd.DataFrame(index=time_index)

    for i, device_id in enumerate(devices, start=1):
        short = f"D{i}"
        device_df = (
            df[df["设备名称"] == device_id]
            .copy()
            .sort_values("时间")
            .set_index("时间")
        )

        # 这里只重采样和插值最关键的特征，不额外膨胀表结构。
        sampled = (
            device_df[["acc_delta", "gyro_norm"]]
            .resample("100ms")
            .mean()
            .reindex(time_index)
            .interpolate(limit_direction="both")
        )

        aligned[f"{short}_acc_delta"] = sampled["acc_delta"]
        aligned[f"{short}_gyro_norm"] = sampled["gyro_norm"]

    aligned["t"] = (aligned.index - df["时间"].min()).total_seconds()

    # 综合活动分数：
    # - 角速度模长主导“动作”；
    # - 加速度偏离量用于增强“敲击 / 冲击 / 落地”可见度。
    aligned["score"] = (
        aligned[[f"D{i}_gyro_norm" for i in range(1, len(devices) + 1)]].sum(axis=1)
        + 40
        * aligned[[f"D{i}_acc_delta" for i in range(1, len(devices) + 1)]].sum(axis=1)
    )

    # 再做一个小窗口平滑，避免单个采样点噪声把区段切碎。
    aligned["score_smooth"] = aligned["score"].rolling(7, center=True, min_periods=1).mean()
    return aligned


def cluster_times(times: list[float], max_gap_s: float) -> list[list[float]]:
    """把若干时间点按最大间隔进行聚类。"""

    if not times:
        return []

    clusters: list[list[float]] = [[times[0]]]
    for t in times[1:]:
        if t - clusters[-1][-1] <= max_gap_s:
            clusters[-1].append(t)
        else:
            clusters.append([t])
    return clusters


def detect_unilateral_markers(aligned: pd.DataFrame, devices: list[str]) -> list[MarkerCluster]:
    """
    识别“单侧强突发”事件。

    这类事件非常像用户口述里的“敲击某一侧 IMU 作为 marker”：
    - 被敲击侧：瞬时角速度极高；
    - 未被敲击侧：基本保持平静。

    阈值不是医学标准，只是针对这份数据的工程阈值：
    - 本设备 > 90 deg/s；
    - 另一设备 < 25 deg/s。
    """

    results: list[MarkerCluster] = []

    for i, device_id in enumerate(devices, start=1):
        self_col = f"D{i}_gyro_norm"
        other_index = 1 if i == 2 else 2
        other_col = f"D{other_index}_gyro_norm"

        mask = (aligned[self_col] > 90) & (aligned[other_col] < 25)
        candidate_times = aligned.loc[mask, "t"].tolist()
        clusters = cluster_times(candidate_times, max_gap_s=0.8)

        for cluster in clusters:
            cluster_df = aligned[(aligned["t"] >= cluster[0]) & (aligned["t"] <= cluster[-1])]
            results.append(
                MarkerCluster(
                    device_id=device_id,
                    start_s=round(cluster[0], 3),
                    end_s=round(cluster[-1], 3),
                    sample_count=len(cluster),
                    max_gyro=round(float(cluster_df[self_col].max()), 3),
                    note="单侧强突发，疑似敲击 marker",
                )
            )

    results.sort(key=lambda item: item.start_s)
    return results


def infer_roles_from_markers(markers: list[MarkerCluster], devices: list[str]) -> dict[str, Any]:
    """
    用后半程“单侧 marker 主要落在哪个设备上”来推断大腿/小腿身份。

    推断逻辑来自这份数据的实际结构：
    - 用户口述里，后半段有多次“只敲大腿再换动作”；
    - 数据里后半程单侧强 marker 明显更集中在同一个设备；
    - 因此我们把“后半程单侧 marker 更密集的那一侧”推断为大腿 IMU。

    这个结论是“高置信候选”，但仍保留说明，不把它说成百分之百真值。
    """

    late_markers = [m for m in markers if m.start_s >= 200]
    counts = {device_id: 0 for device_id in devices}
    for marker in late_markers:
        counts[marker.device_id] += 1

    thigh_device = max(counts, key=counts.get)
    shank_device = next(device for device in devices if device != thigh_device)

    return {
        "thigh_device": thigh_device,
        "shank_device": shank_device,
        "late_unilateral_marker_counts": counts,
        "reason": (
            "后半程只在同一设备上反复出现单侧强 marker，"
            "与“后半段多次敲大腿后切换动作”的口述更一致，"
            "因此将该设备优先标记为大腿侧。"
        ),
    }


def detect_macro_segments(aligned: pd.DataFrame) -> list[dict[str, Any]]:
    """
    识别宏观动作段。

    这里不尝试一步到位分出“第几次深蹲”，只先识别“明显处于动作状态的长区段”。
    后续再结合 marker 和用户口述做人工语义标注，会稳得多。
    """

    mask = (aligned["score_smooth"] > 28).to_numpy().copy()

    # 把较短的静止空洞补上，避免连续一组动作被切碎。
    max_gap_samples = 80  # 8 秒
    i = 0
    while i < len(mask):
        if not mask[i]:
            j = i
            while j < len(mask) and not mask[j]:
                j += 1
            gap = j - i
            if i > 0 and j < len(mask) and mask[i - 1] and mask[j] and gap <= max_gap_samples:
                mask[i:j] = True
            i = j
        else:
            i += 1

    segments: list[dict[str, Any]] = []
    in_seg = False
    seg_start = 0

    for idx, active in enumerate(mask):
        if active and not in_seg:
            in_seg = True
            seg_start = idx
        elif not active and in_seg:
            seg_end = idx - 1
            duration_s = (seg_end - seg_start + 1) / 10.0
            if duration_s >= 2.0:
                segment_df = aligned.iloc[seg_start : seg_end + 1]
                segments.append(
                    {
                        "start_s": round(float(segment_df["t"].iloc[0]), 3),
                        "end_s": round(float(segment_df["t"].iloc[-1]), 3),
                        "duration_s": round(duration_s, 3),
                        "score_mean": round(float(segment_df["score_smooth"].mean()), 3),
                        "score_max": round(float(segment_df["score_smooth"].max()), 3),
                    }
                )
            in_seg = False

    if in_seg:
        segment_df = aligned.iloc[seg_start:]
        duration_s = len(segment_df) / 10.0
        if duration_s >= 2.0:
            segments.append(
                {
                    "start_s": round(float(segment_df["t"].iloc[0]), 3),
                    "end_s": round(float(segment_df["t"].iloc[-1]), 3),
                    "duration_s": round(duration_s, 3),
                    "score_mean": round(float(segment_df["score_smooth"].mean()), 3),
                    "score_max": round(float(segment_df["score_smooth"].max()), 3),
                }
            )

    return segments


def build_curated_timeline(role_info: dict[str, Any]) -> list[TimelineSegment]:
    """
    构建人工整理后的候选时间轴。

    为什么这里要“人工整理”而不是完全自动：
    - 用户已经给了比较详细的动作顺序；
    - 纯自动分段能看到结构，但并不能自动理解“这是标准深蹲还是屈膝不足深蹲”；
    - 当前数据只有 1 次，适合把“信号结构 + 用户回忆”合并成一张高可读的候选表。

    这些时间点不是凭空写死，而是来自前面的信号观察：
    - 8.6 s 左右：第一组明显单侧 marker；
    - 10.7~11.2 s 左右：另一设备的起始 marker 候选；
    - 14~31.5 s：可稳定数出约 5 次慢速校准屈伸；
    - 61~126.7 s：第一组长动作段；
    - 163~217.4 s：第二组长动作段；
    - 244.4~272.4 s：第三组快节奏动作段；
    - 315~336.9 s：楼梯相关中等节奏动作段；
    - 349~363 s、396~413.4 s：两个高冲击短动作段；
    - 420 s 以后：更像结束处理或摘设备伪迹。
    """

    thigh_label = f"大腿候选设备：{role_info['thigh_device']}"
    shank_label = f"小腿候选设备：{role_info['shank_device']}"

    return [
        TimelineSegment(
            start_s=0.0,
            end_s=5.9,
            label="初始静止站立",
            confidence="high",
            basis="双侧综合活动分数极低，符合开始录制后先站定的描述。",
            notes=f"{thigh_label}；{shank_label}。",
        ),
        TimelineSegment(
            start_s=8.65,
            end_s=8.86,
            label="大腿侧敲击 marker 候选",
            confidence="high",
            basis="仅大腿候选设备出现极强单侧突发，另一侧保持平静。",
            notes="与“先敲大腿做识别”的口述高度一致，且像 2 次紧邻敲击被采样到。",
        ),
        TimelineSegment(
            start_s=10.75,
            end_s=11.20,
            label="小腿侧起始 marker 候选",
            confidence="medium",
            basis="另一设备在该时段出现明显短突发，但分离度不如前一个 marker 干净。",
            notes="更像小腿侧 2~3 次轻敲的合并表现，精确敲击次数需视频复核。",
        ),
        TimelineSegment(
            start_s=14.0,
            end_s=31.5,
            label="慢速校准屈伸（约 5 次）",
            confidence="high",
            basis="相对姿态代理曲线可数出约 5 个慢速周期，且节奏明显慢于后续正式动作。",
            notes="适合作为后续零位 / 功能校准片段。",
        ),
        TimelineSegment(
            start_s=32.0,
            end_s=60.9,
            label="静止等待 / 过渡休息",
            confidence="high",
            basis="综合活动分数长时间较低，说明该段没有明显正式动作。",
            notes="与“校准后又静止十几秒到二十几秒”的口述一致。",
        ),
        TimelineSegment(
            start_s=61.0,
            end_s=126.7,
            label="第一组正式动作：标准深蹲候选（约 10 次）",
            confidence="high",
            basis="这是第一段长时间、节律中等、冲击不算最高的重复动作段。",
            notes="结合动作顺序，优先对应“标准深蹲约 10 次”。",
        ),
        TimelineSegment(
            start_s=126.8,
            end_s=162.9,
            label="长休息 1",
            confidence="high",
            basis="第一组长动作后出现明显低活动窗口。",
            notes="与“标准深蹲后有一段较长休息”的口述一致。",
        ),
        TimelineSegment(
            start_s=163.0,
            end_s=217.4,
            label="第二组正式动作：屈膝不足深蹲候选（约 10 次）",
            confidence="high",
            basis="第二段长时间重复动作结构明显，节律略紧凑，但整体冲击仍低于快速组。",
            notes="按时间顺序优先对应“屈膝不足深蹲约 10 次”。",
        ),
        TimelineSegment(
            start_s=217.5,
            end_s=235.4,
            label="长休息 2",
            confidence="high",
            basis="第二组后再次出现较长低活动窗口。",
            notes="这是快速组前的准备阶段。",
        ),
        TimelineSegment(
            start_s=236.7,
            end_s=236.8,
            label="快速组前的大腿侧 marker 候选",
            confidence="medium",
            basis="仅大腿候选设备出现一次很强的单侧短突发。",
            notes="可能对应用户回忆里“换动作前 1~3 次敲击”的其中一段。",
        ),
        TimelineSegment(
            start_s=244.4,
            end_s=272.4,
            label="第三组正式动作：快速深蹲候选（约 10 次）",
            confidence="high",
            basis="该段重复节律最快、峰值角速度与加速度都显著高于前两组。",
            notes="相对姿态代理曲线可数出约 10 个快速周期，和“快速深蹲 10 次”高度一致。",
        ),
        TimelineSegment(
            start_s=277.0,
            end_s=277.1,
            label="快速组后切换 marker 候选",
            confidence="high",
            basis="后半程又一次典型单侧强 marker，而且仍集中在大腿候选设备上。",
            notes="根据用户后续确认，这个 marker 更可能对应“快速深蹲结束后切到内扣深蹲/后续阶段”的切换点，而不一定直接就是走路起点。",
        ),
        TimelineSegment(
            start_s=281.0,
            end_s=311.8,
            label="内扣深蹲 + 走路前后过渡候选混合段",
            confidence="medium",
            basis="根据用户确认，内扣深蹲一定发生在走路和楼梯前；而这段正好位于快速深蹲之后、楼梯前 marker 之前，因此应优先从这里寻找内扣深蹲与过渡动作。",
            notes="当前只能确定“内扣深蹲不应再被放到楼梯中间”。这段里内扣深蹲与后续走路尚未仅凭 IMU 完全拆开，需要下一轮再细分。",
        ),
        TimelineSegment(
            start_s=312.6,
            end_s=312.9,
            label="走路结束 / 进入楼梯阶段的 marker 候选",
            confidence="high",
            basis="又一次很干净的单侧强 marker。",
            notes="与“走到楼梯口、站住、再敲击，然后开始楼梯动作”的叙述高度一致。",
        ),
        TimelineSegment(
            start_s=315.0,
            end_s=336.9,
            label="走路到楼梯口 / 楼梯口就位候选段",
            confidence="medium",
            basis="该段位于楼梯前 marker 之后，但强度仍明显低于最终高冲击楼梯段；结合用户新确认顺序，更稳妥的解释是楼梯前后的走路、站停或楼梯入口就位过程。",
            notes="此前这里被误标成“柔和下台阶”，现在降级为过渡候选段，避免把楼梯动作提前。",
        ),
        TimelineSegment(
            start_s=337.0,
            end_s=346.3,
            label="楼梯前短暂停顿 / 再次准备",
            confidence="medium",
            basis="强度回落，但仍位于最终两个楼梯相关动作前。",
            notes="可理解为在楼梯附近做再次调整或短暂停顿。",
        ),
        TimelineSegment(
            start_s=346.4,
            end_s=346.5,
            label="柔和下台阶前 marker 候选",
            confidence="medium",
            basis="再次出现单侧大峰值，位置上正好适合作为进入正式楼梯测试的切换点。",
            notes="按用户新确认顺序，这个 marker 之后优先对应柔和下台阶，而不是内扣。",
        ),
        TimelineSegment(
            start_s=349.0,
            end_s=363.0,
            label="柔和下台阶候选",
            confidence="medium",
            basis="用户已明确内扣深蹲不可能出现在楼梯中间，因此这段不再解释为内扣；它位于楼梯前 marker 之后、最终高冲击楼梯段之前，更适合作为柔和下台阶主候选。",
            notes="强度明显高于走路过渡段，但仍低于最终高冲击楼梯段；这一点也支持把它放在柔和下台阶位置。",
        ),
        TimelineSegment(
            start_s=364.0,
            end_s=392.9,
            label="楼梯动作间过渡 / 重新就位候选",
            confidence="medium",
            basis="柔和下台阶之后到最终高冲击下台阶之前，确实存在较长低活动窗口，但根据用户确认，这里不应被解释为结束或无关伪迹。",
            notes="更合理的解释是楼梯动作之间的停顿、重走位置或再次准备，而不是动作结束。",
        ),
        TimelineSegment(
            start_s=393.2,
            end_s=393.3,
            label="最终高冲击段前的大腿侧 marker 候选",
            confidence="medium",
            basis="再次出现单侧大峰值，符合“换动作前敲大腿”的模式。",
            notes="后续如果补视频，这个点应优先作为最终楼梯错误动作的起点对齐点。",
        ),
        TimelineSegment(
            start_s=396.0,
            end_s=428.2,
            label="高冲击下台阶候选（含结束前最后一段）",
            confidence="medium",
            basis="用户已明确否认“收尾搬动伪迹”解释，因此这里按一整段最终高冲击楼梯动作处理更符合已知真值顺序。",
            notes="该段内部强度并不完全均匀，后半程峰值更高；后续可以再细分成前半段与后半段，但当前不再把 `414.8 s` 以后排除出主时间轴。",
        ),
    ]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """把字典列表写成 CSV。"""

    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """脚本主入口。"""

    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_table(input_path)
    devices = sorted(raw_df["设备名称"].unique().tolist())

    if len(devices) != 2:
        raise ValueError(f"当前脚本预期恰好有 2 个设备，实际检测到 {len(devices)} 个。")

    aligned_df = build_resampled_table(raw_df, devices)
    markers = detect_unilateral_markers(aligned_df, devices)
    role_info = infer_roles_from_markers(markers, devices)
    macro_segments = detect_macro_segments(aligned_df)
    curated_timeline = build_curated_timeline(role_info)

    summary = {
        "input_file": str(input_path),
        "device_ids": devices,
        "recording_start": raw_df["时间"].min().isoformat(),
        "recording_end": raw_df["时间"].max().isoformat(),
        "duration_s": round(float(raw_df["t"].max()), 3),
        "row_count": int(len(raw_df)),
        "samples_per_device": {
            device_id: int((raw_df["设备名称"] == device_id).sum()) for device_id in devices
        },
        "role_inference": role_info,
        "marker_clusters": [marker.__dict__ for marker in markers],
        "macro_segments": macro_segments,
        "curated_timeline": [segment.__dict__ for segment in curated_timeline],
    }

    # 1. JSON 摘要：适合程序继续读取。
    summary_path = output_dir / "timeline_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 2. 候选时间轴表：适合直接打开查看。
    timeline_csv_rows = [segment.__dict__ for segment in curated_timeline]
    write_csv(output_dir / "timeline_candidates.csv", timeline_csv_rows)

    # 3. 宏观动作段表：便于回看自动分段效果。
    write_csv(output_dir / "macro_segments.csv", macro_segments)

    # 4. marker 表：后续如果要拿视频对齐，这张表很有价值。
    write_csv(output_dir / "marker_clusters.csv", [marker.__dict__ for marker in markers])

    print("分析完成。输出文件：")
    print(f"- {summary_path}")
    print(f"- {output_dir / 'timeline_candidates.csv'}")
    print(f"- {output_dir / 'macro_segments.csv'}")
    print(f"- {output_dir / 'marker_clusters.csv'}")
    print()
    print("设备角色首轮推断：")
    print(f"- 大腿候选：{role_info['thigh_device']}")
    print(f"- 小腿候选：{role_info['shank_device']}")
    print("- 依据：后半程单侧 marker 更集中在大腿候选设备上。")


if __name__ == "__main__":
    main()
