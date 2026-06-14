#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KneeGuard 第一版规则风险评估模型。

这个脚本读取 `data/processed/segment_summary.csv`，为每个动作阶段输出：

1. 风险分数：0 到 100，分数越高代表膝关节风险越高。
2. 风险等级：低风险 / 中风险 / 高风险 / 非评估段。
3. 风险原因：说明分数主要来自哪些特征。
4. 纠正建议：把算法结果转换成用户能理解的动作指导。

设计取舍：
- 当前样本只有一段人工标注数据，所以第一版先采用规则模型。
- 规则模型重点是可解释、可复现、能写进报告。
- 后续机器学习模型会以这个输出表作为基线对照，而不是替代所有解释逻辑。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


SUMMARY_FILE = Path("data") / "processed" / "segment_summary.csv"
OUTPUT_FILE = Path("data") / "processed" / "risk_assessment.csv"

NON_EVALUATED_KEYWORDS = ["静止", "敲击", "准备", "过渡", "校准", "尾段"]


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""

    parser = argparse.ArgumentParser(description="生成动作阶段风险评估表。")
    parser.add_argument("--input", default=str(SUMMARY_FILE), help="阶段汇总特征表路径。")
    parser.add_argument("--output", default=str(OUTPUT_FILE), help="风险评估输出 CSV 路径。")
    return parser.parse_args()


def load_summary(path: Path) -> pd.DataFrame:
    """读取阶段汇总特征表，并检查第一版规则模型需要的列。"""

    if not path.exists():
        raise FileNotFoundError(f"找不到阶段汇总特征表：{path}")

    df = pd.read_csv(path)
    required_columns = {
        "start_s",
        "end_s",
        "duration_s",
        "label",
        "acc_norm_max_g",
        "gyro_norm_max_dps",
        "thigh_angle_x_range_deg",
        "shank_angle_x_range_deg",
        "relative_angle_x_range_deg",
        "relative_angle_y_range_deg",
        "relative_angle_z_range_deg",
    }
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise ValueError(f"阶段汇总表缺少必要列：{missing_columns}")
    return df


def risk_level(score: int, evaluated: bool) -> str:
    """把 0 到 100 的风险分数转换成中文风险等级。"""

    if not evaluated:
        return "非评估段"
    if score >= 70:
        return "高风险"
    if score >= 40:
        return "中风险"
    return "低风险"


def is_non_evaluated(label: str) -> bool:
    """判断当前阶段是否属于标记、静止或过渡段。"""

    return any(keyword in label for keyword in NON_EVALUATED_KEYWORDS)


def reference_value(df: pd.DataFrame, label: str, column: str, fallback: float) -> float:
    """从指定标签中取参考特征值；如果标签不存在，就使用兜底值。

    当前第一版规则模型会把标准深蹲和柔和下台阶作为两个重要参考：
    - 标准深蹲用于比较屈膝幅度和深蹲速度。
    - 柔和下台阶用于比较高冲击下台阶的冲击峰值。
    """

    matched = df[df["label"] == label]
    if matched.empty:
        return fallback
    value = float(matched[column].iloc[0])
    return value if value > 0 else fallback


def assess_row(row: pd.Series, references: dict[str, float]) -> dict[str, object]:
    """评估单个动作阶段的风险。

    输入是一行阶段汇总特征；输出是适合直接写入 CSV 和报告表格的风险结果。
    第一版规则故意保持透明，每一个加分项都要能解释给评委和用户听。
    """

    label = str(row["label"])
    if is_non_evaluated(label):
        return {
            "risk_score": 0,
            "risk_level": risk_level(0, evaluated=False),
            "risk_reason": "该阶段为静止、敲击、校准或过渡段，不作为膝关节动作风险评估对象。",
            "suggestion": "用于定位动作边界或校准，不输出纠正建议。",
        }

    score = 20
    reasons: list[str] = []
    suggestions: list[str] = []

    acc_peak = float(row["acc_norm_max_g"])
    gyro_peak = float(row["gyro_norm_max_dps"])
    thigh_range = float(row["thigh_angle_x_range_deg"])
    relative_y_range = float(row["relative_angle_y_range_deg"])
    relative_z_range = float(row["relative_angle_z_range_deg"])

    standard_thigh_range = references["standard_thigh_range"]
    standard_gyro_peak = references["standard_gyro_peak"]
    soft_stair_acc_peak = references["soft_stair_acc_peak"]

    if "标准深蹲" in label:
        reasons.append("该阶段作为标准深蹲参考动作，屈伸幅度和冲击峰值用于后续对照。")
        suggestions.append("保持膝盖朝向脚尖，继续维持当前节奏。")

    if "屈膝不足" in label:
        score += 35
        if thigh_range < standard_thigh_range * 0.85:
            score += 15
            reasons.append(
                f"大腿角度变化范围 {thigh_range:.2f}°，低于标准深蹲参考值 {standard_thigh_range:.2f}° 的 85%。"
            )
        else:
            reasons.append("该阶段被标注为屈膝不足，需要重点关注膝关节缓冲深度。")
        suggestions.append("下蹲时增加髋膝屈曲幅度，避免用较浅屈膝承受负荷。")

    if "快速深蹲" in label:
        score += 30
        if gyro_peak > standard_gyro_peak * 1.5:
            score += 15
            reasons.append(
                f"角速度峰值 {gyro_peak:.2f}°/s，明显高于标准深蹲参考值 {standard_gyro_peak:.2f}°/s。"
            )
        else:
            reasons.append("该阶段属于快速深蹲，动作速度本身会提高控制难度。")
        suggestions.append("降低下蹲和起身速度，优先保证动作轨迹稳定。")

    if "内扣" in label:
        score += 45
        if relative_y_range > 12 or relative_z_range > 8:
            score += 10
            reasons.append(
                f"相对姿态横向变化较明显，Y 轴范围 {relative_y_range:.2f}°，Z 轴范围 {relative_z_range:.2f}°。"
            )
        else:
            reasons.append("该阶段被标注为内扣深蹲，属于典型膝关节高风险动作。")
        suggestions.append("下蹲时保持膝盖对准第二脚趾方向，避免膝盖向内夹。")

    if "走路" in label:
        score += 10
        reasons.append("走路阶段作为日常过渡动作，当前主要用于区分运动场景。")
        suggestions.append("保持步态平稳，后续可加入更多步态周期样本做稳定性分析。")

    if "柔和下台阶" in label or "楼梯口就位与柔和下台阶" in label:
        score += 25
        reasons.append("下台阶阶段膝关节承受制动负荷，即使柔和落脚也需要关注冲击。")
        suggestions.append("下台阶时主动屈膝缓冲，避免膝关节锁死。")

    if "高冲击下台阶" in label:
        score += 45
        if acc_peak > soft_stair_acc_peak * 2.0:
            score += 20
            reasons.append(
                f"加速度峰值 {acc_peak:.2f}g，超过柔和下台阶参考峰值 {soft_stair_acc_peak:.2f}g 的 2 倍。"
            )
        else:
            reasons.append("该阶段属于高冲击下台阶，落地冲击风险较高。")
        suggestions.append("降低落脚速度，增加踝膝髋联合缓冲，避免硬着陆。")

    if acc_peak >= 3.0 and "高冲击下台阶" not in label:
        score += 10
        reasons.append(f"该阶段加速度峰值达到 {acc_peak:.2f}g，存在额外冲击峰。")

    score = max(0, min(100, int(score)))
    if not reasons:
        reasons.append("该阶段未触发明显高风险规则，作为低风险动作处理。")
    if not suggestions:
        suggestions.append("继续保持稳定动作，后续结合更多样本复核。")

    return {
        "risk_score": score,
        "risk_level": risk_level(score, evaluated=True),
        "risk_reason": "；".join(reasons),
        "suggestion": "；".join(suggestions),
    }


def build_risk_assessment(summary_df: pd.DataFrame) -> pd.DataFrame:
    """为阶段汇总表追加规则风险评估结果。"""

    references = {
        "standard_thigh_range": reference_value(summary_df, "标准深蹲", "thigh_angle_x_range_deg", 45.0),
        "standard_gyro_peak": reference_value(summary_df, "标准深蹲", "gyro_norm_max_dps", 140.0),
        "soft_stair_acc_peak": reference_value(summary_df, "柔和下台阶后半段", "acc_norm_max_g", 2.0),
    }

    rows: list[dict[str, object]] = []
    for _, row in summary_df.iterrows():
        assessment = assess_row(row, references)
        rows.append({**row.to_dict(), **assessment})

    return pd.DataFrame(rows)


def write_output(path: Path, assessment_df: pd.DataFrame) -> None:
    """写出风险评估 CSV。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    assessment_df.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    """命令行入口。"""

    args = parse_args()
    summary_df = load_summary(Path(args.input))
    assessment_df = build_risk_assessment(summary_df)
    output_path = Path(args.output)
    write_output(output_path, assessment_df)

    evaluated_df = assessment_df[assessment_df["risk_level"] != "非评估段"]
    print("规则风险评估完成：")
    print(f"- 输出文件：{output_path}")
    print(f"- 总阶段数：{len(assessment_df)}")
    print(f"- 评估动作阶段数：{len(evaluated_df)}")
    print(f"- 高风险阶段数：{int((evaluated_df['risk_level'] == '高风险').sum())}")


if __name__ == "__main__":
    main()
