"""比对器 — 比较 Stata 模拟输出 vs Python 实测输出"""
from __future__ import annotations
from dataclasses import dataclass, field
from .metrics import MetaMetrics, extract_metrics_from_output
from ..config import DIFF_THRESHOLD


@dataclass
class ComparisonReport:
    """比对报告"""
    stata_metrics: MetaMetrics = field(default_factory=MetaMetrics)
    python_metrics: MetaMetrics = field(default_factory=MetaMetrics)
    differences: dict[str, float] = field(default_factory=dict)
    is_consistent: bool = False
    threshold: float = DIFF_THRESHOLD
    detail: str = ""


def compare_outputs(stata_output: str, python_output: str) -> ComparisonReport:
    """
    比对 Stata 模拟输出 与 Python 实测输出
    """
    stata_metrics = extract_metrics_from_output(stata_output)
    python_metrics = extract_metrics_from_output(python_output)

    return compare_metrics(stata_metrics, python_metrics)


def compare_metrics(stata_metrics: MetaMetrics, python_metrics: MetaMetrics) -> ComparisonReport:
    """直接比对两个 MetaMetrics 对象"""
    differences = {}
    is_consistent = True

    # 比对核心指标
    key_metrics = [
        ("pooled_effect", "Pooled Effect Size"),
        ("ci_lower", "CI Lower"),
        ("ci_upper", "CI Upper"),
        ("p_value", "p-value"),
        ("i_squared", "I²"),
        ("q_statistic", "Q Statistic"),
        ("tau_squared", "τ²"),
    ]

    for attr, label in key_metrics:
        sv = getattr(stata_metrics, attr, 0) or 0
        pv = getattr(python_metrics, attr, 0) or 0

        if sv == 0 and pv == 0:
            diff = 0.0
        elif abs(sv) < 1e-10:
            diff = 1.0 if abs(pv) > 1e-10 else 0.0
        else:
            diff = abs(sv - pv) / max(abs(sv), 1e-10)

        differences[label] = round(diff, 6)

        if diff > DIFF_THRESHOLD:
            is_consistent = False

    # 比对亚组结果
    s_sg = stata_metrics.subgroup_results
    p_sg = python_metrics.subgroup_results
    if s_sg or p_sg:
        max_sg = max(len(s_sg), len(p_sg))
        for i in range(max_sg):
            s_name = s_sg[i]["name"] if i < len(s_sg) else f"missing_{i}"
            p_name = p_sg[i]["name"] if i < len(p_sg) else f"missing_{i}"
            sg_label = f"Subgroup {s_name} ES"
            sv = s_sg[i]["pooled_effect"] if i < len(s_sg) else 0
            pv = p_sg[i]["pooled_effect"] if i < len(p_sg) else 0
            if abs(sv) < 1e-10:
                diff = 1.0 if abs(pv) > 1e-10 else 0.0
            else:
                diff = abs(sv - pv) / max(abs(sv), 1e-10)
            differences[sg_label] = round(diff, 6)
            if diff > DIFF_THRESHOLD:
                is_consistent = False

    # 生成细节描述
    detail_parts = []
    for label, diff in differences.items():
        status = "✓" if diff <= DIFF_THRESHOLD else "✗"
        detail_parts.append(f"  {status} {label}: {diff:.4%}")

    report = ComparisonReport(
        stata_metrics=stata_metrics,
        python_metrics=python_metrics,
        differences=differences,
        is_consistent=is_consistent,
        detail="\n".join(detail_parts),
    )

    return report


def get_consistency_score(report: ComparisonReport) -> float:
    """计算一致性评分 0-100"""
    if not report.differences:
        return 100.0
    avg_diff = sum(report.differences.values()) / len(report.differences)
    return max(0, 100 * (1 - avg_diff))