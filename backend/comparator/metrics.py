"""Meta 分析指标提取器"""
from __future__ import annotations
import re
from dataclasses import dataclass, field


@dataclass
class MetaMetrics:
    """一次 Meta 分析的核心指标"""
    pooled_effect: float = 0.0
    ci_lower: float = 0.0
    ci_upper: float = 0.0
    p_value: float = 0.0
    z_score: float = 0.0
    i_squared: float = 0.0
    q_statistic: float = 0.0
    q_p_value: float = 0.0
    tau_squared: float = 0.0
    study_weights: list[float] = field(default_factory=list)
    study_effects: list[float] = field(default_factory=list)
    model: str = "DL"
    egger_t: float = 0.0
    egger_p: float = 0.0
    covariates: str = ""
    subgroup_results: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "pooled_effect": self.pooled_effect,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "p_value": self.p_value,
            "z_score": self.z_score,
            "i_squared": self.i_squared,
            "q_statistic": self.q_statistic,
            "q_p_value": self.q_p_value,
            "tau_squared": self.tau_squared,
            "model": self.model,
            "egger_t": self.egger_t,
            "egger_p": self.egger_p,
            "subgroup_results": self.subgroup_results,
        }


def extract_metrics_from_output(stdout: str) -> MetaMetrics:
    """从 Python 执行输出中提取 Meta 分析指标"""
    metrics = MetaMetrics()

    # Pooled Effect Size — 优先匹配 Overall 部分的 Pooled Effect Size
    m = re.search(r'Overall.*?Pooled\s+Effect\s+Size\s*[:=]\s*([\-\d.]+)', stdout, re.DOTALL)
    if not m:
        m = re.search(r'Pooled\s+(?:Effect\s+Size|Proportion|ES)\s*[:=]\s*([\-\d.]+)', stdout)
    if m:
        metrics.pooled_effect = float(m.group(1))

    # 95% CI — 优先匹配 Overall 部分
    m = re.search(r'Overall.*?95%\s*CI\s*[:=]\s*\[([\-\d.]+),\s*([\-\d.]+)\]', stdout, re.DOTALL)
    if not m:
        m = re.search(r'95%\s*CI\s*[:=]\s*\[([\-\d.]+),\s*([\-\d.]+)\]', stdout)
    if m:
        metrics.ci_lower = float(m.group(1))
        metrics.ci_upper = float(m.group(2))

    # p-value
    m = re.search(r'p\s*[:=]\s*([\-\d.e]+)', stdout)
    if m:
        metrics.p_value = float(m.group(1))
    # p for Q
    m = re.search(r'p\s*=\s*([\-\d.e]+)\s*$', stdout, re.MULTILINE)
    if m and "Q" in stdout:
        # 找 Q 的 p 值
        for line in stdout.split("\n"):
            if "Q" in line and "p" in line:
                pm = re.search(r'p\s*[:=]\s*([\-\d.e]+)', line)
                if pm:
                    metrics.q_p_value = float(pm.group(1))
                    break

    # z-score
    m = re.search(r'z\s*[:=]\s*([\-\d.]+)', stdout)
    if m:
        metrics.z_score = float(m.group(1))

    # I-squared
    m = re.search(r'I[- ]?squared\s*[:=]\s*([\d.]+)\s*%', stdout)
    if m:
        metrics.i_squared = float(m.group(1))

    # Q statistic
    m = re.search(r'Q\s*[:=]\s*([\d.]+)', stdout)
    if m:
        metrics.q_statistic = float(m.group(1))

    # tau-squared
    m = re.search(r'tau[- ]?squared\s*[:=]\s*([\-\d.e]+)', stdout)
    if m:
        metrics.tau_squared = float(m.group(1))

    # Egger's test
    m = re.search(r"Egger.*?t\s*[:=]\s*([\-\d.]+)", stdout)
    if m:
        metrics.egger_t = float(m.group(1))
    m = re.search(r"Egger.*?p\s*[:=]\s*([\-\d.e]+)", stdout)
    if m:
        metrics.egger_p = float(m.group(1))

    # Model
    if "Fixed-effects" in stdout or "FE" in stdout:
        metrics.model = "FE"
    elif "REML" in stdout:
        metrics.model = "REML"
    elif "ML" in stdout:
        metrics.model = "ML"

    # Study Weights
    wm = re.search(r'Study\s+Weights\s*[:=]\s*\[([^\]]+)\]', stdout)
    if wm:
        try:
            metrics.study_weights = [float(x.strip()) for x in wm.group(1).split()]
        except ValueError:
            pass

    # Study Effects
    em = re.search(r'Study\s+Effects\s*[:=]\s*\[([^\]]+)\]', stdout)
    if em:
        try:
            metrics.study_effects = [float(x.strip()) for x in em.group(1).split()]
        except ValueError:
            pass

    # 亚组结果提取
    subgroup_pattern = r'--- Subgroup:\s*(.+?)\s*---\s*' \
                       r'.*?Pooled ES:\s*([\-\d.]+).*?' \
                       r'95% CI:\s*\[([\-\d.]+),\s*([\-\d.]+)\]' \
                       r'.*?I-squared\s*=\s*([\d.]+)%' \
                       r'.*?Q\s*=\s*([\d.]+).*?p\s*=\s*([\-\d.e]+)'
    for m in re.finditer(subgroup_pattern, stdout, re.DOTALL):
        metrics.subgroup_results.append({
            "name": m.group(1).strip(),
            "pooled_effect": float(m.group(2)),
            "ci_lower": float(m.group(3)),
            "ci_upper": float(m.group(4)),
            "i_squared": float(m.group(5)),
            "q_statistic": float(m.group(6)),
            "q_p_value": float(m.group(7)),
        })

    return metrics