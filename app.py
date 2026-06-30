"""
Stata Meta-Analysis -> Python Translator
Streamlit 主程序（三栏布局 + 验证对照）
"""
import sys
import os
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.engine.rule_engine import translate_stata
from backend.sandbox.executor import execute_python_code
from backend.comparator.metrics import extract_metrics_from_output, MetaMetrics
from backend.comparator.differ import compare_metrics
from backend.data.examples import EXAMPLES

st.set_page_config(
    page_title="Stata Meta -> Python",
    page_icon="📊",
    layout="wide",
)

MODEL_OPTIONS = {"随机效应 (RE)": "RE", "固定效应 (FE)": "FE", "公共效应 (CE)": "CE"}
TAU2_OPTIONS = {
    "DerSimonian-Laird (DL)": "DL",
    "Restricted ML (REML)": "REML",
    "Maximum Likelihood (ML)": "ML",
    "Hedges": "Hedges",
    "Sidik-Jonkman (SJ)": "SJ",
    "Hunter-Schmidt (HS)": "HS",
    "Empirical Bayes (EB)": "EB",
}
MODE_OPTIONS = {"单条 (Single)": "single", "批量 (Batch)": "batch"}


@st.cache_data
def load_reference_datasets():
    """加载 stata_reference.json 中的参考数据集"""
    ref_path = Path(__file__).parent / "stata_reference.json"
    if not ref_path.exists():
        return {}
    data = json.loads(ref_path.read_text(encoding="utf-8"))
    return {ds["id"]: ds for ds in data.get("datasets", [])}


def reference_select_options():
    """构造参考数据集下拉选项"""
    refs = load_reference_datasets()
    return {"（选择参考数据集）": None, **{ds["name"]: ds_id for ds_id, ds in refs.items()}}


def example_select_options():
    """构造内置示例下拉选项"""
    return {"（选择内置示例）": None, **{ex["title"]: ex for ex in EXAMPLES}}


def build_backend_options(model_label, tau2_label, confidence_level, eform, mode_label):
    """将侧边栏选项映射为后端可识别的参数字典"""
    model_val = MODEL_OPTIONS[model_label]
    tau2_val = TAU2_OPTIONS[tau2_label]
    mode_val = MODE_OPTIONS[mode_label]

    if model_val == "RE":
        backend_model = tau2_val if tau2_val in ("REML", "ML") else "DL"
    elif model_val == "FE":
        backend_model = "FE"
    elif model_val == "CE":
        backend_model = "CE"
    else:
        backend_model = "DL"

    return {
        "model": backend_model,
        "tau2_estimator": tau2_val,
        "confidence_level": float(confidence_level),
        "eform": bool(eform),
        "translation_mode": mode_val,
    }


def run_translation(stata_code, options):
    """转译 Stata 代码并执行生成的 Python 代码"""
    result = translate_stata(stata_code, options=options)
    if not result.python_code or result.python_code.startswith("# Unable"):
        return result, None
    exec_result = execute_python_code(result.python_code)
    return result, exec_result


def display_generated_plot():
    """显示生成的森林图/漏斗图"""
    for plot_name in ["forest_plot.png", "funnel_plot.png"]:
        plot_path = Path(plot_name)
        if plot_path.exists():
            st.image(str(plot_path), use_container_width=True)


def build_validation_table(ref_dict, py_metrics):
    """根据参考值与 Python 输出构建对比表"""
    metric_map = {
        "pooled_effect": "Pooled Effect",
        "ci_lower": "CI Lower",
        "ci_upper": "CI Upper",
        "i_squared": "I² (%)",
        "q_statistic": "Q Statistic",
        "tau_squared": "τ²",
    }
    rows = []
    all_pass = True
    tolerance = 0.01

    for key, label in metric_map.items():
        if key not in ref_dict:
            continue
        ref_val = float(ref_dict[key])
        py_val = float(getattr(py_metrics, key, 0.0))
        abs_diff = abs(ref_val - py_val)
        rel_diff = abs_diff / max(abs(ref_val), 1e-12)
        passed = rel_diff <= tolerance
        if not passed:
            all_pass = False
        rows.append({
            "指标": label,
            "Stata 参考值": ref_val,
            "Python 输出值": py_val,
            "绝对差": round(abs_diff, 6),
            "相对差": f"{rel_diff:.2%}",
            "状态": "通过" if passed else "失败",
        })

    return pd.DataFrame(rows), all_pass


def main():
    st.title("Stata Meta -> Python 翻译器")
    st.caption("规则匹配优先 + LLM 兜底 | 支持 metan / metaprop / metareg / funnel / forest")

    with st.sidebar:
        st.header("⚙️ 转译选项")

        model_label = st.selectbox("模型", list(MODEL_OPTIONS.keys()), index=0)
        tau2_label = st.selectbox("τ² 估计量", list(TAU2_OPTIONS.keys()), index=0)
        confidence_level = st.slider("置信水平", min_value=50, max_value=99, value=95)
        eform = st.toggle("取指数 (eform)", value=False)
        mode_label = st.selectbox("转译模式", list(MODE_OPTIONS.keys()), index=0)

        st.divider()
        st.subheader("📁 文件上传")
        uploaded_file = st.file_uploader(
            "上传 Stata 脚本",
            type=["txt", "do", "stata", "ado"],
            accept_multiple_files=False,
        )

        st.divider()
        st.subheader("📚 内置示例")
        example_options = example_select_options()
        example_title = st.selectbox("选择示例", list(example_options.keys()), index=0)
        load_example = st.button("加载示例")

    if "stata_code" not in st.session_state:
        st.session_state["stata_code"] = ""

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_hash = hash(file_bytes)
        if st.session_state.get("last_upload_hash") != file_hash:
            try:
                st.session_state["stata_code"] = file_bytes.decode("utf-8")
                st.session_state["last_upload_hash"] = file_hash
            except Exception as e:
                st.sidebar.error(f"文件读取失败: {e}")

    if load_example:
        selected_example = example_options.get(example_title)
        if selected_example:
            st.session_state["stata_code"] = selected_example["stata_code"]
        else:
            st.sidebar.warning("请先选择一个示例")

    options = build_backend_options(model_label, tau2_label, confidence_level, eform, mode_label)

    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.markdown("### 📝 Stata · 脚本输入")
        stata_code = st.text_area(
            "在此输入 Stata meta 分析代码...",
            key="stata_code",
            height=450,
        )
        translate_clicked = st.button("🔄 转译 →", type="primary", use_container_width=True)

    if translate_clicked:
        if not stata_code.strip():
            st.warning("请输入 Stata 代码")
        else:
            with st.spinner("正在转译并执行..."):
                result, exec_result = run_translation(stata_code, options)
                st.session_state["last_result"] = result
                st.session_state["last_exec"] = exec_result

    with right_col:
        st.markdown("### 🐍 Python · 输出")

        result = st.session_state.get("last_result")
        exec_result = st.session_state.get("last_exec")

        if result is None:
            st.info("点击左侧“转译”按钮生成 Python 代码")
        else:
            st.code(result.python_code, language="python")
            st.download_button(
                label="📥 下载 .py",
                data=result.python_code,
                file_name="translated.py",
                mime="text/x-python",
            )

            with st.expander("📋 转译日志"):
                parsed = result.parsed
                log = {
                    "source": result.source,
                    "command": parsed.command,
                    "model": parsed.model,
                    "effect_measure": parsed.effect_measure,
                    "confidence_level": parsed.confidence_level,
                    "tau2_estimator": parsed.tau2_estimator,
                    "eform": parsed.eform,
                    "translation_mode": parsed.translation_mode,
                    "columns": parsed.column_names,
                    "subgroup_col": parsed.subgroup_col,
                }
                st.json(log)

            if exec_result is not None:
                if exec_result["success"]:
                    st.markdown("**执行输出**")
                    st.code(exec_result["stdout"], language="text")
                    display_generated_plot()
                else:
                    st.error("Python 代码执行失败")
                    st.code(exec_result.get("stderr", ""), language="text")

        st.markdown("### ✅ 验证对照")
        ref_options = reference_select_options()
        ref_name = st.selectbox("从 stata_reference.json 加载", list(ref_options.keys()), index=0)
        run_verify = st.button("▶️ 运行验证", use_container_width=True)

        if run_verify:
            selected_ref_id = ref_options.get(ref_name)
            if selected_ref_id is None:
                st.warning("请先选择一个参考数据集")
            else:
                ref_dataset = load_reference_datasets().get(selected_ref_id)
                if ref_dataset is None:
                    st.error("参考数据集不存在")
                else:
                    with st.spinner("正在运行验证..."):
                        ref_options = ref_dataset.get("options", {})
                        v_result, v_exec = run_translation(ref_dataset["stata_code"], ref_options)
                        if v_result.python_code.startswith("# Unable"):
                            st.error("参考数据集转译失败")
                        elif v_exec is None or not v_exec["success"]:
                            st.error("参考数据集执行失败")
                            if v_exec:
                                st.code(v_exec.get("stderr", ""), language="text")
                        else:
                            py_metrics = extract_metrics_from_output(v_exec["stdout"])
                            ref_metrics_dict = ref_dataset.get("reference", {})
                            df, all_pass = build_validation_table(ref_metrics_dict, py_metrics)
                            if all_pass:
                                st.success("✅ 验证通过：所有指标相对差 ≤ 1%")
                            else:
                                st.error("❌ 验证失败：部分指标超出容差")
                            st.dataframe(df, use_container_width=True)


if __name__ == "__main__":
    main()
