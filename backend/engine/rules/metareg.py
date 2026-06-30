"""
metareg 命令 — Meta 回归
Stata: metareg es se, wsse(se) [covariates]
"""
METAREG_RULES = {
    "command": "metareg",
    "python_package": "statsmodels",
    "option_map": {
        "wsse": "se_var",
        "mm": "method_moments",
        "reml": "REML",
        "ml": "ML",
        "eb": "empirical_bayes",
    },
    "code_template": '''# -*- coding: utf-8 -*-
"""Auto-generated from Stata metareg — meta-regression"""
import numpy as np
import statsmodels.api as sm

# 数据 ====
{data_block}

es = np.array([{es_values}])
se = np.array([{se_values}])
X = np.column_stack([np.ones(len(es)), {covariate_arrays}])  # 截距 + 协变量

# 加权最小二乘（WLS）用逆方差为权重 ====
wls_model = sm.WLS(es, X, weights=1.0/(se**2))
results = wls_model.fit()

# REML 估计 tau² 的简化方法 ====
residuals = results.resid
Q = np.sum((residuals / se) ** 2)
df_resid = len(es) - X.shape[1]
tau2 = max(0, (Q - df_resid) / (np.sum(1.0/se**2) - np.trace(X.T @ np.diag(1.0/se**2) @ X) / np.sum(1.0/se**2)))

# 调整权重（加 tau²）并重新拟合 ====
w_adj = 1.0 / (se**2 + tau2)
wls_model_adj = sm.WLS(es, X, weights=w_adj)
results_adj = wls_model_adj.fit()

print(results_adj.summary())
print(f"\\nEstimated tau-squared: {tau2:.{dp}f}")
print(f"I-squared (residual): {max(0, (Q - df_resid) / Q * 100) if Q > 0 else 0:.1f}%")
''',
}