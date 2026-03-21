# -*- coding: utf-8 -*-
"""
Created on Mon Mar 16 21:33:31 2026

@author: 54756
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Mar 11 19:28:52 2026

@author: 54756
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
from sklearn.ensemble import RandomForestRegressor
import shap
from statsmodels.nonparametric.smoothers_lowess import lowess

# ==============================
# 全局绘图风格
# ==============================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.grid'] = False

# ==============================
# 1. 参数设置
# ==============================
FILE_PATH = "归因数据最终一张表yearly.xlsx"
SHEET_NAME = "Sheet1"

# 目标变量前缀：
# "TPC" = 总磷浓度
# "TPF" = 总磷负荷
TARGET_PREFIX = "TPC"

# 是否纳入 Dam 变量
USE_DAM = True

# ==============================
# 2. 读取数据
# ==============================
df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)
df = df.dropna().copy()

# ==============================
# 3. 字段映射
# 把 yearly Excel 的字段名映射为统一特征名
# ==============================
feature_name_map = {
    'T': 'Temperature',
    'P': 'Precipitation',
    'NDVI': 'NDVI',
    'PS': 'PS',
    'NPS': 'NPS',
    'Cropland': 'LU cropland',
    'Forest': 'LU forest',
    'Grass': 'LU grass',
    'Water': 'LU water',
    'Urban': 'LU impervious',
    'Barren': 'LU barren',
    'Dam': 'DC'
}

# ==============================
# 4. 特征类别分组
# ==============================
group_config = {
    "Anthropogenic factors": ['PS', 'NPS', 'Urban', 'Dam', 'Cropland'],
    "Natural factors": ['NDVI', 'Forest', 'Grass', 'Water', 'Barren'],
    "Climatic factors": ['T', 'P']
}

feature_to_group = {
    f: g for g, feats in group_config.items() for f in feats
}

colors_map = {
    "Anthropogenic factors": "#eaaeab",    # 红
    "Natural factors": "#9a83b8",   # 黄
    "Climatic factors": "#87b3ce"   # 青
}


group_order = ['Anthropogenic factors', 'Natural factors', 'Climatic factors']

# 用于稳定列顺序
ordered_features = []
for g in group_order:
    ordered_features.extend(group_config[g])

# ==============================
# 5. 颜色辅助函数
# ==============================
def lighten_color(color, amount=0.25):
    c = np.array(mcolors.to_rgb(color))
    white = np.array([1, 1, 1])
    return tuple(c + (white - c) * amount)

# ==============================
# 6. 构造每个流域的数据
# ==============================
def prepare_data(region):
    """
    region: upstream / midstream / downstream
    """
    region_suffix = region
    feature_data = {}

    for std_name in ordered_features:
        if std_name == 'Dam':
            continue
        if std_name not in feature_name_map:
            continue

        raw_prefix = feature_name_map[std_name]
        col = f"{raw_prefix}_{region_suffix}"

        if col in df.columns:
            feature_data[std_name] = df[col].values

    # Dam 仅在 midstream 中存在，作为 DC
    if USE_DAM and region == 'midstream' and 'Dam_midstream' in df.columns:
        feature_data['Dam'] = df['Dam_midstream'].values

    X = pd.DataFrame(feature_data)

    target_col = f"{TARGET_PREFIX}_{region_suffix}"
    if target_col not in df.columns:
        raise ValueError(f"目标变量 {target_col} 不存在，请检查 TARGET_PREFIX 或列名。")

    y = df[target_col].copy()

    return X, y

# ==============================
# 7. LOWESS 曲线函数
# ==============================
def make_feature_curve(x_feature, shap_feature, bar_width, y_center, height=0.34, frac=0.35):
    sort_idx = np.argsort(x_feature)
    shap_sorted = shap_feature[sort_idx]
    rank_x = np.linspace(0, 1, len(shap_sorted))

    smoothed = lowess(shap_sorted, rank_x, frac=frac, return_sorted=False)

    s_min, s_max = smoothed.min(), smoothed.max()
    if np.isclose(s_max - s_min, 0):
        y_curve = np.full_like(smoothed, y_center, dtype=float)
    else:
        y_curve = y_center + ((smoothed - s_min) / (s_max - s_min) - 0.5) * height

    x_curve = np.linspace(0, bar_width, len(smoothed))
    return x_curve, y_curve

# ==============================
# 8. 单层甜甜圈图函数（无内环）
# ==============================
def plot_single_donut(
    ax,
    df_sorted,
    category_map,
    colors_map,
    startangle=110
):
    """
    单层甜甜圈：
    - 每个扇区 = 一个变量
    - 标签 = 变量名
    - 百分比 = 该变量 SHAP 占比
    - 颜色 = 所属组配色（同组统一颜色，可改为浅色）
    """

    sizes = df_sorted['Mean(|SHAP value|)'].values
    labels = df_sorted['Feature'].tolist()
    pct = df_sorted['Percentage'].values
    groups = df_sorted['Group'].tolist()

    # 颜色：按组配色
    wedge_colors = [colors_map[g] for g in groups]

    ax.set_aspect('equal')
    ax.grid(False)

    wedges, _ = ax.pie(
        sizes,
        radius=1.0,
        colors=wedge_colors,
        startangle=startangle,
        counterclock=False,
        labels=None,
        wedgeprops=dict(width=0.42, edgecolor='white', linewidth=1.0)
    )

    # 中间留白
    center_circle = plt.Circle((0, 0), 0.58, fc='white', ec='white')
    ax.add_artist(center_circle)

    # 写变量名
    for wedge, label in zip(wedges, labels):
        theta = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
        r = 0.79
        x = r * np.cos(theta)
        y = r * np.sin(theta)

        ax.text(
            x, y, label,
            ha='center', va='center',
            fontsize=8,
            color='black'
        )

    # 写百分比（放在环外）
    for wedge, p in zip(wedges, pct):
        theta = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
        r = 1.12
        x = r * np.cos(theta)
        y = r * np.sin(theta)

        ax.text(
            x, y, f"{p:.0f}%",
            ha='center', va='center',
            fontsize=9,
            color='black'
        )

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

# ==============================
# 9. 主绘图函数
# ==============================
def plot_shap_summary_wechat_style(
    X_df,
    shap_values_matrix,
    category_map,
    colors_map,
    title="",
    save_path=None,
    dpi=600,
    lowess_frac=0.35
):
    if isinstance(shap_values_matrix, list):
        shap_values_matrix = shap_values_matrix[0]

    mean_abs_shap = np.abs(shap_values_matrix).mean(axis=0)
    percentage = mean_abs_shap / mean_abs_shap.sum() * 100

    df_shap = pd.DataFrame({
        'Feature': X_df.columns,
        'Mean(|SHAP value|)': mean_abs_shap,
        'Percentage': percentage
    })

    df_shap['Group'] = df_shap['Feature'].map(category_map).fillna('Anthropogenic factors')

    df_sorted = df_shap.sort_values('Mean(|SHAP value|)', ascending=False).reset_index(drop=True)

    features_sorted = df_sorted['Feature'].tolist()
    values_sorted = df_sorted['Mean(|SHAP value|)'].values
    groups_sorted = df_sorted['Group'].tolist()
    colors_sorted = [colors_map[g] for g in groups_sorted]

    X_sorted = X_df[features_sorted].copy()
    feature_index_map = {f: i for i, f in enumerate(X_df.columns)}
    shap_sorted_matrix = np.column_stack([
        shap_values_matrix[:, feature_index_map[f]] for f in features_sorted
    ])

    group_sum = df_sorted.groupby('Group')['Mean(|SHAP value|)'].sum()
    group_sum = group_sum.reindex(group_order).fillna(0)
    group_pct = group_sum / group_sum.sum() * 100

    fig = plt.figure(figsize=(8, 5), facecolor="white")

    # 左侧条形图
    ax = fig.add_axes([0.08, 0.10, 0.38, 0.82], facecolor="white")

    y_pos = np.arange(len(features_sorted))

    ax.barh(
        y_pos,
        values_sorted,
        color=colors_sorted,
        edgecolor='none',
        height=0.68,
        zorder=1
    )

    for i, feat in enumerate(features_sorted):
        x_feature = X_sorted[feat].values
        shap_feature = shap_sorted_matrix[:, i]
        bar_width = values_sorted[i]

        x_curve, y_curve = make_feature_curve(
            x_feature=x_feature,
            shap_feature=shap_feature,
            bar_width=bar_width,
            y_center=y_pos[i],
            height=0.36,
            frac=lowess_frac
        )

        ax.plot(
            x_curve,
            y_curve,
            color="#444444",
            linewidth=1.35,
            zorder=3
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(features_sorted, fontsize=10)
    ax.invert_yaxis()

    x_max = max(values_sorted) * 1.15 if len(values_sorted) > 0 else 1
    ax.set_xlim(0, x_max)
    ax.set_xlabel("Mean |SHAP value|", fontsize=12)

    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)

    ax.tick_params(axis='x', labelsize=10, width=1.1)
    ax.tick_params(axis='y', labelsize=10, width=1.1)
    ax.grid(False)

    if title:
        ax.text(
            0.00, 1.02, title,
            transform=ax.transAxes,
            fontsize=15,
            fontweight='bold',
            ha='left',
            va='bottom'
        )

    # 右上单层甜甜圈图
    donut_ax = fig.add_axes([0.34, 0.24, 0.70, 0.70], facecolor="white")
    donut_ax.grid(False)

    plot_single_donut(
        ax=donut_ax,
        df_sorted=df_sorted,
        category_map=category_map,
        colors_map=colors_map,
        startangle=320
    )

    # 右下图例
    leg_ax = fig.add_axes([0.54, 0.1, 0.30, 0.18], facecolor="#EDEDED")
    leg_ax.axis('off')

    legend_order = group_order
    y0 = 0.78
    dy = 0.28

    for i, g in enumerate(legend_order):
        y = y0 - i * dy
        leg_ax.add_patch(Rectangle(
            (0.00, y - 0.07), 0.20, 0.13,
            facecolor=colors_map[g], edgecolor='none'
        ))
        leg_ax.text(0.24, y, g, va='center', ha='left', fontsize=12)
        leg_ax.text(1.16, y, f"{group_pct[g]:.0f}%", va='center', ha='right', fontsize=12)

    if save_path is not None:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())

    plt.show()

# ==============================
# 10. 循环建模并绘图
# ==============================
regions = [
    ('upstream', 'Upstream'),
    ('midstream', 'Midstream'),
    ('downstream', 'Downstream')
]

for region, title in regions:
    X, y = prepare_data(region)

    print(f"\n{title}")
    print("Features used:", list(X.columns))
    print("Target:", f"{TARGET_PREFIX}_{region}")

    rf = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
    rf.fit(X, y)

    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X)

    plot_shap_summary_wechat_style(
        X_df=X,
        shap_values_matrix=shap_values,
        category_map=feature_to_group,
        colors_map=colors_map,
        # title=f"{title} ({TARGET_PREFIX})",
        save_path=f"{title}_{TARGET_PREFIX}.png",
        dpi=600,
        lowess_frac=0.35
    )
