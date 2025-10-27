import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 读取数据
df = pd.read_excel(r'D:\research\postdoc\paper\YellowRiverP\data\黄河2006-2022\YR_raw_data.xlsx')

# 构造时间列
df = df.rename(columns={'年': 'year', '月': 'month'})
df['day'] = 1
df['date'] = pd.to_datetime(df[['year', 'month', 'day']])

# 定义上中下游站点
upstream = ['新城桥', '中卫下河沿', '下海勃湾', '画匠营子']
midstream = ['万家寨水库', '小浪底水库']
downstream = ['泺口', '利津水文站']

# 计算上中下游总磷均值
df['upstream_TP'] = df[upstream].mean(axis=1)
df['midstream_TP'] = df[midstream].mean(axis=1)
df['downstream_TP'] = df[downstream].mean(axis=1)

# 构造长格式数据用于绘图
df_long = pd.melt(
    df,
    id_vars=['year'],
    value_vars=['upstream_TP', 'midstream_TP', 'downstream_TP'],
    var_name='Region',
    value_name='TP'
)

# 重命名区域标签更友好
df_long['Region'] = df_long['Region'].replace({
    'upstream_TP': 'Up',
    'midstream_TP': 'Mid',
    'downstream_TP': 'Down'
})

# 设置绘图风格
plt.figure(figsize=(20, 8))
plt.rcParams.update({'font.size': 22, 'font.family': 'Arial'})

sns.boxplot(data=df_long, x='year', y='TP', hue='Region',
            palette={'Up': '#6690b9', 'Mid': '#78c9b1', 'Down': '#d27185'},
            showfliers=False)

# Remove the top and right borders
ax = plt.gca()
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)

# 图形美化
plt.ylim(0, 0.2)
plt.xlabel('', fontsize=14)
plt.ylabel('TPC (mg/L)', fontsize=22)
plt.legend(frameon=False, loc="upper right")
plt.xticks(rotation=0)
plt.grid(False)
plt.tight_layout()
plt.show()
plt.savefig('./long-term_TPC_changes.png', dpi=600)


import pandas as pd
import matplotlib.pyplot as plt
import ruptures as rpt  # Library for change point detection


# Calculate the annual mean for upstream, midstream, and downstream TP
annual_avg_TP = df.groupby('year')[['upstream_TP', 'midstream_TP', 'downstream_TP']].mean().reset_index()

# Display the result
print(annual_avg_TP)



# Extract TP values for each region
upstream_TP = annual_avg_TP['upstream_TP'].values
midstream_TP = annual_avg_TP['midstream_TP'].values
downstream_TP = annual_avg_TP['downstream_TP'].values
years = annual_avg_TP['year'].values



# Set up change point detection model
model = "l2"  # Using least squares cost function (can be changed to other models like "rbf", "l1", etc.)

# Initialize the Pelt algorithm for change point detection
upstream_cpd = rpt.Pelt(model=model).fit(upstream_TP)
midstream_cpd = rpt.Pelt(model=model).fit(midstream_TP)
downstream_cpd = rpt.Pelt(model=model).fit(downstream_TP)

# Detect change points (you can set a "min_size" parameter to control how many changes to find)
upstream_change_points = upstream_cpd.predict(pen=0.0001)  # 'pen' adjusts the penalty for adding change points
midstream_change_points = midstream_cpd.predict(pen=0.0001)
downstream_change_points = downstream_cpd.predict(pen=0.0001)

# Print out the detected change points for each region
print("Upstream TP Change Points (Year):")
for cp in upstream_change_points:
    print(f"Year: {years[cp-1]}")  # Display the year of the change point

print("\nMidstream TP Change Points (Year):")
for cp in midstream_change_points:
    print(f"Year: {years[cp-1]}")  # Display the year of the change point

print("\nDownstream TP Change Points (Year):")
for cp in downstream_change_points:
    print(f"Year: {years[cp-1]}")  # Display the year of the change point

# ==== 年度时间序列：WJZ / XLD / Others ====

# 1) 取列并构造“Others”（上+下游其余站点的均值，不含万家寨/小浪底）
WJZ_col = '万家寨水库'
XLD_col = '小浪底水库'
others_cols = upstream + downstream  # 来自你前面的列表定义

# 逐月记录上构造一列 Others（行均值）
df['WJZ'] = df[WJZ_col]
df['XLD'] = df[XLD_col]




# ==== 年度箱线图：WJZ / XLD / Others ====

# 构造长表
df_long2 = pd.melt(
    df,
    id_vars=['year'],
    value_vars=['WJZ', 'XLD'],
    var_name='Station',
    value_name='TP'
)

# 标签替换更友好
df_long2['Station'] = df_long2['Station'].replace({
    'WJZ': 'WJZ-TPC',
    'XLD': 'XLD-TPC',
})

# 绘图
plt.figure(figsize=(20, 8))
plt.rcParams.update({'font.size': 22, 'font.family': 'Arial'})

sns.boxplot(
    data=df_long2,
    x='year',
    y='TP',
    hue='Station',
    palette={'WJZ-TPC': '#b588b5', 'XLD-TPC': '#eab375'},
    showfliers=False  # 不显示离群点
)

# 美化
ax = plt.gca()
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)

plt.ylim(0, 0.2)
plt.xlabel('', fontsize=14)
plt.ylabel('TPC (mg/L)', fontsize=22)
plt.legend(frameon=False, loc="upper right")
plt.xticks(rotation=0)
plt.grid(False)
plt.tight_layout()
plt.show()


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ==== 读取年均流量数据 ====
flow_path = r'D:\research\postdoc\paper\YellowRiverP\data\黄河2006-2022\WX_annual_flow_2014-2022.xlsx'
flow_df = pd.read_excel(flow_path)

# 兼容列名
rename_map = {}
for c in flow_df.columns:
    c_str = str(c)
    if c_str in ['Year', 'year', '年份']:
        rename_map[c] = 'year'
    elif c_str in ['WJZ', '万家寨', '万家寨水库', 'Wanjiazhai']:
        rename_map[c] = 'flow_WJZ'
    elif c_str in ['XLD', '小浪底', '小浪底水库', 'Xiaolangdi']:
        rename_map[c] = 'flow_XLD'
flow_df = flow_df.rename(columns=rename_map)
flow_df = flow_df[['year', 'flow_WJZ', 'flow_XLD']].drop_duplicates()

# 与箱线图年份对齐
years_box = np.sort(df_long2['year'].unique())
flow_df = flow_df[flow_df['year'].isin(years_box)].sort_values('year')

# ==== 绘制图形 ====
fig, ax1 = plt.subplots(figsize=(20, 8))
plt.rcParams.update({'font.size': 22, 'font.family': 'Arial'})

# 左轴：箱线图 (TP)
sns.boxplot(
    data=df_long2,
    x='year',
    y='TP',
    hue='Station',
    palette={'WJZ-TPC': '#b588b5', 'XLD-TPC': '#eab375'},
    showfliers=False,
    ax=ax1
)

# 美化左轴
ax1.set_ylim(0, 0.3)
ax1.set_xlabel('', fontsize=14)
ax1.set_ylabel('TPC (mg/L)', fontsize=22)
ax1.spines['right'].set_visible(True)
ax1.spines['top'].set_visible(True)
ax1.grid(False)
plt.xticks(rotation=0)

# 右轴：流量柱状图 (倒置)
ax2 = ax1.twinx()
tick_positions = ax1.get_xticks()
tick_labels = [int(t.get_text()) for t in ax1.get_xticklabels()]
pos_map = dict(zip(tick_labels, tick_positions))
x_pos = np.array([pos_map[y] for y in flow_df['year']])

bar_w = 0.35
bars_wjz = ax2.bar(x_pos - bar_w/2, flow_df['flow_WJZ'],
                   width=bar_w, color='#b588b5', alpha=0.30, label='WJZ-Q')
bars_xld = ax2.bar(x_pos + bar_w/2, flow_df['flow_XLD'],
                   width=bar_w, color='#eab375', alpha=0.30, label='WJZ-Q')

# 倒置右轴
ax2.invert_yaxis()
ax2.set_ylabel('Q (m³/s)', fontsize=22)
ax2.set_ylim(4000, 0)
# 合并图例
handles1, labels1 = ax1.get_legend_handles_labels()
ax1.legend(handles1 + [bars_wjz, bars_xld],
           labels1 + ['WJZ-Q', 'XLD-Q'],
           frameon=False, loc='center right')

plt.tight_layout()
plt.show()



from scipy.stats import linregress

# ==== Step 1: 对齐数据 ====
annual_tp_station = (
    df.groupby('year')[['WJZ', 'XLD']]
      .mean()
      .reset_index()
)

years_fit = list(range(2014, 2023))
fit_df = (flow_df[flow_df['year'].isin(years_fit)]
          .merge(annual_tp_station, on='year', how='inner')
          .sort_values('year')
         )

from scipy.stats import linregress

# ==== WJZ ====
plt.figure(figsize=(6, 6))
plt.rcParams.update({'font.size': 22, 'font.family': 'Arial'})

data_wjz = fit_df[['flow_WJZ', 'WJZ']].dropna()
sns.regplot(
    x='flow_WJZ', y='WJZ', data=data_wjz,
    ci=95, scatter_kws={'s':70, 'alpha':0.85, 'label':'WJZ'},
    line_kws={'lw':2.5}, color='#b588b5'
)
slope_w, intercept_w, r_w, p_w, _ = linregress(data_wjz['flow_WJZ'], data_wjz['WJZ'])
r2_w = r_w**2
txt_w = f"R²={r2_w:.3f}, p<0.0001"
plt.text(0.03, 0.97, txt_w, transform=plt.gca().transAxes, va='top',
         fontsize=24, color='#b588b5',
         bbox=dict(facecolor='white', alpha=0.75, edgecolor='none'))

plt.xlabel('Q (m³/s)')
plt.ylabel('TPC (mg/L)')
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.legend(frameon=False, loc='best')
plt.tight_layout()
plt.show()


# ==== XLD ====
plt.figure(figsize=(6, 6))
plt.rcParams.update({'font.size': 22, 'font.family': 'Arial'})

data_xld = fit_df[['flow_XLD', 'XLD']].dropna()
sns.regplot(
    x='flow_XLD', y='XLD', data=data_xld,
    ci=95, scatter_kws={'s':70, 'alpha':0.85, 'label':'XLD'},
    line_kws={'lw':2.5}, color='#eab375'
)
slope_x, intercept_x, r_x, p_x, _ = linregress(data_xld['flow_XLD'], data_xld['XLD'])
r2_x = r_x**2
txt_x = f"R²={r2_x:.3f}, p={p_x:.3g}"
plt.text(0.03, 0.97, txt_x, transform=plt.gca().transAxes, va='top',
         fontsize=24, color='#eab375',
         bbox=dict(facecolor='white', alpha=0.75, edgecolor='none'))

plt.xlabel('Q (m³/s)')
plt.ylabel('TPC (mg/L)')
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.legend(frameon=False, loc='best')
plt.tight_layout()
plt.show()
