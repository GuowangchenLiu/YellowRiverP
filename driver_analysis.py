import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
import shap

# 1. 读取数据
df = pd.read_excel("归因数据最终一张表.xlsx", sheet_name="Sheet1")
df = df.dropna()

# 2. 定义特征列表（共11个影响因子）
base_features = [
    'temperature', 'precipitation', 'NDVI',
    'PS', 'NPS', 'DC',
    'cropland', 'forest', 'grass', 'water', 'urban'
]

# 3. 准备三个流域的数据
def prepare_data(region):
    features = [f"{f}_{region}" for f in base_features]
    target = f"TP_{region}"
    X = df[features]
    y = df[target]
    X.columns = base_features  # 统一特征名称
    return X, y

# 初始化存储结果的字典
rf_results = {'up': {}, 'mid': {}, 'down': {}}
shap_results = {'up': {}, 'mid': {}, 'down': {}}

# 处理三个流域
for region, key in zip(['upstream', 'midstream', 'downstream'], ['up', 'mid', 'down']):
    # 准备数据
    X, y = prepare_data(region)
    
    # 训练随机森林
    rf = RandomForestRegressor(n_estimators=1000, random_state=42)
    rf.fit(X, y)
    
    # 存储特征重要性
    rf_results[key]['importances'] = rf.feature_importances_
    rf_results[key]['features'] = base_features
    
    # 计算SHAP值
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X)
    shap_results[key]['values'] = shap_values
    shap_results[key]['features'] = base_features

# 4. 可视化
plt.figure(figsize=(20, 24))

# ----------------------------------
# 第一部分：随机森林特征重要性
# ----------------------------------
for i, (key, title) in enumerate(zip(['up', 'mid', 'down'], 
                                   ['Upstream', 'Midstream', 'Downstream']), 1):
    plt.subplot(3, 2, 2*i-1)
    
    # 获取数据
    importances = rf_results[key]['importances']
    features = rf_results[key]['features']
    
    # 排序
    idx = np.argsort(importances)
    features_sorted = [features[i] for i in idx]
    importances_sorted = importances[idx]
    
    # 绘制水平条形图
    plt.barh(range(len(features)), importances_sorted, color='skyblue')
    plt.yticks(range(len(features)), features_sorted)
    plt.title(f'{title} - RF Feature Importance')
    plt.xlabel('Importance Score')
    plt.grid(axis='x', linestyle='--')

# ----------------------------------
# 第二部分：SHAP贡献值
# ----------------------------------
for i, (key, title) in enumerate(zip(['up', 'mid', 'down'], 
                                   ['Upstream', 'Midstream', 'Downstream']), 1):
    plt.subplot(3, 2, 2*i)
    
    # 获取数据
    shap_values = shap_results[key]['values']
    features = shap_results[key]['features']
    
    # 计算绝对值均值
    # mean_abs_shap = np.abs(shap_values).mean(axis=0)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    # 排序
    idx = np.argsort(mean_abs_shap)
    features_sorted = [features[i] for i in idx]
    shap_sorted = mean_abs_shap[idx]
    
    # 绘制水平条形图
    plt.barh(range(len(features)), shap_sorted, color='salmon')
    plt.yticks(range(len(features)), features_sorted)
    plt.title(f'{title} - SHAP Contribution')
    plt.xlabel('Mean |SHAP value|')
    plt.grid(axis='x', linestyle='--')

plt.tight_layout()
plt.show()
