import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.feature_selection import RFE
from sklearn.model_selection import RandomizedSearchCV
from sklearn.utils import parallel_backend
import warnings
from matplotlib.colors import LinearSegmentedColormap, to_hex
warnings.filterwarnings('ignore')

# 读取数据
data = pd.read_csv('E://shujuji//.csv', encoding='utf-8-sig')

# 确保 'gender' 列为字符串类型
data['gender'] = data['gender'].astype(str)

# 使用 OneHotEncoder 对 'gender' 进行独热编码
encoder = OneHotEncoder(drop='first', sparse_output=False)  # 使用 sparse_output=False
gender_encoded = encoder.fit_transform(data[['gender']])

# 将独热编码后的结果转换为 DataFrame 并加入原数据
gender_encoded_df = pd.DataFrame(gender_encoded, columns=encoder.get_feature_names_out(['gender']))
data = pd.concat([data, gender_encoded_df], axis=1).drop('gender', axis=1)

# 提取目标变量
y = data['Target_variable']
X = data.drop('Target_variable', axis=1)
# 标准化数值型数据（除了 gender 和目标变量）
def standardize(df):
    scaler = StandardScaler()
    # 选择所有数值型特征
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    # 进行标准化，但排除 'gender' 和目标变量
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df

# 对特征进行标准化
X_scaled = standardize(X)

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# RFE 特征选择
rfe = RFE(estimator=RandomForestRegressor(), n_features_to_select=15)
X_train_rfe = rfe.fit_transform(X_train, y_train)
X_val_rfe = rfe.transform(X_val)  # 对验证集进行相同的 RFE 转换

# 初始化随机森林模型
rf = RandomForestRegressor(random_state=42)
rf.fit(X_train_rfe, y_train)

# 在训练集和验证集上进行预测
train_pred = rf.predict(X_train_rfe)
val_pred = rf.predict(X_val_rfe)

# 计算训练集和验证集的评估指标
train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
train_mae = mean_absolute_error(y_train, train_pred)
train_r2 = r2_score(y_train, train_pred)

val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
val_mae = mean_absolute_error(y_val, val_pred)
val_r2 = r2_score(y_val, val_pred)

# 输出评估指标
print(f"Training RMSE: {train_rmse}, MAE: {train_mae}, R²: {train_r2}")
print(f"Validation RMSE: {val_rmse}, MAE: {val_mae}, R²: {val_r2}")

# 超参数调优
param_dist = {
    'n_estimators': [100, 120, 140, 180],
    'max_depth': [5,6,7,8],
    'min_samples_split': [4,5,6,8],
    'min_samples_leaf': [3, 4, 5,8,9],
    'max_features': ['sqrt', 'log2', None],
    'bootstrap': [True]
}

random_search = RandomizedSearchCV(
    rf, param_distributions=param_dist, n_iter=500, cv=5,
    verbose=2, random_state=None, n_jobs=-1
)

# 并行计算
try:
    with parallel_backend('threading'):
        random_search.fit(X_train_rfe, y_train)
except Exception as e:
    import traceback
    print(f"An error occurred during fitting: {e}")
    traceback.print_exc()

# 输出超参数调优结果
if hasattr(random_search, 'best_params_'):
    print("最佳超参数:", random_search.best_params_)
else:
    print("RandomizedSearchCV fit was not successful.")

# 从best_rf中获取最佳的RandomForestRegressor模型
best_rf = random_search.best_estimator_

# 训练模型
best_rf.fit(X_train_rfe, y_train)

# 在训练集和验证集上进行预测
y_train_pred = best_rf.predict(X_train_rfe)
y_val_pred = best_rf.predict(X_val_rfe)

# 计算训练集和验证集的评估指标
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)
train_r2 = r2_score(y_train, y_train_pred)

val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
val_mae = mean_absolute_error(y_val, y_val_pred)
val_r2 = r2_score(y_val, y_val_pred)

# 计算标准估算误差（SEE）
train_residuals = y_train - y_train_pred
val_residuals = y_val - y_val_pred

n_train = len(y_train)
n_val = len(y_val)
p = X_train_rfe.shape[1]  # 使用的特征数

train_rss = np.sum(train_residuals ** 2)
val_rss = np.sum(val_residuals ** 2)

train_see = np.sqrt(train_rss / (n_train - p - 1))
val_see = np.sqrt(val_rss / (n_val - p - 1))

# 输出训练集和验证集的评估指标
print("训练集评估指标:")
print(f"RMSE: {train_rmse}")
print(f"MAE: {train_mae}")
print(f"R²: {train_r2}")
print(f"SEE: {train_see}")

print("\n验证集评估指标:")
print(f"RMSE: {val_rmse}")
print(f"MAE: {val_mae}")
print(f"R²: {val_r2}")
print(f"SEE: {val_see}")

import os
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgb
from matplotlib.font_manager import FontProperties

# 设置字体（中文：微软雅黑，英文/数字：Arial）
font_zh = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
font_en = FontProperties(fname='C:/Windows/Fonts/arial.ttf')
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
# 将 X_val_rfe 转换为 DataFrame，并恢复列名
X_val_rfe_df = pd.DataFrame(X_val_rfe, columns=X_train.columns[rfe.support_])

# 使用 TreeExplainer（适配 RandomForest 更高效）
explainer = shap.TreeExplainer(best_rf)
shap_values = explainer.shap_values(X_val_rfe_df)

# 分类模型处理（取正类）
if isinstance(shap_values, list):
    shap_values = shap_values[1]

# 获取前10重要特征
feature_importance = np.abs(shap_values).mean(axis=0)
sorted_idx = np.argsort(feature_importance)[::-1]
top_10_idx = sorted_idx[:10]
top_10_features = [X_val_rfe_df.columns[i] for i in top_10_idx]
top_10_importance = feature_importance[top_10_idx]

# 设置保存路径为桌面
desktop_path = "C:/Users/毛等等/Desktop"
os.makedirs(desktop_path, exist_ok=True)

# --- SHAP dot图 ---
shap.summary_plot(
    shap_values[:, top_10_idx],
    X_val_rfe_df.iloc[:, top_10_idx],
    feature_names=top_10_features,
    plot_type="dot",
    alpha=0.9,
    show=False
)
plt.title("Top 10 Features SHAP Summary", fontsize=16, pad=20, fontproperties=font_en)
plt.savefig(os.path.join(desktop_path, 'shap_summary_plot_top_10.png'),
           dpi=300, bbox_inches='tight')
plt.close()

# --- 极坐标柱状图 ---
fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={'polar': True})

# 设置角度和宽度
angles = np.linspace(0, 2 * np.pi, len(top_10_features), endpoint=False)
width = 2 * np.pi / len(top_10_features) * 0.5
bottom = 0.05  # 起点留空

# 定义渐变起止颜色
#start_color = "#303D66"
#end_color = "#FDDFDC"

# 红色系渐变
colors = ['#C93F38', '#CE524C', '#D46560', '#D97974', '#DF8C88',
          '#E49F9C', '#E9B2AF', '#EFC5C3', '#F4D9D7', '#FAECEB']
# 创建渐变色映射对象
#cmap = LinearSegmentedColormap.from_list("custom_gradient", [start_color, end_color])

# 生成 N 个渐变色
#n_colors = 10
#colors = [to_hex(cmap(i / (n_colors - 1))) for i in range(n_colors)]

# 虚线网格
ax.grid(False)
label_r = bottom + max(top_10_importance) + 0.4

# 画每个方向上的虚线
for angle in angles:
    ax.plot([angle, angle], [0, label_r + 0.1],
            color='lightgray', linestyle='--', linewidth=0.7, zorder=0)

# 绘制柱状图
bars = ax.bar(
    angles,
    top_10_importance,
    width=width,
    color=colors,
    edgecolor='white',
    linewidth=1,
    alpha=0.9,
    zorder=2,
    bottom=bottom
)

# 设置极坐标方向
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

# 去除默认标签
ax.set_xticks([])
ax.set_xticklabels([])
ax.set_yticklabels([])

# 自定义旋转标签（可微调）
custom_rotations = [0, -40, -70, -100, 30, 0, -30, -75, 70, 40]
for angle, label, rotation in zip(angles, top_10_features, custom_rotations):
    ax.text(
        angle,
        label_r,
        label,
        rotation=rotation,
        rotation_mode='anchor',
        ha='center',
        va='center',
        fontsize=16,
        fontweight='bold',
        fontproperties=font_zh,
        color='black'
    )

# 添加 SHAP 数值标签
for angle, value in zip(angles, top_10_importance):
    ax.text(
        angle,
        bottom + value * 0.7,
        f"{value:.3f}",
        ha='center',
        va='center',
        fontsize=10,
        fontweight='bold',
        fontproperties=font_en,
        color='black'
    )

target_feature = top_10_features[0]

for feature in top_10_features[:5]:
    shap.dependence_plot(
        ind=feature,
        shap_values=shap_values,
        features=X_val_rfe_df,
        interaction_index=None,
        show=False
    )

    ax = plt.gca()

    # 设置坐标轴标题字体大小
    ax.set_xlabel(feature, fontsize=16)  # 横轴变量名
    ax.set_ylabel("SHAP value", fontsize=16)  # 纵轴 SHAP值

    # 设置图标题字体大小
    plt.title(f"SHAP Dependence Plot - {feature}", fontsize=18, pad=15)

    plt.tight_layout()
    plt.show()
    plt.savefig(f"shap_dependence_{feature}_nointeraction.png", dpi=300)
    plt.close()

# 保存图像
plt.tight_layout()
plt.savefig(os.path.join(desktop_path, 'zhongyaoxing.png'),
            dpi=300, bbox_inches='tight')
plt.show()


