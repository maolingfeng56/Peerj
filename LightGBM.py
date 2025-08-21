import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.utils import parallel_backend
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import lightgbm as lgb
from scipy.stats import uniform, randint
import joblib
from sklearn.feature_selection import RFE
import shap
import os
# 加载数据
hts = pd.read_csv("E:/shujuji/.csv",encoding='utf-8')
hts.dropna(inplace=True)

# 特征和目标变量分离
X = hts.drop(columns=["Target_variable"])
y = hts["Target_variable"]

# 确保性别列为字符串类型
X['gender'] = X['gender'].astype(str)

# 使用 OneHotEncoder 对分类特征进行编码
categorical_columns = ['gender']
encoder = OneHotEncoder(drop='first', sparse_output=False)

# 使用 ColumnTransformer 对数据进行转换
preprocessor = ColumnTransformer(
    transformers=[('cat', encoder, categorical_columns)],
    remainder='passthrough'  # 其余特征保持原样
)

# 创建处理流水线
pipeline = Pipeline(steps=[('preprocessor', preprocessor)])

# 先对数据进行编码
X_encoded = pipeline.fit_transform(X)

# 获取编码后的列名
encoded_column_names = pipeline.named_steps['preprocessor'].transformers_[0][1].get_feature_names_out(categorical_columns)

# 创建一个包含所有列名的新的 DataFrame
X_encoded = pd.DataFrame(X_encoded, columns=list(encoded_column_names) + list(X.drop(columns=categorical_columns).columns))

# 数据划分
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

# 标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 转换为 DataFrame
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

# LightGBM 模型参数
params = {'verbosity': -1, 'n_estimators': 300, 'learning_rate': 0.04, 'num_leaves': 40, 'max_depth': 6}
LGB = lgb.LGBMRegressor(**params)
LGB.fit(X_train_scaled, y_train)

# 使用 RFE 进行特征选择
rfe = RFE(estimator=LGB, n_features_to_select=15)  # 选择前15个重要特征
X_train_rfe = rfe.fit_transform(X_train_scaled, y_train)
X_test_rfe = rfe.transform(X_test_scaled)
selected_features = X_train.columns[rfe.support_]
print("Selected Features: ", selected_features)

# 训练集和验证集的评估
LGB.fit(X_train_rfe, y_train)
y_train_pred = LGB.predict(X_train_rfe)
y_val_pred = LGB.predict(X_test_rfe)

# 计算训练集和验证集的评估指标
r2_train = r2_score(y_train, y_train_pred)
mae_train = mean_absolute_error(y_train, y_train_pred)
rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))

r2_val = r2_score(y_test, y_val_pred)
mae_val = mean_absolute_error(y_test, y_val_pred)
rmse_val = np.sqrt(mean_squared_error(y_test, y_val_pred))

# 输出评估结果
print(f"Training R²: {r2_train:.4f}, MAE: {mae_train:.4f}, RMSE: {rmse_train:.4f}")
print(f"Validation R²: {r2_val:.4f}, MAE: {mae_val:.4f}, RMSE: {rmse_val:.4f}")

# 定义超参数搜索空间
param_dist = {
    'n_estimators': [500,800, 1000],
    'learning_rate': [0.02,0.01],
    'num_leaves': [5,8],
    'max_depth': [3,4],
    'subsample': [0.8,1.0],
    'colsample_bytree': [0.8,1],
    'min_child_samples': [40,50],
    'reg_alpha': [20,30],
    'reg_lambda': [20,30]
}

# 定义模型
model = lgb.LGBMRegressor(boosting_type='gbdt',
                          device='cpu',
                          random_state=0,
                          verbosity=-1)

# 随机搜索
random_search = RandomizedSearchCV(model, param_distributions=param_dist,
                                   n_iter=500, cv=5, scoring='neg_mean_squared_error',
                                   verbose=1, random_state=42, n_jobs=-1)

# 使用并行计算
with parallel_backend('threading'):
    random_search.fit(X_train_scaled, y_train)

# 输出最佳参数
print(f"Best Parameters: {random_search.best_params_}")


# 使用最佳参数训练的模型
best_model = random_search.best_estimator_

# 在训练集上进行预测并评估
y_train_pred = best_model.predict(X_train_scaled)
train_r2 = r2_score(y_train, y_train_pred)
train_mae = mean_absolute_error(y_train, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))

# 计算训练集标准误差
train_errors = y_train - y_train_pred
train_se = np.std(train_errors) / np.sqrt(len(train_errors))

# 在测试集上进行预测并评估
y_test_pred = best_model.predict(X_test_scaled)
test_r2 = r2_score(y_test, y_test_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

p = rfe.n_features_to_select
n_train = len(y_train)
n_test = len(y_test)

train_rss = np.sum((y_train - y_train_pred) ** 2)
test_rss = np.sum((y_test - y_test_pred) ** 2)

train_see = np.sqrt(train_rss / (n_train - p - 1))
test_see = np.sqrt(test_rss / (n_test - p - 1))

# 输出评估结果
print("Training Set Evaluation:")
print(f"R²: {train_r2:.4f}, MAE: {train_mae:.4f}, RMSE: {train_rmse:.4f}, SEE: {train_see:.4f}")

print("\nTest Set Evaluation:")
print(f"R²: {test_r2:.4f}, MAE: {test_mae:.4f}, RMSE: {test_rmse:.4f}, SEE: {test_see:.4f}")

# 设置全局字体为Arial
plt.rcParams['font.family'] = 'Arial'

# 生成SHAP值解释器
explainer = shap.Explainer(best_model)
shap_values = explainer.shap_values(X_test_scaled)

# 获取特征的重要性，并按SHAP值的平均绝对值排序
feature_importance = np.abs(shap_values).mean(axis=0)
sorted_idx = np.argsort(feature_importance)[::-1]  # 排序并获取索引
top_10_idx = sorted_idx[:10]  # 选择前10个最重要特征
top_10_shap_values = shap_values[:, top_10_idx]  # 获取前10个特征的SHAP值
top_10_features = [X_test_scaled.columns[i] for i in top_10_idx]  # 获取对应特征的名字

# SHAP总结图（只显示前10个特征）
shap.summary_plot(
    top_10_shap_values,           # 只传递前10个特征的SHAP值
    X_test_scaled.iloc[:, top_10_idx],   # 对应的测试集数据
    feature_names=top_10_features,  # 特征名称
    plot_type="dot",              # dot图类型
    max_display=10,                # 显示的特征数
    alpha=0.9  # 调整透明度
)

# 保存SHAP总结图
desktop_path = "C:/Users/毛等等/Desktop"  # 修改为你的桌面路径
if not os.path.exists(desktop_path):
    raise FileNotFoundError(f"路径不存在：{desktop_path}")  # 更改为抛出异常，避免后续代码执行
else:
    plt.savefig(os.path.join(desktop_path, 'shap_summary_plot_top_10.png'))  # 保存图像
    plt.close()  # 关闭当前图形

# SHAP条形图（只显示前10个特征的重要性）
shap.summary_plot(shap_values, X_test_scaled, plot_type="bar", max_display=10)

# 保存SHAP条形图
plt.savefig(os.path.join(desktop_path, 'shap_feature_importance_top_10.png'))
plt.close()
