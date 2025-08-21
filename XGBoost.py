import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error,r2_score
from sklearn.model_selection import train_test_split,cross_val_score
import xgboost
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV
from sklearn.utils import parallel_backend
from sklearn.base import BaseEstimator
from sklearn.model_selection import GridSearchCV
import joblib
from sklearn.feature_selection import RFE
import shap
import os
df = pd.read_csv("E:/shujuji/.csv", encoding='utf-8')
X = df.drop(columns=["Target_variable"])
y = df["Target_variable"]

preprocessor = ColumnTransformer(
    transformers=[
        ('gender', OneHotEncoder(), ['gender']),
        ('scaler', StandardScaler(), X.columns.difference(['gender']))
    ])

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state=42)
y_train = y_train.values.ravel()
y_test = y_test.values.ravel()
print(f'x_train: {x_train.shape}')
print(f'x_test: {x_test.shape}')
print(f'y_train: {y_train.shape}')
print(f'y_test: {y_test.shape}')

x_train_processed = preprocessor.fit_transform(x_train)
x_test_processed = preprocessor.transform(x_test)

xgb_model = xgb.XGBRegressor(objective='reg:squarederror',booster='gbtree')

# 使用 RFE 进行特征选择
rfe = RFE(estimator=xgb_model, n_features_to_select=15)
x_train_rfe = rfe.fit_transform(x_train_processed, y_train)
x_test_rfe = rfe.transform(x_test_processed)
print("Selected Features: ", [i for i, support in enumerate(rfe.support_) if support])

param_grid = {
    'nthread': [4],
    'learning_rate': [0.002, 0.005, 0.01, 0.02, 0.05,],
    'max_depth': [3, 4, 5],  #过拟合减少
    'min_child_weight': [6, 7, 8,9], #过拟合减少
    'subsample': [0.3, 0.4, 0.5, 0.6],  #过拟合增加
    'colsample_bytree': [0.5, 0.6, 0.7, 0.8],  #过拟合增加
    'n_estimators': [1200,1500],
    'reg_alpha': [1,1.5,2,3],  #过拟合增加
    'reg_lambda': [10,15,20,25]  #过拟合增加
}
random_search = RandomizedSearchCV(
    estimator=xgb_model,
    param_distributions=param_grid,
    scoring='neg_root_mean_squared_error',
    cv=5,
    n_iter=500,
    random_state=42,
    n_jobs=-1,
    verbose = 1,
)

with joblib.parallel_backend('threading'):
    random_search.fit(x_train, y_train)
best_params = random_search.best_params_
print("Best Parameters Found by RandomizedSearchCV:", best_params)
print("Best Estimator:", random_search.best_estimator_)

# 评估模型
y_pred_train = random_search.best_estimator_.predict(x_train)
y_pred_test = random_search.best_estimator_.predict(x_test)

# 计算训练集和测试集的性能指标
train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

train_mae = mean_absolute_error(y_train, y_pred_train)
test_mae = mean_absolute_error(y_test, y_pred_test)

train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)

p = rfe.n_features_to_select  # 特征数量
n_train = len(y_train)
n_test = len(y_test)

train_rss = np.sum((y_train - y_pred_train) ** 2)
test_rss = np.sum((y_test - y_pred_test) ** 2)

train_see = np.sqrt(train_rss / (n_train - p - 1))
test_see = np.sqrt(test_rss / (n_test - p - 1))

print(f'Training RMSE: {train_rmse:.4f}')
print(f'Test RMSE: {test_rmse:.4f}')
print(f'Training MAE: {train_mae:.4f}')
print(f'Test MAE: {test_mae:.4f}')
print(f'Training R²: {train_r2:.4f}')
print(f'Test R²: {test_r2:.4f}')
print(f'Training SEE (标准估算误差): {train_see:.4f}')
print(f'Test SEE (标准估算误差): {test_see:.4f}')

# 设置全局字体为Arial
plt.rcParams['font.family'] = 'Arial'

# 获取最佳模型
best_model = random_search.best_estimator_

# 获取SHAP值
explainer = shap.Explainer(best_model)
shap_values = explainer.shap_values(x_test)

# 获取特征的重要性，并按SHAP值的平均绝对值排序
feature_importance = np.abs(shap_values).mean(axis=0)
sorted_idx = np.argsort(feature_importance)[::-1]  # 排序并获取索引
top_10_idx = sorted_idx[:10]  # 选择前10个最重要特征
top_10_shap_values = shap_values[:, top_10_idx]  # 获取前10个特征的SHAP值
top_10_features = [X.columns[i] for i in top_10_idx]  # 获取对应特征的名字

# SHAP总结图（只显示前10个特征）
shap.summary_plot(
    top_10_shap_values,           # 只传递前10个特征的SHAP值
    x_test.iloc[:, top_10_idx],   # 对应的测试集数据
    feature_names=top_10_features,  # 特征名称
    plot_type="dot",              # dot图类型
    max_display=10,                # 显示的特征数
    alpha = 0.9  # 调整透明度
)

# 保存SHAP总结图
desktop_path = "C:/Users/毛等等/Desktop"  # 修改为你的桌面路径
if not os.path.exists(desktop_path):
    print("路径不存在！请检查桌面路径。")
else:
    plt.savefig(os.path.join(desktop_path, 'shap_summary_plot_top_10.png'))  # 保存图像
    plt.close()  # 关闭当前图形

# SHAP条形图（只显示前10个特征的重要性）
shap.summary_plot(top_10_shap_values, x_test.iloc[:, top_10_idx], feature_names=top_10_features, plot_type="bar", show=True)

# 保存SHAP条形图
if os.path.exists(desktop_path):
    plt.savefig(os.path.join(desktop_path, 'shap_feature_importance_top_10.png'))
    plt.close()

