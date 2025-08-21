from warnings import filterwarnings
filterwarnings("ignore")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict, ShuffleSplit, RandomizedSearchCV, KFold, learning_curve
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import joblib
from sklearn.utils import parallel_backend
from sklearn.pipeline import make_pipeline
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import RFE
import shap
from sklearn.feature_selection import SelectKBest, f_regression
import os

# 加载数据
hts = pd.read_csv("E:/shujuji/.csv", encoding='utf-8')
hts.dropna(inplace=True)

# 特征和目标变量
X = hts.drop(columns=["Target_variable"])
y = hts["Target_variable"]

# 数值和分类特征
numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = ['gender']  # 确保这是性别列的名称

# 数据分割
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("X_train Shape: ", X_train.shape)
print("X_test Shape: ", X_test.shape)
print("y_train Shape: ", y_train.shape)
print("y_test Shape: ", y_test.shape)

# 数据预处理
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(drop='first'), categorical_features)
    ]
)

# 初步模型
svr = SVR(kernel='linear')
rfe = RFE(estimator=svr, n_features_to_select=15)  # 选择前 15 个最重要的特征

pipeline_svr = Pipeline([
    ('preprocessor', preprocessor),
    ('feature_selection', rfe),  # 使用 RFE 进行特征选择
    ('svr', SVR())
])

pipeline_svr.fit(X_train, y_train)
y_pred_train = pipeline_svr.predict(X_train)
y_pred_test = pipeline_svr.predict(X_test)

print("\n初步模型评估：")
print(f"初步训练集 RMSE: {np.sqrt(mean_squared_error(y_train, y_pred_train)):.4f}")
print(f"初步训练集 R²: {r2_score(y_train, y_pred_train):.4f}")
print(f"初步测试集 RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_test)):.4f}")
print(f"初步测试集 R²: {r2_score(y_test, y_pred_test):.4f}")

# 超参数调优
svr_parameters = {
    "svr__C": np.logspace(-1, 2, 100),  # 扩展C的范围
    "svr__gamma": np.logspace(-2, 1, 100),  # 扩展gamma的范围
    "svr__epsilon": [0.01, 0.01, 0.1, 0.2],
    "svr__kernel": ['linear', 'rbf', 'poly']
}

random_search = RandomizedSearchCV(
    estimator=pipeline_svr,
    param_distributions=svr_parameters,
    n_iter=500,
    cv=5,
    scoring='r2',
    random_state=42,
    n_jobs=-1,
    verbose=2
)

with parallel_backend('threading'):
    random_search.fit(X_train, y_train)
print("Best Parameters:", random_search.best_params_)
svr_tuned = random_search.best_estimator_

# 调优后模型评估
y_pred_train_tuned = svr_tuned.predict(X_train)
y_pred_test_tuned = svr_tuned.predict(X_test)

# 计算训练集和测试集的性能指标
train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train_tuned))
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test_tuned))

train_mae = mean_absolute_error(y_train, y_pred_train_tuned)
test_mae = mean_absolute_error(y_test, y_pred_test_tuned)

train_r2 = r2_score(y_train, y_pred_train_tuned)
test_r2 = r2_score(y_test, y_pred_test_tuned)

# 计算 SEE（标准估算误差）
# 提取最终用于建模的特征数（因为用了 RFE，不能直接用 X_train.shape[1]）
# 这里通过 best_estimator_ 中的 RFE 获取被选中的特征数
feature_selector = svr_tuned.named_steps['feature_selection']
p = feature_selector.n_features_to_select  # 特征数
n_train = len(y_train)
n_test = len(y_test)


train_rss = np.sum((y_train - y_pred_train_tuned) ** 2)
test_rss = np.sum((y_test - y_pred_test_tuned) ** 2)

train_see = np.sqrt(train_rss / (n_train - p - 1))
test_see = np.sqrt(test_rss / (n_test - p - 1))

print("\n调优后模型评估：")
print(f"调优后训练集 RMSE: {train_rmse:.4f}")
print(f"调优后训练集 MAE: {train_mae:.4f}")
print(f"调优后训练集 R²: {train_r2:.4f}")
print(f"调优后训练集 标准估算误差 SEE: {train_see:.4f}")

print(f"调优后测试集 RMSE: {test_rmse:.4f}")
print(f"调优后测试集 MAE: {test_mae:.4f}")
print(f"调优后测试集 R²: {test_r2:.4f}")
print(f"调优后测试集 标准估算误差 SEE: {test_see:.4f}")
