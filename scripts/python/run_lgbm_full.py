import lightgbm as lgb
import polars as pl
import numpy as np
import os
import joblib
import gc
import time

from janestreet.data_processor import DataProcessor
from janestreet.config import PATH_MODELS
from janestreet.utils import create_folder


MODEL_NAME = "lgbm_full_v1"
TARGET_COL = "responder_6"
SKIP_DAYS = 677

LGB_PARAMS = {
    "objective": "regression_l2",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 64,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbosity": -1,
    "seed": 42,
    "n_jobs": -1,
}

def r2_weighted(y_true, y_pred, weights):
    if len(y_true) == 0:
        return np.nan
    weights = np.array(weights)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    ss_res = np.sum(weights * (y_true - y_pred) ** 2)
    weighted_mean = np.average(y_true, weights=weights)
    ss_tot = np.sum(weights * (y_true - weighted_mean) ** 2)

    return 1 - ss_res / (ss_tot + 1e-38)


t0 = time.time()
print("加载 partition 0–8 训练数据...")

processor = DataProcessor(
    name=MODEL_NAME,
    skip_days=SKIP_DAYS,
    use_aux_targets=False
)

df_all = processor.get_train_valid_data()
features = processor.features

print(f"训练数据行数: {df_all.height}")
print(f"特征数量: {len(features)}")
print(f"数据加载时间: {time.time() - t0:.2f} sec")

# Optional: 降低内存
df_all = df_all.with_columns([pl.col(c).cast(pl.Float32) for c in features])

t1 = time.time()
print("\n提取训练矩阵...")

X_train = df_all.select(features).to_numpy()
y_train = df_all.select(TARGET_COL).to_numpy().flatten()
w_train = df_all.select("weight").to_numpy().flatten()

print(f"矩阵构建时间: {time.time() - t1:.2f} sec")

train_set = lgb.Dataset(
    X_train,
    label=y_train,
    weight=w_train,
    feature_name=features
)

del df_all
gc.collect()


# ====================== 3. FULL 训练 ======================
t2 = time.time()
print("\n开始 FULL LightGBM 训练...")

model = lgb.train(
    params=LGB_PARAMS,
    train_set=train_set,
    num_boost_round=2000,
    valid_sets=[train_set],
    valid_names=["train"],
    callbacks=[lgb.log_evaluation(period=50)]
)

print(f"\n训练完成，耗时: {time.time() - t2:.2f} sec")

create_folder(PATH_MODELS)

save_txt = os.path.join(PATH_MODELS, f"{MODEL_NAME}.txt")
save_joblib = os.path.join(PATH_MODELS, f"{MODEL_NAME}.joblib")

model.save_model(save_txt)
joblib.dump(model, save_joblib)

print(f"模型已保存到: {save_txt}")
print(f"Joblib 已保存到: {save_joblib}")


print("\n加载 Partition 9 进行 LB 评估...")

df_test = processor.get_test_data()

df_test = df_test.with_columns([pl.col(c).cast(pl.Float32) for c in features])

print(f"LB 测试集行数: {df_test.height}")

X_test = df_test.select(features).to_numpy()
y_test = df_test.select(TARGET_COL).to_numpy().flatten()
w_test = df_test.select("weight").to_numpy().flatten()

print("开始预测 partition 9 ...")
y_pred_test = model.predict(X_test)

lb_score = r2_weighted(y_test, y_pred_test, w_test)
print(f"\n===== LB Score (Weighted R²) = {lb_score:.6f} =====")


del df_test, X_test, y_test, w_test
gc.collect()

print(f"\n总耗时: {time.time() - t0:.2f} sec")
