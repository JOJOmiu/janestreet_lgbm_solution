import os
import joblib
import polars as pl
import numpy as np
import gc
from janestreet.config import PATH_DATA, PATH_MODELS
from janestreet import utils


class DataProcessor:
    
    COLS_FEATURES_INIT = [f"feature_{i:02d}" for i in range(79)]
    COLS_FEATURES_CAT = ["feature_09", "feature_10", "feature_11","feature_64","feature_43",
                         "feature_44","feature_41","feature_63"]
    COLS_FEATURES_CORR = [
        'feature_06',
        'feature_07',
        'feature_36',
        'feature_61',
        'feature_04',
        'feature_24',
        'feature_52',
        'feature_60',
        'feature_30',
        'feature_58',
        'feature_70',
        'feature_71', 
        'feature_72',
    ]

    T = 1000   # rolling window

    PATH = os.path.join(PATH_MODELS, "data_processors")

    def __init__(self, name: str, skip_days: int = 677, use_aux_targets: bool = False):
        self.name = name
        self.skip_days = skip_days
        self.use_aux_targets = use_aux_targets

        # scaler 统计量
        self.stats_mean_std = None
        self.stats_min_max = None

        # --- 构造最终特征列表 ---
        self.features = list(self.COLS_FEATURES_INIT)
        self.features += [f"{i}_diff_rolling_avg_{self.T}" for i in self.COLS_FEATURES_CORR]
        self.features += [f"{i}_avg_per_date_time" for i in self.COLS_FEATURES_CORR]
        #self.features += [f"{i}_rolling_std_{self.T}" for i in self.COLS_FEATURES_CORR]

        self.features += ["feature_time_id"]
        self.features = [c for c in self.features if c not in self.COLS_FEATURES_CAT]

        utils.create_folder(self.PATH)

    # =====================================
    # Train + Valid
    # =====================================
    
    def get_train_valid_data(self):
        print(f"加载 Train+Valid partitions 0–8, date >= {self.skip_days} ...")

        # 0–8 作为离线训练窗口
        df = self._load_raw_data(partitions=list(range(0, 9))).collect()

        # 跳过较早日期（保持与社区方案一致）
        df = df.filter(pl.col("date_id") >= self.skip_days)

        # 辅助目标
        if self.use_aux_targets:
            df = self._add_responders(df)

        # 特征工程
        df = self._add_features(df)

        # 计算 scaler（mean/std/clip）
        print("Fit & Transform ...")
        df = self._fit_transform_internal(df)

        # 保存 DataProcessor
        self._save()
        return df

    def load_day(self,day):
        df_day = (
            pl.scan_parquet(PATH_DATA + "/train.parquet")
            .filter(pl.col("date_id") == day)
            .collect()
        )
        return df_day
    
    
    # =====================================
    # Test
    # =====================================

    def get_test_data(self):
        print("加载 Test partitions (8–9, 8为上下文)...")

        # 8 是上下文（不能丢！），9 才是 test
        df = self._load_raw_data(partitions=[8, 9]).collect()

        if self.use_aux_targets:
            df = self._add_responders(df)

        print("特征工程...")
        df = self._add_features(df)

        # 删掉“上下文 partition 8”
        print("剔除 Partition 8 ...")
        df = df.filter(pl.col("partition_id") == 9)

        print("Transform（使用训练统计量）...")
        df = self._transform_internal(df)

        return df

    # =====================================
    # Raw loading
    # =====================================
    def get_available_days(self):
        
        df = (
            pl.scan_parquet(f"{PATH_DATA}/train.parquet")
            .filter(pl.col("date_id") >= self.skip_days)
            .select(pl.col("date_id").unique())
            .collect()
        )
        return sorted(df["date_id"].to_list())


    def _load_raw_data(self, partitions):
        return (
            pl.scan_parquet(f"{PATH_DATA}/train.parquet")
            .filter(pl.col("partition_id").is_in(partitions))
            .fill_null(0.0)
        )

    # =====================================
    # Fit & Transform（离线）
    # =====================================

    def _fit_transform_internal(self, df: pl.DataFrame):
        # mean/std
        self.stats_mean_std = {
            col: {"mean": df[col].mean(), "std": df[col].std()}
            for col in self.features
        }

        # clip 范围（只对 feature_time_id）
        self.stats_min_max = {
            "feature_time_id": {
                "min": df["feature_time_id"].min(),
                "max": df["feature_time_id"].max()
            }
        }

        return self._transform_internal(df)

    def _transform_internal(self, df: pl.DataFrame):
        if self.stats_mean_std is None:
            raise ValueError("请先执行 get_train_valid_data()(Fit scaler)。")

        # clip 时间
        df = df.with_columns([
            pl.col("feature_time_id").clip(
                self.stats_min_max["feature_time_id"]["min"],
                self.stats_min_max["feature_time_id"]["max"]
            )
        ])

        # fill null
        df = df.with_columns([
            pl.col(col).fill_null(0.0)
            for col in self.features
        ])

        # 标准化
        df = df.with_columns([
            ((pl.col(col) - self.stats_mean_std[col]["mean"]) /
             (self.stats_mean_std[col]["std"] + 1e-8))
            for col in self.features
        ])

        return df

    # =====================================
    # 辅助目标（responder_9 / responder_10）
    # =====================================

    def _add_responders(self, df: pl.DataFrame):
        return df.with_columns(
            (
                pl.col("responder_8") + pl.col("responder_8").shift(-4).over("symbol_id")
            ).fill_null(0.0).alias("responder_9"),
            (
                pl.col("responder_6") +
                pl.col("responder_6").shift(-20).over("symbol_id") +
                pl.col("responder_6").shift(-40).over("symbol_id")
            ).fill_null(0.0).alias("responder_10")
        )

    # =====================================
    # 特征工程 （rolling + market avg + time）
    # =====================================

    def _add_features(self, df: pl.DataFrame):

        df = df.with_columns([
            pl.col(c).rolling_mean(window_size=self.T)
            .over(["symbol_id"])
            .alias(f"{c}_rolling_avg_{self.T}")
            for c in self.COLS_FEATURES_CORR])
        # ] + [
        #     pl.col(c).rolling_std(window_size=self.T)
        #     .over(["symbol_id"])
        #     .alias(f"{c}_rolling_std_{self.T}")
        #     for c in self.COLS_FEATURES_CORR
        # ])

        df = df.with_columns([
            (pl.col(c) - pl.col(f"{c}_rolling_avg_{self.T}"))
            .alias(f"{c}_diff_rolling_avg_{self.T}")
            for c in self.COLS_FEATURES_CORR
        ])

        df = df.drop([f"{c}_rolling_avg_{self.T}" for c in self.COLS_FEATURES_CORR])

        df = df.with_columns([
            pl.col(c).mean().over(["date_id", "time_id"])
            .alias(f"{c}_avg_per_date_time")
            for c in self.COLS_FEATURES_CORR
        ])

        df = df.with_columns(
            pl.col("time_id").alias("feature_time_id")
        )

        return df
    

    # =====================================
    # Save / Load
    # =====================================

    def _save(self):
        joblib.dump(self, f"{self.PATH}/{self.name}.joblib")

    def load(self):
        return joblib.load(f"{self.PATH}/{self.name}.joblib")
