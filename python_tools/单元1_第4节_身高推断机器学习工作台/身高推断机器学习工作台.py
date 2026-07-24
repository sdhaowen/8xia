#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
身高推断机器学习工作台
=====================================================================
配套教材：清华大学出版社《信息科技》八年级下册
          第 1 单元 神机妙算：机器能预测
          第 4 节 用机器学习解决问题（教材 P29—P38）
项目情景：根据脚长、脚宽、步长推断身高（回归任务）

本工具覆盖教材中机器学习解决问题的完整流程：
  问题分析 → 数据准备（收集、整理、划分）→ 模型搭建与训练
  → 模型评估（R平方等指标）→ 模型优化（调参对比）→ 模型应用（推理）

工程说明：
  * 机器学习核心逻辑（数据、划分、模型、指标、保存加载）与 GUI 分离，
    可以在无图形界面的环境中直接调用与测试。
  * 可选依赖：scikit-learn / matplotlib / joblib / numpy。
    全部未安装时自动进入“纯 Python 降级模式”，功能完整可用。
  * 命令行自检：python3 身高推断机器学习工作台.py --selftest
    （不启动图形界面，自动完成 加载数据→划分→训练→评估→保存→加载→推理）

隐私与用途声明：
  * 本工具不联网、不上传任何数据，不采集姓名等身份信息。
  * 预测结果仅用于信息科技课堂教学演示，
    不能用于医学、健康或对任何个体的评价。
"""

import csv
import json
import math
import os
import random
import sys
import tempfile
import threading
import time
from datetime import datetime

# ---------------------------------------------------------------------------
# 可选依赖探测（全部缺失时进入纯 Python 降级模式）
# ---------------------------------------------------------------------------
try:
    from sklearn.linear_model import LinearRegression as SKLinearRegression
    from sklearn.neighbors import KNeighborsRegressor as SKKNeighborsRegressor
    from sklearn.tree import DecisionTreeRegressor as SKDecisionTreeRegressor
    HAVE_SKLEARN = True
except Exception:
    HAVE_SKLEARN = False

try:
    import joblib
    HAVE_JOBLIB = True
except Exception:
    HAVE_JOBLIB = False

try:
    import matplotlib
    HAVE_MATPLOTLIB = True
except Exception:
    HAVE_MATPLOTLIB = False

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    import tkinter.font as tkfont
    HAVE_TK = True
except Exception:
    HAVE_TK = False

APP_TITLE = "身高推断机器学习工作台（八年级下·第1单元第4节）"
COLUMNS = ["脚长cm", "脚宽cm", "步长cm", "身高cm"]
FEATURES = COLUMNS[:3]          # 特征列
TARGET = COLUMNS[3]             # 标签列
ALGORITHMS = ["线性回归", "K近邻回归", "决策树回归"]

# 合理取值范围（用于缺失值/异常值检查，单位：厘米）
VALID_RANGE = {
    "脚长cm": (15.0, 35.0),
    "脚宽cm": (5.0, 15.0),
    "步长cm": (30.0, 120.0),
    "身高cm": (100.0, 220.0),
}

DISCLAIMER = "仅用于信息科技课堂教学，不能用于医学、健康或个体评价。"


# ===========================================================================
# 第一部分：数据模块（与 GUI 无关，可独立测试）
# ===========================================================================
def generate_builtin_data(n=40, seed=2024):
    """生成约 n 条匿名合成数据（不含任何真实个人信息）。

    数值关系参考常识：身高 ≈ 脚长 × 6.6 加随机扰动；
    脚宽 ≈ 脚长 × 0.38；步长 ≈ 身高 × 0.43。
    返回值：行列表，每行为 [脚长, 脚宽, 步长, 身高]（float）。
    """
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        foot_len = round(rng.uniform(21.5, 27.5), 1)
        foot_wid = round(foot_len * 0.38 + rng.uniform(-0.5, 0.5), 1)
        height = foot_len * 6.6 + rng.uniform(-6.0, 6.0)
        step_len = round(height * 0.43 + rng.uniform(-4.0, 4.0), 1)
        rows.append([foot_len, foot_wid, step_len, round(height, 1)])
    return rows


def _parse_float(text):
    """把字符串解析为 float，失败返回 None（视为缺失值）。"""
    if text is None:
        return None
    text = str(text).strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def load_csv_rows(path):
    """读取 CSV 文件，按列名（含“脚长/脚宽/步长/身高”关键字）对应到 4 列。

    返回 (rows, info)：rows 为数据行列表（缺失/无法解析的值为 None），
    info 为读取说明文字（含被忽略的列，如姓名等身份信息列）。
    """
    keywords = ["脚长", "脚宽", "步长", "身高"]
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        raw = [r for r in reader if any(str(c).strip() for c in r)]
    if not raw:
        raise ValueError("CSV 文件为空")

    header = [str(c).strip() for c in raw[0]]
    col_idx = []
    header_is_data = all(_parse_float(c) is not None for c in header if c)
    if not header_is_data:
        for kw in keywords:
            idx = next((i for i, name in enumerate(header) if kw in name), None)
            if idx is None:
                raise ValueError(
                    "CSV 缺少包含“%s”的列。要求 4 列：%s" % (kw, "、".join(COLUMNS)))
            col_idx.append(idx)
        data_lines = raw[1:]
        ignored = [name for i, name in enumerate(header)
                   if i not in col_idx and name]
    else:
        # 无表头：按前 4 列顺序读取
        if len(header) < 4:
            raise ValueError("CSV 至少需要 4 列：%s" % "、".join(COLUMNS))
        col_idx = [0, 1, 2, 3]
        data_lines = raw
        ignored = []

    rows = []
    for line in data_lines:
        row = []
        for idx in col_idx:
            row.append(_parse_float(line[idx]) if idx < len(line) else None)
        rows.append(row)

    info = "读取 %d 行数据。" % len(rows)
    if ignored:
        info += "已忽略与本项目无关的列（保护隐私，不导入身份信息）：%s。" % "、".join(ignored)
    return rows, info


def save_csv_rows(path, rows, header=None):
    """把数据行写入 CSV 文件（UTF-8 带 BOM，方便用 Excel/WPS 打开）。"""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header or COLUMNS)
        for row in rows:
            writer.writerow(["" if v is None else v for v in row])


def check_rows(rows):
    """检查缺失值与异常值。

    返回 (issues, bad_indices)：
      issues       —— 问题描述文字列表（含行号，从 1 开始）；
      bad_indices  —— 有问题的行下标集合（从 0 开始）。
    """
    issues = []
    bad = set()
    for i, row in enumerate(rows):
        for j, col in enumerate(COLUMNS):
            v = row[j] if j < len(row) else None
            if v is None:
                issues.append("第 %d 行：%s 缺失或无法解析" % (i + 1, col))
                bad.add(i)
            else:
                lo, hi = VALID_RANGE[col]
                if not (lo <= v <= hi):
                    issues.append("第 %d 行：%s=%s 超出合理范围 [%s, %s]，疑似异常值"
                                  % (i + 1, col, v, lo, hi))
                    bad.add(i)
    return issues, bad


def clean_rows(rows):
    """剔除含缺失值/异常值的行，返回 (干净数据, 剔除数量)。"""
    _, bad = check_rows(rows)
    cleaned = [row for i, row in enumerate(rows) if i not in bad]
    return cleaned, len(rows) - len(cleaned)


def split_dataset(rows, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42):
    """把数据集按比例随机划分为训练集/验证集/测试集。

    返回字典 {"train": [...], "val": [...], "test": [...],
              "ratios": (tr, va, te), "seed": seed}
    """
    total = train_ratio + val_ratio + test_ratio
    if total <= 0:
        raise ValueError("划分比例之和必须大于 0")
    train_ratio, val_ratio, test_ratio = (
        train_ratio / total, val_ratio / total, test_ratio / total)

    data = [row[:] for row in rows]
    rng = random.Random(seed)
    rng.shuffle(data)
    n = len(data)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = int(round(n * val_ratio))
    if n_train + n_val > n:
        n_val = n - n_train
    train = data[:n_train]
    val = data[n_train:n_train + n_val]
    test = data[n_train + n_val:]
    return {"train": train, "val": val, "test": test,
            "ratios": (round(train_ratio, 3), round(val_ratio, 3),
                       round(test_ratio, 3)),
            "seed": seed}


def extract_xy(rows, feature_names):
    """按选择的特征列提取 X（二维列表）与 y（身高列表）。"""
    idxs = [COLUMNS.index(name) for name in feature_names]
    X = [[row[i] for i in idxs] for row in rows]
    y = [row[3] for row in rows]
    return X, y


# ===========================================================================
# 第二部分：纯 Python 模型实现（scikit-learn 缺失时自动替代）
# ===========================================================================
def _solve_linear_system(A, b):
    """高斯消元（列主元）解线性方程组 A·w = b，A 为方阵。"""
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[pivot][col]) < 1e-12:
            M[col][col] += 1e-8      # 轻微正则化，避免奇异矩阵
            pivot = col
        M[col], M[pivot] = M[pivot], M[col]
        pv = M[col][col]
        for r in range(n):
            if r == col:
                continue
            factor = M[r][col] / pv
            if factor == 0.0:
                continue
            for c in range(col, n + 1):
                M[r][c] -= factor * M[col][c]
    return [M[i][n] / M[i][i] for i in range(n)]


class PureLinearRegression:
    """纯 Python 线性回归（最小二乘法，解正规方程）。"""

    kind = "pure_linear"

    def __init__(self):
        self.intercept_ = 0.0
        self.coef_ = []

    def fit(self, X, y):
        n = len(X)
        Xa = [[1.0] + list(row) for row in X]     # 增加截距列
        m = len(Xa[0])
        XtX = [[sum(Xa[k][i] * Xa[k][j] for k in range(n)) for j in range(m)]
               for i in range(m)]
        Xty = [sum(Xa[k][i] * y[k] for k in range(n)) for i in range(m)]
        for i in range(m):
            XtX[i][i] += 1e-8                     # 数值稳定
        w = _solve_linear_system(XtX, Xty)
        self.intercept_ = w[0]
        self.coef_ = w[1:]
        return self

    def predict(self, X):
        return [self.intercept_ + sum(c * v for c, v in zip(self.coef_, row))
                for row in X]

    def to_dict(self):
        return {"kind": self.kind,
                "intercept": self.intercept_, "coef": list(self.coef_)}

    @classmethod
    def from_dict(cls, d):
        obj = cls()
        obj.intercept_ = float(d["intercept"])
        obj.coef_ = [float(v) for v in d["coef"]]
        return obj

    def describe(self):
        terms = " + ".join("%.4f×x%d" % (c, i + 1)
                           for i, c in enumerate(self.coef_))
        return "身高 ≈ %s + %.4f" % (terms, self.intercept_)


class PureKNNRegressor:
    """纯 Python K 近邻回归（欧氏距离，取 K 个最近邻的平均身高）。"""

    kind = "pure_knn"

    def __init__(self, k=5):
        self.k = max(1, int(k))
        self._X = []
        self._y = []

    def fit(self, X, y):
        self._X = [list(row) for row in X]
        self._y = list(y)
        return self

    def _predict_one(self, row):
        dists = []
        for xi, yi in zip(self._X, self._y):
            d = math.sqrt(sum((a - b) ** 2 for a, b in zip(row, xi)))
            dists.append((d, yi))
        dists.sort(key=lambda t: t[0])
        k = min(self.k, len(dists))
        return sum(yi for _, yi in dists[:k]) / k

    def predict(self, X):
        return [self._predict_one(row) for row in X]

    def to_dict(self):
        return {"kind": self.kind, "k": self.k,
                "train_X": self._X, "train_y": self._y}

    @classmethod
    def from_dict(cls, d):
        obj = cls(k=d["k"])
        obj._X = [[float(v) for v in row] for row in d["train_X"]]
        obj._y = [float(v) for v in d["train_y"]]
        return obj

    def describe(self):
        return "K近邻回归：K=%d，训练样本 %d 条" % (self.k, len(self._y))


class PureDecisionTreeRegressor:
    """纯 Python 决策树回归（CART：按最小化平方误差寻找分裂点）。"""

    kind = "pure_tree"

    def __init__(self, max_depth=4, min_samples_leaf=2):
        self.max_depth = max(1, int(max_depth))
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.tree_ = None

    @staticmethod
    def _sse(values):
        if not values:
            return 0.0
        mean = sum(values) / len(values)
        return sum((v - mean) ** 2 for v in values)

    def _build(self, X, y, depth):
        node_value = sum(y) / len(y)
        if depth >= self.max_depth or len(y) <= self.min_samples_leaf * 2 \
                or max(y) - min(y) < 1e-9:
            return {"leaf": True, "value": node_value, "n": len(y)}

        best = None       # (总SSE, 特征下标, 阈值)
        n_feat = len(X[0])
        for f in range(n_feat):
            values = sorted(set(row[f] for row in X))
            for a, b in zip(values[:-1], values[1:]):
                thr = (a + b) / 2.0
                left_y = [yi for row, yi in zip(X, y) if row[f] <= thr]
                right_y = [yi for row, yi in zip(X, y) if row[f] > thr]
                if len(left_y) < self.min_samples_leaf \
                        or len(right_y) < self.min_samples_leaf:
                    continue
                score = self._sse(left_y) + self._sse(right_y)
                if best is None or score < best[0]:
                    best = (score, f, thr)
        if best is None:
            return {"leaf": True, "value": node_value, "n": len(y)}

        _, f, thr = best
        left = [(row, yi) for row, yi in zip(X, y) if row[f] <= thr]
        right = [(row, yi) for row, yi in zip(X, y) if row[f] > thr]
        return {"leaf": False, "feature": f, "threshold": thr, "n": len(y),
                "left": self._build([r for r, _ in left],
                                    [v for _, v in left], depth + 1),
                "right": self._build([r for r, _ in right],
                                     [v for _, v in right], depth + 1)}

    def fit(self, X, y):
        self.tree_ = self._build([list(r) for r in X], list(y), 0)
        return self

    def _predict_one(self, row, node):
        while not node["leaf"]:
            node = node["left"] if row[node["feature"]] <= node["threshold"] \
                else node["right"]
        return node["value"]

    def predict(self, X):
        return [self._predict_one(row, self.tree_) for row in X]

    def to_dict(self):
        return {"kind": self.kind, "max_depth": self.max_depth,
                "min_samples_leaf": self.min_samples_leaf, "tree": self.tree_}

    @classmethod
    def from_dict(cls, d):
        obj = cls(max_depth=d["max_depth"],
                  min_samples_leaf=d.get("min_samples_leaf", 2))
        obj.tree_ = d["tree"]
        return obj

    def describe(self):
        return "决策树回归：最大深度=%d" % self.max_depth


PURE_MODEL_CLASSES = {cls.kind: cls for cls in
                      (PureLinearRegression, PureKNNRegressor,
                       PureDecisionTreeRegressor)}


# ===========================================================================
# 第三部分：评估指标（纯 Python 实现，无依赖）
# ===========================================================================
def mae_score(y_true, y_pred):
    """平均绝对误差 MAE。"""
    n = len(y_true)
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / n if n else 0.0


def mse_score(y_true, y_pred):
    """均方误差 MSE。"""
    n = len(y_true)
    return sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / n if n else 0.0


def r2_score_simple(y_true, y_pred):
    """决定系数 R 平方（越接近 1 越好）。"""
    n = len(y_true)
    if n == 0:
        return 0.0
    mean = sum(y_true) / n
    ss_tot = sum((v - mean) ** 2 for v in y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    if ss_tot < 1e-12:
        return 1.0 if ss_res < 1e-12 else 0.0
    return 1.0 - ss_res / ss_tot


def compute_metrics(y_true, y_pred):
    return {"R2": r2_score_simple(y_true, y_pred),
            "MAE": mae_score(y_true, y_pred),
            "MSE": mse_score(y_true, y_pred)}


# ===========================================================================
# 第四部分：模型封装（训练 / 评估 / 保存 / 加载）
# ===========================================================================
def create_model(algo, params, prefer_sklearn=True):
    """根据算法名创建模型对象。

    返回 (model, backend)：backend 为 "sklearn" 或 "pure"。
    未安装 scikit-learn 时自动降级为纯 Python 实现。
    """
    use_sklearn = prefer_sklearn and HAVE_SKLEARN
    k = int(params.get("k", 5))
    max_depth = int(params.get("max_depth", 4))
    if algo == "线性回归":
        return (SKLinearRegression(), "sklearn") if use_sklearn \
            else (PureLinearRegression(), "pure")
    if algo == "K近邻回归":
        return (SKKNeighborsRegressor(n_neighbors=k), "sklearn") if use_sklearn \
            else (PureKNNRegressor(k=k), "pure")
    if algo == "决策树回归":
        return (SKDecisionTreeRegressor(max_depth=max_depth, random_state=0),
                "sklearn") if use_sklearn \
            else (PureDecisionTreeRegressor(max_depth=max_depth), "pure")
    raise ValueError("未知算法：%s" % algo)


class ModelBundle:
    """训练好的模型 + 元信息（算法、特征、参数、指标）的统一封装。"""

    def __init__(self, algo, backend, features, params, model):
        self.algo = algo                    # 算法名称（中文）
        self.backend = backend              # "sklearn" / "pure"
        self.features = list(features)      # 训练时使用的特征列
        self.params = dict(params)          # 训练参数
        self.model = model                  # 底层模型对象
        self.metrics_val = {}               # 验证集指标
        self.metrics_test = {}              # 测试集指标（可能为空）
        self.val_true = []                  # 验证集真实身高（供画图）
        self.val_pred = []                  # 验证集预测身高（供画图）
        self.trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ---- 推理 -------------------------------------------------------------
    def predict(self, X):
        pred = self.model.predict(X)
        return [float(v) for v in pred]

    def error_band(self):
        """返回 ±MAE 误差范围（优先用验证集 MAE）。"""
        m = self.metrics_val or self.metrics_test
        return float(m.get("MAE", 0.0)) if m else 0.0

    def describe_model(self):
        if hasattr(self.model, "describe"):
            return self.model.describe()
        if self.algo == "线性回归" and hasattr(self.model, "coef_"):
            try:
                terms = " + ".join("%.4f×x%d" % (float(c), i + 1)
                                   for i, c in enumerate(self.model.coef_))
                return "身高 ≈ %s + %.4f" % (terms, float(self.model.intercept_))
            except Exception:
                pass
        return "%s（%s 实现）" % (self.algo, self.backend)

    # ---- 保存 / 加载 -------------------------------------------------------
    def _meta(self):
        return {"tool": "身高推断机器学习工作台",
                "algorithm": self.algo,
                "backend": self.backend,
                "features": self.features,
                "target": TARGET,
                "params": self.params,
                "metrics_val": self.metrics_val,
                "metrics_test": self.metrics_test,
                "trained_at": self.trained_at}

    def save(self, path):
        """保存模型：优先 joblib（.joblib）；纯 Python 模型用 JSON（.json）。

        返回实际保存路径（可能自动修正扩展名）。
        """
        meta = self._meta()
        if self.backend == "pure":
            if not path.endswith(".json"):
                path = os.path.splitext(path)[0] + ".json"
            payload = dict(meta)
            payload["model"] = self.model.to_dict()
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            return path
        # sklearn 后端
        if HAVE_JOBLIB:
            if not path.endswith(".joblib"):
                path = os.path.splitext(path)[0] + ".joblib"
            joblib.dump({"meta": meta, "model": self.model}, path)
            return path
        # 无 joblib 时退回标准库 pickle
        import pickle
        if not path.endswith(".pkl"):
            path = os.path.splitext(path)[0] + ".pkl"
        with open(path, "wb") as f:
            pickle.dump({"meta": meta, "model": self.model}, f)
        return path

    @classmethod
    def load(cls, path):
        """从文件加载模型，返回 ModelBundle。"""
        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            model_dict = payload["model"]
            model_cls = PURE_MODEL_CLASSES.get(model_dict.get("kind"))
            if model_cls is None:
                raise ValueError("无法识别的纯 Python 模型类型：%s"
                                 % model_dict.get("kind"))
            model = model_cls.from_dict(model_dict)
            bundle = cls(payload.get("algorithm", "未知算法"), "pure",
                         payload.get("features", FEATURES),
                         payload.get("params", {}), model)
        else:
            if path.endswith(".joblib"):
                if not HAVE_JOBLIB:
                    raise RuntimeError("加载 .joblib 模型需要安装 joblib："
                                       "pip install joblib")
                data = joblib.load(path)
            else:
                import pickle
                with open(path, "rb") as f:
                    data = pickle.load(f)
            meta = data["meta"]
            bundle = cls(meta.get("algorithm", "未知算法"),
                         meta.get("backend", "sklearn"),
                         meta.get("features", FEATURES),
                         meta.get("params", {}), data["model"])
            payload = meta
        bundle.metrics_val = payload.get("metrics_val", {})
        bundle.metrics_test = payload.get("metrics_test", {})
        bundle.trained_at = payload.get("trained_at", bundle.trained_at)
        return bundle


def train_bundle(algo, params, feature_names, split, prefer_sklearn=True):
    """完成一次“搭建模型→训练→在验证/测试集上评估”的流程。

    参数 split 为 split_dataset() 的返回值。返回 ModelBundle。
    """
    X_train, y_train = extract_xy(split["train"], feature_names)
    model, backend = create_model(algo, params, prefer_sklearn)
    model.fit(X_train, y_train)
    bundle = ModelBundle(algo, backend, feature_names, params, model)

    if split["val"]:
        X_val, y_val = extract_xy(split["val"], feature_names)
        pred_val = bundle.predict(X_val)
        bundle.metrics_val = compute_metrics(y_val, pred_val)
        bundle.val_true, bundle.val_pred = list(y_val), list(pred_val)
    else:
        # 没有验证集时退化为在训练集上评估（并提示）
        pred_tr = bundle.predict(X_train)
        bundle.metrics_val = compute_metrics(y_train, pred_tr)
        bundle.val_true, bundle.val_pred = list(y_train), list(pred_tr)

    if split["test"]:
        X_test, y_test = extract_xy(split["test"], feature_names)
        bundle.metrics_test = compute_metrics(y_test, bundle.predict(X_test))
    return bundle


# ===========================================================================
# 第五部分：命令行自检模式（--selftest，无需图形界面）
# ===========================================================================
def run_selftest():
    """自动执行完整流程并打印结果，全部通过时输出“自检通过”。"""
    print("=" * 60)
    print("身高推断机器学习工作台 —— 命令行自检模式")
    print("=" * 60)
    print("[环境] Python %s" % sys.version.split()[0])
    print("[环境] scikit-learn：%s" % ("已安装（完整模式）" if HAVE_SKLEARN
                                       else "未安装 → 使用纯 Python 降级模式"))
    print("[环境] joblib：%s | matplotlib：%s | tkinter：%s"
          % ("有" if HAVE_JOBLIB else "无",
             "有" if HAVE_MATPLOTLIB else "无",
             "有" if HAVE_TK else "无"))

    # 1. 加载示例数据
    rows = generate_builtin_data()
    print("\n[1/6] 加载内置示例数据：%d 条，列：%s" % (len(rows), "、".join(COLUMNS)))
    issues, _ = check_rows(rows)
    assert not issues, "内置数据不应有缺失/异常：%s" % issues
    print("      缺失值/异常值检查：通过（0 个问题）")

    # 2. 数据划分
    split = split_dataset(rows, 0.6, 0.2, 0.2, seed=42)
    print("[2/6] 数据划分（6:2:2，随机种子 42）：训练 %d / 验证 %d / 测试 %d"
          % (len(split["train"]), len(split["val"]), len(split["test"])))
    assert len(split["train"]) + len(split["val"]) + len(split["test"]) == len(rows)

    # 3~4. 训练三种模型并评估
    print("[3/6] 训练三种回归模型并在验证集上评估：")
    params = {"k": 5, "max_depth": 4}
    bundles = {}
    for algo in ALGORITHMS:
        bundle = train_bundle(algo, params, FEATURES, split)
        bundles[algo] = bundle
        m, mt = bundle.metrics_val, bundle.metrics_test
        print("      %-6s (%s 实现)  验证集 R²=%.4f  MAE=%.2f  MSE=%.2f"
              % (algo, bundle.backend, m["R2"], m["MAE"], m["MSE"]))
        if mt:
            print("      %-6s          测试集 R²=%.4f  MAE=%.2f  MSE=%.2f"
                  % ("", mt["R2"], mt["MAE"], mt["MSE"]))
        assert m["R2"] > 0.3, "%s 验证集 R² 过低（%.3f），自检失败" % (algo, m["R2"])
    print("[4/6] 指标计算（R²、MAE、MSE）：通过")

    # 5. 保存并重新加载模型
    print("[5/6] 模型保存与加载：")
    sample = [[24.5, 9.3, 70.0]]      # 脚长24.5cm 脚宽9.3cm 步长70cm
    tmpdir = tempfile.mkdtemp(prefix="height_ml_selftest_")
    for algo, bundle in bundles.items():
        before = bundle.predict(sample)[0]
        path = bundle.save(os.path.join(tmpdir, "model_%s" % algo))
        loaded = ModelBundle.load(path)
        after = loaded.predict(sample)[0]
        assert abs(before - after) < 1e-6, \
            "%s 加载后预测不一致：%.6f vs %.6f" % (algo, before, after)
        print("      %-6s → %s（重新加载后预测一致）"
              % (algo, os.path.basename(path)))

    # 6. 重新推理
    print("[6/6] 模型应用（输入 脚长=24.5, 脚宽=9.3, 步长=70.0）：")
    for algo, bundle in bundles.items():
        pred = bundle.predict(sample)[0]
        assert 130.0 < pred < 200.0, "%s 预测值 %.1f 不合理" % (algo, pred)
        print("      %-6s 预测身高 ≈ %.1f cm（±%.1f cm）"
              % (algo, pred, bundle.error_band()))
    print("      提示：%s" % DISCLAIMER)

    print("\n自检通过")
    return 0


# ===========================================================================
# 第六部分：图形界面（Tkinter，与上面的机器学习逻辑解耦）
# ===========================================================================
HELP_TEXT = """使用步骤（建议按标签页顺序操作）：

【1 数据管理】
  程序启动时已自动加载 40 条内置匿名合成数据。
  · “导入CSV”：读取自己收集的数据（需含 脚长/脚宽/步长/身高 列，
     多余的列如姓名会被自动忽略，保护隐私）。
  · “添加行 / 修改选中行 / 删除选中行”：直接编辑表格数据。
  · “检查数据”：找出缺失值和超出合理范围的异常值（标红提示）。
  · “导出清洗后CSV”：剔除问题行后另存为新文件。
  · “恢复内置数据”：回到初始示例数据。

【2 数据划分】
  设置训练/验证/测试比例（如 6:2:2）与随机种子，可勾选
  “划分前剔除缺失/异常行”。单击“执行划分”查看各集合数量，
  “导出划分结果”会生成 _train/_val/_test 三个 CSV 文件。

【3 模型训练与评估】
  勾选要参与训练的特征和算法，设置 K 值、树最大深度，
  单击“开始训练”。训练在后台线程运行，可随时“停止”。
  结果区显示各模型 R²、MAE、MSE 对比表，并绘制
  “真实值—预测值”散点图与残差图（无 matplotlib 时自动
  改用简化 Canvas 散点图）。每次训练都会记入“实验记录”，
  方便调参对比、寻找最优模型。

【4 模型应用】
  选择一个已训练（或已加载）的模型，输入脚长、脚宽、步长，
  单击“预测身高”，输出预测值和 ±MAE 误差范围。
  可“保存模型”到文件，或“加载模型”后直接推理。

【5 实验记录与报告】
  查看每次实验的配置与指标；“导出实验报告”一键生成
  txt 或 json 报告（数据说明、划分、参数、指标、优化记录、小结）。

菜单“工具→重置工作台”可恢复初始状态；本程序不联网、
不上传数据、不保存姓名等身份信息。

""" + DISCLAIMER


class WorkbenchApp:
    """Tkinter 图形界面：数据区 / 参数区 / 运行区 / 结果区 / 日志区。"""

    BASE_FONT_SIZE = 13          # 课堂投影可适当调大

    def __init__(self, root):
        self.root = root
        root.title(APP_TITLE)
        root.geometry("1280x820")
        root.minsize(1000, 680)

        self._setup_fonts()

        # ---- 应用状态 ----
        self.rows = generate_builtin_data()          # 当前数据集
        self.split_result = None                     # 最近一次划分结果
        self.models = {}                             # 名称 -> ModelBundle
        self.experiments = []                        # 实验记录（字典列表）
        self.train_thread = None
        self.stop_event = threading.Event()
        self.msg_queue = []                          # 线程 → 界面 消息队列
        self.msg_lock = threading.Lock()

        self._build_menu()
        self._build_layout()
        self._refresh_data_table()
        self._log_env_banner()
        self.root.after(100, self._poll_queue)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------------------------------------------------ 字体
    def _setup_fonts(self):
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont",
                     "TkHeadingFont", "TkFixedFont", "TkTooltipFont"):
            try:
                tkfont.nametofont(name).configure(size=self.BASE_FONT_SIZE)
            except Exception:
                pass
        style = ttk.Style(self.root)
        style.configure("Treeview", rowheight=int(self.BASE_FONT_SIZE * 2.2),
                        font=("TkDefaultFont", self.BASE_FONT_SIZE))
        style.configure("Treeview.Heading",
                        font=("TkDefaultFont", self.BASE_FONT_SIZE, "bold"))
        style.configure("TNotebook.Tab",
                        font=("TkDefaultFont", self.BASE_FONT_SIZE, "bold"),
                        padding=(14, 6))
        style.configure("Big.TButton",
                        font=("TkDefaultFont", self.BASE_FONT_SIZE, "bold"))

    # ------------------------------------------------------------------ 菜单
    def _build_menu(self):
        menubar = tk.Menu(self.root)
        m_file = tk.Menu(menubar, tearoff=0)
        m_file.add_command(label="导入CSV数据…", command=self.on_import_csv)
        m_file.add_command(label="导出清洗后CSV…", command=self.on_export_clean_csv)
        m_file.add_separator()
        m_file.add_command(label="保存当前模型…", command=self.on_save_model)
        m_file.add_command(label="加载模型…", command=self.on_load_model)
        m_file.add_separator()
        m_file.add_command(label="导出实验报告…", command=self.on_export_report)
        m_file.add_separator()
        m_file.add_command(label="退出", command=self.on_close)
        menubar.add_cascade(label="文件", menu=m_file)

        m_tool = tk.Menu(menubar, tearoff=0)
        m_tool.add_command(label="重置工作台", command=self.on_reset)
        m_tool.add_command(label="恢复内置示例数据", command=self.on_restore_builtin)
        menubar.add_cascade(label="工具", menu=m_tool)

        m_help = tk.Menu(menubar, tearoff=0)
        m_help.add_command(label="使用说明", command=self.on_show_help)
        m_help.add_command(label="关于", command=self.on_show_about)
        menubar.add_cascade(label="帮助", menu=m_help)
        self.root.config(menu=menubar)

    # ------------------------------------------------------------------ 布局
    def _build_layout(self):
        main = ttk.Frame(self.root, padding=6)
        main.pack(fill="both", expand=True)

        self.notebook = ttk.Notebook(main)
        self.notebook.pack(fill="both", expand=True)

        self.tab_data = ttk.Frame(self.notebook, padding=8)
        self.tab_split = ttk.Frame(self.notebook, padding=8)
        self.tab_train = ttk.Frame(self.notebook, padding=8)
        self.tab_apply = ttk.Frame(self.notebook, padding=8)
        self.tab_report = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.tab_data, text=" 1 数据管理 ")
        self.notebook.add(self.tab_split, text=" 2 数据划分 ")
        self.notebook.add(self.tab_train, text=" 3 模型训练与评估 ")
        self.notebook.add(self.tab_apply, text=" 4 模型应用 ")
        self.notebook.add(self.tab_report, text=" 5 实验记录与报告 ")

        self._build_tab_data()
        self._build_tab_split()
        self._build_tab_train()
        self._build_tab_apply()
        self._build_tab_report()

        # ---- 日志区（所有页共用，位于窗口底部）----
        log_frame = ttk.LabelFrame(main, text="日志区", padding=4)
        log_frame.pack(fill="both", expand=False, pady=(6, 0))
        self.log_text = tk.Text(log_frame, height=7, wrap="word",
                                state="disabled",
                                font=("TkFixedFont", self.BASE_FONT_SIZE - 1))
        log_scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

    # ---------------------------------------------------------- 页1 数据管理
    def _build_tab_data(self):
        tab = self.tab_data
        top = ttk.LabelFrame(tab, text="数据操作（数据区）", padding=6)
        top.pack(fill="x")
        btns = [
            ("导入CSV", self.on_import_csv),
            ("添加行", self.on_add_row),
            ("修改选中行", self.on_edit_row),
            ("删除选中行", self.on_delete_rows),
            ("检查数据", self.on_check_data),
            ("剔除缺失/异常行", self.on_drop_bad_rows),
            ("导出清洗后CSV", self.on_export_clean_csv),
            ("恢复内置数据", self.on_restore_builtin),
        ]
        for i, (label, cmd) in enumerate(btns):
            ttk.Button(top, text=label, command=cmd,
                       style="Big.TButton").grid(row=0, column=i,
                                                 padx=3, pady=2)

        self.data_status_var = tk.StringVar()
        ttk.Label(tab, textvariable=self.data_status_var,
                  foreground="#00509e").pack(anchor="w", pady=(6, 2))

        table_frame = ttk.Frame(tab)
        table_frame.pack(fill="both", expand=True)
        cols = ["序号"] + COLUMNS
        self.data_tree = ttk.Treeview(table_frame, columns=cols,
                                      show="headings", selectmode="extended")
        for c in cols:
            self.data_tree.heading(c, text=c)
            self.data_tree.column(c, width=140, anchor="center")
        self.data_tree.column("序号", width=70)
        vsb = ttk.Scrollbar(table_frame, command=self.data_tree.yview)
        self.data_tree.configure(yscrollcommand=vsb.set)
        self.data_tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.data_tree.tag_configure("bad", background="#ffd9d9")
        self.data_tree.bind("<Double-1>", lambda e: self.on_edit_row())

        ttk.Label(tab, text="提示：数据为匿名合成/测量数据，不含姓名等身份信息；"
                            "双击某行可直接修改。",
                  foreground="#666666").pack(anchor="w", pady=(4, 0))

    # ---------------------------------------------------------- 页2 数据划分
    def _build_tab_split(self):
        tab = self.tab_split
        param = ttk.LabelFrame(tab, text="划分参数（参数区）", padding=10)
        param.pack(fill="x")

        self.var_train_ratio = tk.StringVar(value="6")
        self.var_val_ratio = tk.StringVar(value="2")
        self.var_test_ratio = tk.StringVar(value="2")
        self.var_seed = tk.StringVar(value="42")
        self.var_drop_bad = tk.BooleanVar(value=True)

        ttk.Label(param, text="训练 : 验证 : 测试 = ").grid(row=0, column=0)
        ttk.Entry(param, textvariable=self.var_train_ratio,
                  width=5, justify="center").grid(row=0, column=1)
        ttk.Label(param, text=" : ").grid(row=0, column=2)
        ttk.Entry(param, textvariable=self.var_val_ratio,
                  width=5, justify="center").grid(row=0, column=3)
        ttk.Label(param, text=" : ").grid(row=0, column=4)
        ttk.Entry(param, textvariable=self.var_test_ratio,
                  width=5, justify="center").grid(row=0, column=5)
        ttk.Label(param, text="    随机种子：").grid(row=0, column=6)
        ttk.Entry(param, textvariable=self.var_seed,
                  width=8, justify="center").grid(row=0, column=7)
        ttk.Checkbutton(param, text="划分前剔除缺失/异常行",
                        variable=self.var_drop_bad).grid(row=0, column=8,
                                                         padx=12)

        run = ttk.Frame(tab, padding=(0, 10))
        run.pack(fill="x")
        ttk.Button(run, text="执行划分", style="Big.TButton",
                   command=self.on_split).pack(side="left", padx=4)
        ttk.Button(run, text="导出划分结果", style="Big.TButton",
                   command=self.on_export_split).pack(side="left", padx=4)

        result = ttk.LabelFrame(tab, text="划分结果（结果区）", padding=10)
        result.pack(fill="both", expand=True)
        self.split_info_var = tk.StringVar(value="尚未划分。设置比例后单击“执行划分”。")
        ttk.Label(result, textvariable=self.split_info_var,
                  font=("TkDefaultFont", self.BASE_FONT_SIZE + 1)
                  ).pack(anchor="w")
        ttk.Label(result, text=(
            "说明：训练集用来“学习规律”，验证集用来“边学边检验、挑选模型”，\n"
            "测试集用来“最终考核”。教材示例采用 8:2 划分为训练集与验证集，\n"
            "把测试比例设为 0 即可模拟教材的划分方式。"),
            foreground="#666666").pack(anchor="w", pady=(10, 0))

    # ---------------------------------------------------- 页3 模型训练与评估
    def _build_tab_train(self):
        tab = self.tab_train
        param = ttk.LabelFrame(tab, text="训练参数（参数区）", padding=8)
        param.pack(fill="x")

        ttk.Label(param, text="特征选择：").grid(row=0, column=0, sticky="w")
        self.feature_vars = {}
        for i, name in enumerate(FEATURES):
            var = tk.BooleanVar(value=True)
            self.feature_vars[name] = var
            ttk.Checkbutton(param, text=name, variable=var
                            ).grid(row=0, column=1 + i, padx=4)

        ttk.Label(param, text="算法选择：").grid(row=1, column=0, sticky="w")
        self.algo_vars = {}
        for i, name in enumerate(ALGORITHMS):
            var = tk.BooleanVar(value=True)
            self.algo_vars[name] = var
            ttk.Checkbutton(param, text=name, variable=var
                            ).grid(row=1, column=1 + i, padx=4)

        ttk.Label(param, text="K近邻的K值：").grid(row=2, column=0, sticky="w")
        self.var_k = tk.StringVar(value="5")
        ttk.Spinbox(param, from_=1, to=20, textvariable=self.var_k,
                    width=5, justify="center").grid(row=2, column=1,
                                                    sticky="w")
        ttk.Label(param, text="决策树最大深度：").grid(row=2, column=2,
                                                     sticky="e")
        self.var_depth = tk.StringVar(value="4")
        ttk.Spinbox(param, from_=1, to=12, textvariable=self.var_depth,
                    width=5, justify="center").grid(row=2, column=3,
                                                    sticky="w")

        run = ttk.LabelFrame(tab, text="运行区", padding=8)
        run.pack(fill="x", pady=(8, 0))
        self.btn_train = ttk.Button(run, text="开始训练", style="Big.TButton",
                                    command=self.on_start_training)
        self.btn_train.pack(side="left", padx=4)
        self.btn_stop = ttk.Button(run, text="停止", style="Big.TButton",
                                   command=self.on_stop_training,
                                   state="disabled")
        self.btn_stop.pack(side="left", padx=4)
        self.progress = ttk.Progressbar(run, length=320, mode="determinate")
        self.progress.pack(side="left", padx=12)
        self.train_status_var = tk.StringVar(value="待命")
        ttk.Label(run, textvariable=self.train_status_var).pack(side="left")

        result = ttk.LabelFrame(tab, text="评估结果（结果区）", padding=6)
        result.pack(fill="both", expand=True, pady=(8, 0))

        table_frame = ttk.Frame(result)
        table_frame.pack(fill="x")
        cols = ("模型", "实现", "验证R²", "验证MAE", "验证MSE",
                "测试R²", "测试MAE")
        self.result_tree = ttk.Treeview(table_frame, columns=cols,
                                        show="headings", height=4)
        widths = (170, 90, 105, 110, 110, 105, 110)
        for c, w in zip(cols, widths):
            self.result_tree.heading(c, text=c)
            self.result_tree.column(c, width=w, anchor="center")
        self.result_tree.pack(side="left", fill="x", expand=True)
        self.result_tree.bind("<<TreeviewSelect>>",
                              lambda e: self._plot_selected_model())

        self.plot_frame = ttk.Frame(result)
        self.plot_frame.pack(fill="both", expand=True, pady=(6, 0))
        self._plot_canvas_widget = None
        self._init_plot_area()

    def _init_plot_area(self):
        """初始化绘图区：优先 matplotlib 嵌入，缺失时用 Canvas 简化绘图。"""
        if HAVE_MATPLOTLIB:
            try:
                matplotlib.use("TkAgg")
                from matplotlib.figure import Figure
                from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
                matplotlib.rcParams["font.sans-serif"] = [
                    "SimHei", "Microsoft YaHei", "Noto Sans CJK SC",
                    "WenQuanYi Micro Hei", "PingFang SC", "Arial Unicode MS",
                    "DejaVu Sans"]
                matplotlib.rcParams["axes.unicode_minus"] = False
                self.figure = Figure(figsize=(8.6, 3.1), dpi=100)
                self.ax_scatter = self.figure.add_subplot(1, 2, 1)
                self.ax_resid = self.figure.add_subplot(1, 2, 2)
                self.figure.subplots_adjust(left=0.09, right=0.98,
                                            bottom=0.18, top=0.88,
                                            wspace=0.28)
                canvas = FigureCanvasTkAgg(self.figure,
                                           master=self.plot_frame)
                self._plot_canvas_widget = canvas
                canvas.get_tk_widget().pack(fill="both", expand=True)
                self._plot_mode = "matplotlib"
                return
            except Exception as exc:
                self.log("matplotlib 初始化失败（%s），改用简化 Canvas 绘图。"
                         % exc)
        # 降级：两个并排的 tk.Canvas
        self._plot_mode = "canvas"
        self.canvas_scatter = tk.Canvas(self.plot_frame, bg="white",
                                        height=280)
        self.canvas_resid = tk.Canvas(self.plot_frame, bg="white",
                                      height=280)
        self.canvas_scatter.pack(side="left", fill="both",
                                 expand=True, padx=(0, 3))
        self.canvas_resid.pack(side="left", fill="both",
                               expand=True, padx=(3, 0))

    # ---------------------------------------------------------- 页4 模型应用
    def _build_tab_apply(self):
        tab = self.tab_apply
        left = ttk.LabelFrame(tab, text="输入（参数区）", padding=12)
        left.pack(side="left", fill="both", expand=True, padx=(0, 6))

        ttk.Label(left, text="选择模型：").grid(row=0, column=0, sticky="e",
                                               pady=6)
        self.apply_model_var = tk.StringVar()
        self.apply_model_combo = ttk.Combobox(left, state="readonly",
                                              textvariable=self.apply_model_var,
                                              width=30)
        self.apply_model_combo.grid(row=0, column=1, sticky="w", pady=6)

        self.apply_entries = {}
        defaults = {"脚长cm": "24.5", "脚宽cm": "9.3", "步长cm": "70.0"}
        for i, name in enumerate(FEATURES):
            ttk.Label(left, text=name + "：").grid(row=1 + i, column=0,
                                                   sticky="e", pady=6)
            var = tk.StringVar(value=defaults[name])
            ttk.Entry(left, textvariable=var, width=14,
                      justify="center").grid(row=1 + i, column=1,
                                             sticky="w", pady=6)
            self.apply_entries[name] = var

        btns = ttk.Frame(left)
        btns.grid(row=4, column=0, columnspan=2, pady=10)
        ttk.Button(btns, text="预测身高", style="Big.TButton",
                   command=self.on_predict).pack(side="left", padx=4)
        ttk.Button(btns, text="保存模型", style="Big.TButton",
                   command=self.on_save_model).pack(side="left", padx=4)
        ttk.Button(btns, text="加载模型", style="Big.TButton",
                   command=self.on_load_model).pack(side="left", padx=4)

        right = ttk.LabelFrame(tab, text="预测结果（结果区）", padding=12)
        right.pack(side="left", fill="both", expand=True, padx=(6, 0))
        self.predict_result_var = tk.StringVar(value="——")
        ttk.Label(right, textvariable=self.predict_result_var,
                  font=("TkDefaultFont", self.BASE_FONT_SIZE + 9, "bold"),
                  foreground="#b03000").pack(anchor="w", pady=(4, 8))
        self.predict_detail_var = tk.StringVar(value="请先在“3 模型训练与评估”"
                                                     "页训练模型，或加载已保存的模型。")
        ttk.Label(right, textvariable=self.predict_detail_var,
                  wraplength=460, justify="left").pack(anchor="w")
        ttk.Separator(right).pack(fill="x", pady=10)
        ttk.Label(right, text="⚠ " + DISCLAIMER, wraplength=460,
                  foreground="#b00000", justify="left").pack(anchor="w")

    # ---------------------------------------------------- 页5 实验记录与报告
    def _build_tab_report(self):
        tab = self.tab_report
        top = ttk.Frame(tab)
        top.pack(fill="x")
        ttk.Button(top, text="导出实验报告", style="Big.TButton",
                   command=self.on_export_report).pack(side="left", padx=4)
        ttk.Button(top, text="清空实验记录", style="Big.TButton",
                   command=self.on_clear_experiments).pack(side="left",
                                                           padx=4)
        ttk.Label(top, text="每次训练自动记录配置与指标，便于优化对比。",
                  foreground="#666666").pack(side="left", padx=12)

        table_frame = ttk.Frame(tab)
        table_frame.pack(fill="both", expand=True, pady=(8, 0))
        cols = ("时间", "算法", "实现", "特征", "划分", "种子",
                "K值", "树深", "验证R²", "验证MAE", "验证MSE")
        self.exp_tree = ttk.Treeview(table_frame, columns=cols,
                                     show="headings")
        widths = (150, 110, 80, 190, 100, 60, 55, 55, 90, 95, 95)
        for c, w in zip(cols, widths):
            self.exp_tree.heading(c, text=c)
            self.exp_tree.column(c, width=w, anchor="center")
        vsb = ttk.Scrollbar(table_frame, command=self.exp_tree.yview)
        self.exp_tree.configure(yscrollcommand=vsb.set)
        self.exp_tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

    # ------------------------------------------------------------------ 日志
    def log(self, message):
        stamp = datetime.now().strftime("%H:%M:%S")
        line = "[%s] %s\n" % (stamp, message)
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _log_env_banner(self):
        self.log("欢迎使用「%s」。" % APP_TITLE)
        if HAVE_SKLEARN:
            self.log("检测到 scikit-learn：使用完整模式训练模型。")
        else:
            self.log("未检测到 scikit-learn：自动进入纯 Python 降级模式，"
                     "线性回归（最小二乘）、K近邻回归、决策树回归均由内置"
                     "纯 Python 代码实现，功能不受影响。")
        if not HAVE_MATPLOTLIB:
            self.log("未检测到 matplotlib：图表将使用简化 Canvas 散点图。")
        if not HAVE_JOBLIB:
            self.log("未检测到 joblib：纯 Python 模型将以 JSON 格式保存。")
        self.log("已自动加载内置匿名合成数据 %d 条。本程序不联网、不上传数据。"
                 % len(self.rows))

    # -------------------------------------------------------------- 数据操作
    def _refresh_data_table(self, bad_indices=None):
        bad_indices = bad_indices or set()
        self.data_tree.delete(*self.data_tree.get_children())
        for i, row in enumerate(self.rows):
            values = [i + 1] + ["" if v is None else v for v in row]
            tags = ("bad",) if i in bad_indices else ()
            self.data_tree.insert("", "end", iid=str(i),
                                  values=values, tags=tags)
        self.data_status_var.set("当前数据：%d 条（列：%s）"
                                 % (len(self.rows), "、".join(COLUMNS)))

    def on_import_csv(self):
        path = filedialog.askopenfilename(
            title="导入CSV数据", filetypes=[("CSV 文件", "*.csv"),
                                            ("所有文件", "*.*")])
        if not path:
            return
        try:
            rows, info = load_csv_rows(path)
        except Exception as exc:
            messagebox.showerror("导入失败", str(exc))
            self.log("导入失败：%s" % exc)
            return
        replace = messagebox.askyesno(
            "导入方式", "选“是”替换当前数据，选“否”追加到当前数据末尾。")
        if replace:
            self.rows = rows
        else:
            self.rows.extend(rows)
        self._refresh_data_table()
        self.split_result = None
        self.log("导入 %s：%s当前共 %d 条。划分结果已失效，请重新划分。"
                 % (os.path.basename(path), info, len(self.rows)))

    def _row_dialog(self, title, initial=None):
        """弹出添加/修改行对话框，返回 4 个 float（或 None 取消）。"""
        dlg = tk.Toplevel(self.root)
        dlg.title(title)
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.resizable(False, False)
        entries = []
        for i, col in enumerate(COLUMNS):
            ttk.Label(dlg, text=col + "：").grid(row=i, column=0,
                                                 sticky="e", padx=8, pady=6)
            var = tk.StringVar(value="" if initial is None or
                               initial[i] is None else str(initial[i]))
            ttk.Entry(dlg, textvariable=var, width=12,
                      justify="center").grid(row=i, column=1,
                                             padx=8, pady=6)
            entries.append(var)
        result = {"row": None}

        def on_ok():
            row = [_parse_float(v.get()) for v in entries]
            if any(v is None for v in row):
                messagebox.showwarning("输入不完整",
                                       "四个数值都必须填写有效数字。",
                                       parent=dlg)
                return
            result["row"] = row
            dlg.destroy()

        btns = ttk.Frame(dlg)
        btns.grid(row=len(COLUMNS), column=0, columnspan=2, pady=8)
        ttk.Button(btns, text="确定", command=on_ok).pack(side="left", padx=6)
        ttk.Button(btns, text="取消",
                   command=dlg.destroy).pack(side="left", padx=6)
        dlg.wait_window()
        return result["row"]

    def on_add_row(self):
        row = self._row_dialog("添加数据行")
        if row is None:
            return
        self.rows.append(row)
        self._refresh_data_table()
        self.split_result = None
        self.log("添加 1 行数据：%s。" % row)

    def on_edit_row(self):
        sel = self.data_tree.selection()
        if not sel:
            messagebox.showinfo("提示", "请先在表格中选中要修改的行。")
            return
        idx = int(sel[0])
        row = self._row_dialog("修改第 %d 行" % (idx + 1), self.rows[idx])
        if row is None:
            return
        self.rows[idx] = row
        self._refresh_data_table()
        self.split_result = None
        self.log("修改第 %d 行为：%s。" % (idx + 1, row))

    def on_delete_rows(self):
        sel = self.data_tree.selection()
        if not sel:
            messagebox.showinfo("提示", "请先在表格中选中要删除的行。")
            return
        idxs = sorted((int(s) for s in sel), reverse=True)
        if not messagebox.askyesno("确认删除",
                                   "确定删除选中的 %d 行数据吗？" % len(idxs)):
            return
        for i in idxs:
            del self.rows[i]
        self._refresh_data_table()
        self.split_result = None
        self.log("删除 %d 行数据，剩余 %d 条。" % (len(idxs), len(self.rows)))

    def on_check_data(self):
        issues, bad = check_rows(self.rows)
        self._refresh_data_table(bad)
        if not issues:
            messagebox.showinfo("检查数据", "未发现缺失值或异常值，数据质量良好！")
            self.log("数据检查：%d 条数据全部正常。" % len(self.rows))
        else:
            preview = "\n".join(issues[:12])
            if len(issues) > 12:
                preview += "\n……（共 %d 个问题）" % len(issues)
            messagebox.showwarning(
                "检查数据",
                "发现 %d 个问题（问题行已在表格中标红）：\n\n%s\n\n"
                "可单击“剔除缺失/异常行”清洗数据。" % (len(issues), preview))
            self.log("数据检查：发现 %d 个问题，涉及 %d 行。"
                     % (len(issues), len(bad)))

    def on_drop_bad_rows(self):
        cleaned, dropped = clean_rows(self.rows)
        if dropped == 0:
            messagebox.showinfo("数据清洗", "没有需要剔除的行。")
            return
        if not messagebox.askyesno("数据清洗",
                                   "将剔除 %d 行缺失/异常数据，保留 %d 行。继续吗？"
                                   % (dropped, len(cleaned))):
            return
        self.rows = cleaned
        self._refresh_data_table()
        self.split_result = None
        self.log("数据清洗完成：剔除 %d 行，保留 %d 行。" % (dropped, len(cleaned)))

    def on_export_clean_csv(self):
        cleaned, dropped = clean_rows(self.rows)
        if not cleaned:
            messagebox.showwarning("导出失败", "清洗后没有可导出的数据。")
            return
        path = filedialog.asksaveasfilename(
            title="导出清洗后CSV", defaultextension=".csv",
            initialfile="身高数据_清洗后.csv",
            filetypes=[("CSV 文件", "*.csv")])
        if not path:
            return
        save_csv_rows(path, cleaned)
        self.log("导出清洗后数据 %d 条（剔除 %d 条问题数据）→ %s"
                 % (len(cleaned), dropped, path))
        messagebox.showinfo("导出成功", "已导出 %d 条数据到：\n%s"
                            % (len(cleaned), path))

    def on_restore_builtin(self):
        if not messagebox.askyesno("恢复内置数据",
                                   "将丢弃当前数据并恢复 40 条内置示例数据，继续吗？"):
            return
        self.rows = generate_builtin_data()
        self._refresh_data_table()
        self.split_result = None
        self.log("已恢复内置示例数据 %d 条。" % len(self.rows))

    # -------------------------------------------------------------- 数据划分
    def _read_split_params(self):
        try:
            tr = float(self.var_train_ratio.get())
            va = float(self.var_val_ratio.get())
            te = float(self.var_test_ratio.get())
            seed = int(float(self.var_seed.get()))
        except ValueError:
            raise ValueError("比例与随机种子必须是数字。")
        if tr <= 0:
            raise ValueError("训练集比例必须大于 0。")
        if va < 0 or te < 0:
            raise ValueError("验证/测试比例不能为负数。")
        return tr, va, te, seed

    def do_split(self, quiet=False):
        """按当前参数执行数据划分，返回 split 字典。"""
        tr, va, te, seed = self._read_split_params()
        rows = self.rows
        dropped = 0
        if self.var_drop_bad.get():
            rows, dropped = clean_rows(rows)
        if len(rows) < 5:
            raise ValueError("有效数据不足 5 条，无法划分，请先补充数据。")
        split = split_dataset(rows, tr, va, te, seed)
        split["dropped"] = dropped
        self.split_result = split
        info = ("总数据 %d 条（剔除问题行 %d 条）→ 训练集 %d 条 | "
                "验证集 %d 条 | 测试集 %d 条    "
                "实际比例 %.0f%% : %.0f%% : %.0f%%，随机种子 %d"
                % (len(rows) + dropped, dropped, len(split["train"]),
                   len(split["val"]), len(split["test"]),
                   split["ratios"][0] * 100, split["ratios"][1] * 100,
                   split["ratios"][2] * 100, seed))
        self.split_info_var.set(info)
        if not quiet:
            self.log("数据划分完成：" + info)
        return split

    def on_split(self):
        try:
            self.do_split()
        except ValueError as exc:
            messagebox.showerror("划分失败", str(exc))

    def on_export_split(self):
        if self.split_result is None:
            try:
                self.do_split()
            except ValueError as exc:
                messagebox.showerror("划分失败", str(exc))
                return
        path = filedialog.asksaveasfilename(
            title="导出划分结果（将生成 _train/_val/_test 三个文件）",
            defaultextension=".csv", initialfile="身高数据.csv",
            filetypes=[("CSV 文件", "*.csv")])
        if not path:
            return
        base = os.path.splitext(path)[0]
        written = []
        for name, key in (("train", "train"), ("val", "val"),
                          ("test", "test")):
            rows = self.split_result[key]
            if rows:
                p = "%s_%s.csv" % (base, name)
                save_csv_rows(p, rows)
                written.append(os.path.basename(p))
        self.log("导出划分结果：%s" % "、".join(written))
        messagebox.showinfo("导出成功", "已生成文件：\n" + "\n".join(written))

    # -------------------------------------------------------------- 模型训练
    def _selected_features(self):
        return [n for n in FEATURES if self.feature_vars[n].get()]

    def _selected_algorithms(self):
        return [n for n in ALGORITHMS if self.algo_vars[n].get()]

    def on_start_training(self):
        if self.train_thread and self.train_thread.is_alive():
            messagebox.showinfo("提示", "训练正在进行中。")
            return
        features = self._selected_features()
        algos = self._selected_algorithms()
        if not features:
            messagebox.showwarning("参数错误", "请至少勾选一个特征。")
            return
        if not algos:
            messagebox.showwarning("参数错误", "请至少勾选一种算法。")
            return
        try:
            k = int(float(self.var_k.get()))
            depth = int(float(self.var_depth.get()))
            if k < 1 or depth < 1:
                raise ValueError
        except ValueError:
            messagebox.showwarning("参数错误", "K 值与最大深度必须是正整数。")
            return
        try:
            if self.split_result is None:
                self.log("尚未划分数据，先按当前划分参数自动执行划分。")
            split = self.do_split(quiet=True)
        except ValueError as exc:
            messagebox.showerror("无法训练", str(exc))
            return

        params = {"k": k, "max_depth": depth}
        cfg = {"algos": algos, "features": features, "params": params,
               "split": split,
               "ratios": split["ratios"], "seed": split["seed"],
               "dropped": split.get("dropped", 0)}
        self.stop_event.clear()
        self.progress.configure(value=0, maximum=len(algos))
        self.btn_train.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.train_status_var.set("训练中…")
        backend = "scikit-learn" if HAVE_SKLEARN else "纯Python降级模式"
        self.log("开始训练：算法=%s；特征=%s；K=%d；树深=%d；实现=%s。"
                 % ("、".join(algos), "、".join(features), k, depth, backend))
        self.train_thread = threading.Thread(target=self._train_worker,
                                             args=(cfg,), daemon=True)
        self.train_thread.start()

    def on_stop_training(self):
        if self.train_thread and self.train_thread.is_alive():
            self.stop_event.set()
            self.log("已请求停止训练……")

    def _post(self, kind, payload=None):
        with self.msg_lock:
            self.msg_queue.append((kind, payload))

    def _train_worker(self, cfg):
        """后台训练线程：不直接操作任何 Tk 控件，只往消息队列发消息。"""
        try:
            for i, algo in enumerate(cfg["algos"]):
                if self.stop_event.is_set():
                    self._post("log", "训练已停止（完成 %d/%d 个模型）。"
                               % (i, len(cfg["algos"])))
                    break
                self._post("log", "正在训练：%s ……" % algo)
                t0 = time.time()
                bundle = train_bundle(algo, cfg["params"], cfg["features"],
                                      cfg["split"],
                                      prefer_sklearn=True)
                elapsed = time.time() - t0
                record = {
                    "时间": bundle.trained_at, "算法": algo,
                    "实现": bundle.backend, "特征": "、".join(cfg["features"]),
                    "划分": "%.0f:%.0f:%.0f" % tuple(r * 100 for r
                                                     in cfg["ratios"]),
                    "种子": cfg["seed"],
                    "K值": cfg["params"]["k"],
                    "树深": cfg["params"]["max_depth"],
                    "剔除异常": cfg["dropped"],
                    "验证R2": round(bundle.metrics_val.get("R2", 0), 4),
                    "验证MAE": round(bundle.metrics_val.get("MAE", 0), 3),
                    "验证MSE": round(bundle.metrics_val.get("MSE", 0), 3),
                    "测试R2": round(bundle.metrics_test.get("R2", 0), 4)
                             if bundle.metrics_test else "",
                    "测试MAE": round(bundle.metrics_test.get("MAE", 0), 3)
                              if bundle.metrics_test else "",
                }
                self._post("trained", (bundle, record))
                self._post("log", "%s 训练完成（%.2f 秒，%s 实现）："
                                  "验证集 R²=%.4f，MAE=%.2f cm，MSE=%.2f。"
                           % (algo, elapsed, bundle.backend,
                              bundle.metrics_val["R2"],
                              bundle.metrics_val["MAE"],
                              bundle.metrics_val["MSE"]))
                self._post("progress", i + 1)
                time.sleep(0.15)   # 让进度条变化对学生可见
        except Exception as exc:
            self._post("log", "训练出错：%s" % exc)
        finally:
            self._post("done", None)

    def _poll_queue(self):
        """主线程定时器：取出后台消息并更新界面。"""
        with self.msg_lock:
            messages, self.msg_queue = self.msg_queue, []
        for kind, payload in messages:
            if kind == "log":
                self.log(payload)
            elif kind == "progress":
                self.progress.configure(value=payload)
            elif kind == "trained":
                bundle, record = payload
                self._register_model(bundle, record)
            elif kind == "done":
                self.btn_train.configure(state="normal")
                self.btn_stop.configure(state="disabled")
                self.train_status_var.set("完成" if not
                                          self.stop_event.is_set() else "已停止")
        self.root.after(100, self._poll_queue)

    def _register_model(self, bundle, record):
        """登记训练好的模型：更新对比表、实验记录、应用页下拉框。"""
        self.models[bundle.algo] = bundle
        self.experiments.append(record)

        for iid in self.result_tree.get_children():
            if self.result_tree.set(iid, "模型") == bundle.algo:
                self.result_tree.delete(iid)
        mv, mt = bundle.metrics_val, bundle.metrics_test
        self.result_tree.insert("", "end", values=(
            bundle.algo, bundle.backend,
            "%.4f" % mv["R2"], "%.2f" % mv["MAE"], "%.2f" % mv["MSE"],
            "%.4f" % mt["R2"] if mt else "—",
            "%.2f" % mt["MAE"] if mt else "—"))

        self.exp_tree.insert("", "end", values=(
            record["时间"], record["算法"], record["实现"], record["特征"],
            record["划分"], record["种子"], record["K值"], record["树深"],
            record["验证R2"], record["验证MAE"], record["验证MSE"]))

        self._update_apply_combo(select=bundle.algo)
        self._plot_bundle(bundle)

    def _update_apply_combo(self, select=None):
        names = list(self.models.keys())
        self.apply_model_combo.configure(values=names)
        if select:
            self.apply_model_var.set(select)
        elif names and not self.apply_model_var.get():
            self.apply_model_var.set(names[0])

    # ------------------------------------------------------------------ 绘图
    def _plot_selected_model(self):
        sel = self.result_tree.selection()
        if not sel:
            return
        algo = self.result_tree.set(sel[0], "模型")
        bundle = self.models.get(algo)
        if bundle:
            self._plot_bundle(bundle)

    def _plot_bundle(self, bundle):
        y_true, y_pred = bundle.val_true, bundle.val_pred
        if not y_true:
            return
        title = "%s（验证集，%s 实现）" % (bundle.algo, bundle.backend)
        if self._plot_mode == "matplotlib":
            self._plot_matplotlib(y_true, y_pred, title)
        else:
            self._plot_canvas(y_true, y_pred, title)

    def _plot_matplotlib(self, y_true, y_pred, title):
        ax1, ax2 = self.ax_scatter, self.ax_resid
        ax1.clear()
        ax2.clear()
        lo = min(min(y_true), min(y_pred)) - 2
        hi = max(max(y_true), max(y_pred)) + 2
        ax1.scatter(y_true, y_pred, s=46, color="#1f77b4",
                    edgecolors="white", zorder=3)
        ax1.plot([lo, hi], [lo, hi], "r--", linewidth=1.4,
                 label="理想线 y=x")
        ax1.set_xlabel("真实身高 (cm)")
        ax1.set_ylabel("预测身高 (cm)")
        ax1.set_title("真实值—预测值：" + title, fontsize=11)
        ax1.legend(fontsize=9)
        ax1.grid(alpha=0.3)

        residuals = [p - t for t, p in zip(y_true, y_pred)]
        ax2.scatter(y_true, residuals, s=46, color="#ff7f0e",
                    edgecolors="white", zorder=3)
        ax2.axhline(0, color="red", linestyle="--", linewidth=1.4)
        ax2.set_xlabel("真实身高 (cm)")
        ax2.set_ylabel("残差 = 预测 − 真实 (cm)")
        ax2.set_title("残差图（越靠近 0 越好）", fontsize=11)
        ax2.grid(alpha=0.3)
        self._plot_canvas_widget.draw_idle()

    def _plot_canvas(self, y_true, y_pred, title):
        """无 matplotlib 时的简化散点图（tk.Canvas 绘制）。"""
        residuals = [p - t for t, p in zip(y_true, y_pred)]

        def draw(canvas, xs, ys, x_label, y_label, head, diagonal, zero_line):
            canvas.delete("all")
            w = max(canvas.winfo_width(), 320)
            h = max(canvas.winfo_height(), 240)
            ml, mr, mt_, mb = 62, 16, 34, 44          # 边距
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            if diagonal:
                lo = min(x_min, y_min) - 2
                hi = max(x_max, y_max) + 2
                x_min = y_min = lo
                x_max = y_max = hi
            else:
                pad_x = (x_max - x_min) * 0.08 or 1.0
                pad_y = (y_max - y_min) * 0.15 or 1.0
                x_min, x_max = x_min - pad_x, x_max + pad_x
                y_min, y_max = min(y_min - pad_y, -1), max(y_max + pad_y, 1)

            def px(v):
                return ml + (v - x_min) / (x_max - x_min) * (w - ml - mr)

            def py(v):
                return h - mb - (v - y_min) / (y_max - y_min) * (h - mt_ - mb)

            canvas.create_rectangle(ml, mt_, w - mr, h - mb,
                                    outline="#999999")
            canvas.create_text(w / 2, 14, text=head,
                               font=("TkDefaultFont", 12, "bold"))
            canvas.create_text(w / 2, h - 12, text=x_label,
                               font=("TkDefaultFont", 11))
            canvas.create_text(16, h / 2, text=y_label, angle=90,
                               font=("TkDefaultFont", 11))
            for frac in (0.0, 0.5, 1.0):
                xv = x_min + frac * (x_max - x_min)
                yv = y_min + frac * (y_max - y_min)
                canvas.create_text(px(xv), h - mb + 12, text="%.0f" % xv,
                                   font=("TkDefaultFont", 10))
                canvas.create_text(ml - 24, py(yv), text="%.0f" % yv,
                                   font=("TkDefaultFont", 10))
            if diagonal:
                canvas.create_line(px(x_min), py(y_min), px(x_max),
                                   py(y_max), fill="red", dash=(5, 3),
                                   width=2)
            if zero_line:
                canvas.create_line(ml, py(0), w - mr, py(0), fill="red",
                                   dash=(5, 3), width=2)
            for xv, yv in zip(xs, ys):
                x, y = px(xv), py(yv)
                canvas.create_oval(x - 5, y - 5, x + 5, y + 5,
                                   fill="#1f77b4", outline="white")

        self.root.update_idletasks()
        draw(self.canvas_scatter, y_true, y_pred,
             "真实身高(cm)", "预测(cm)",
             "真实—预测：" + title, diagonal=True, zero_line=False)
        draw(self.canvas_resid, y_true, residuals,
             "真实身高(cm)", "残差(cm)",
             "残差图（越靠近红线越好）", diagonal=False, zero_line=True)

    # -------------------------------------------------------------- 模型应用
    def _current_bundle(self):
        name = self.apply_model_var.get()
        return self.models.get(name)

    def on_predict(self):
        bundle = self._current_bundle()
        if bundle is None:
            messagebox.showwarning("提示", "请先训练或加载一个模型。")
            return
        values = {}
        for name in FEATURES:
            v = _parse_float(self.apply_entries[name].get())
            if v is None:
                messagebox.showwarning("输入错误",
                                       "%s 必须填写有效数字。" % name)
                return
            lo, hi = VALID_RANGE[name]
            if not (lo <= v <= hi):
                if not messagebox.askyesno(
                        "数值提醒",
                        "%s=%s 超出常见范围 [%s, %s]，预测可能不可靠。仍要继续吗？"
                        % (name, v, lo, hi)):
                    return
            values[name] = v
        try:
            x = [[values[name] for name in bundle.features]]
        except KeyError as exc:
            messagebox.showerror("特征不匹配",
                                 "该模型需要特征 %s。" % exc)
            return
        pred = bundle.predict(x)[0]
        band = bundle.error_band()
        self.predict_result_var.set("预测身高 ≈ %.1f cm" % pred)
        detail = ("误差参考：约 ±%.1f cm（该模型验证集 MAE）\n"
                  "所用模型：%s（%s 实现）\n"
                  "使用特征：%s\n模型说明：%s"
                  % (band, bundle.algo,
                     "scikit-learn" if bundle.backend == "sklearn"
                     else "纯Python",
                     "、".join(bundle.features), bundle.describe_model()))
        self.predict_detail_var.set(detail)
        self.log("模型应用：输入 %s → %s 预测身高 %.1f cm（±%.1f cm）。"
                 % ({k: values[k] for k in bundle.features},
                    bundle.algo, pred, band))

    def on_save_model(self):
        bundle = self._current_bundle()
        if bundle is None:
            if len(self.models) == 1:
                bundle = next(iter(self.models.values()))
            else:
                messagebox.showwarning("提示",
                                       "请先在“4 模型应用”页选择要保存的模型。")
                return
        default_ext = ".json" if bundle.backend == "pure" else (
            ".joblib" if HAVE_JOBLIB else ".pkl")
        path = filedialog.asksaveasfilename(
            title="保存模型", defaultextension=default_ext,
            initialfile="身高推断模型_%s%s" % (bundle.algo, default_ext),
            filetypes=[("模型文件", "*%s" % default_ext),
                       ("所有文件", "*.*")])
        if not path:
            return
        try:
            real_path = bundle.save(path)
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self.log("模型已保存（含特征列表、算法名称、评估指标）→ %s" % real_path)
        messagebox.showinfo("保存成功", "模型已保存到：\n%s" % real_path)

    def on_load_model(self):
        path = filedialog.askopenfilename(
            title="加载模型",
            filetypes=[("模型文件", "*.json *.joblib *.pkl"),
                       ("所有文件", "*.*")])
        if not path:
            return
        try:
            bundle = ModelBundle.load(path)
        except Exception as exc:
            messagebox.showerror("加载失败", str(exc))
            self.log("加载模型失败：%s" % exc)
            return
        name = "已加载·%s" % bundle.algo
        self.models[name] = bundle
        self._update_apply_combo(select=name)
        self.notebook.select(self.tab_apply)
        mv = bundle.metrics_val
        self.log("加载模型成功：%s（%s 实现，特征：%s%s），可直接推理。"
                 % (bundle.algo, bundle.backend, "、".join(bundle.features),
                    "，训练时验证 R²=%.4f" % mv["R2"] if mv else ""))

    # -------------------------------------------------------------- 报告导出
    def on_clear_experiments(self):
        if not self.experiments:
            return
        if not messagebox.askyesno("确认", "确定清空全部实验记录吗？"):
            return
        self.experiments.clear()
        self.exp_tree.delete(*self.exp_tree.get_children())
        self.log("已清空实验记录。")

    def _build_report_dict(self):
        best = None
        for rec in self.experiments:
            if best is None or rec["验证R2"] > best["验证R2"]:
                best = rec
        summary = ("共进行 %d 次实验。" % len(self.experiments))
        if best:
            summary += ("其中 %s（K=%s，树深=%s，特征：%s）验证集 R² 最高，"
                        "达到 %s，MAE 约 %s cm，可作为本项目的最终模型。"
                        % (best["算法"], best["K值"], best["树深"],
                           best["特征"], best["验证R2"], best["验证MAE"]))
        summary += ("通过调整算法、K 值、树深度、特征组合与划分比例，"
                    "可以观察指标变化，体会“数据质量与算法参数共同决定模型效果”。")
        split = self.split_result
        return {
            "报告标题": "身高推断机器学习项目实验报告",
            "生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "配套教材": "清华大学出版社《信息科技》八年级下册 第1单元第4节"
                        "《用机器学习解决问题》（P29—38）",
            "一_数据说明": {
                "数据量": len(self.rows),
                "特征列": FEATURES,
                "标签列": TARGET,
                "数据来源": "匿名合成/课堂测量数据，不包含姓名等身份信息",
                "合理范围": {k: list(v) for k, v in VALID_RANGE.items()},
            },
            "二_数据划分": ({
                "训练集": len(split["train"]),
                "验证集": len(split["val"]),
                "测试集": len(split["test"]),
                "比例": "%.0f%% : %.0f%% : %.0f%%"
                        % tuple(r * 100 for r in split["ratios"]),
                "随机种子": split["seed"],
                "划分前剔除问题行": split.get("dropped", 0),
            } if split else "尚未划分"),
            "三_运行环境": {
                "Python": sys.version.split()[0],
                "scikit-learn": "已安装" if HAVE_SKLEARN
                                else "未安装（使用纯Python降级实现）",
                "matplotlib": "已安装" if HAVE_MATPLOTLIB else "未安装",
                "joblib": "已安装" if HAVE_JOBLIB else "未安装",
            },
            "四_实验与优化记录": self.experiments,
            "五_小结": summary,
            "六_声明": DISCLAIMER + " 本工具不联网、不上传数据。",
        }

    def on_export_report(self):
        if not self.experiments:
            if not messagebox.askyesno("提示",
                                       "还没有实验记录，仍要导出空报告吗？"):
                return
        path = filedialog.asksaveasfilename(
            title="导出实验报告", defaultextension=".txt",
            initialfile="身高推断项目实验报告.txt",
            filetypes=[("文本报告", "*.txt"), ("JSON 报告", "*.json")])
        if not path:
            return
        report = self._build_report_dict()
        try:
            if path.endswith(".json"):
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(report, f, ensure_ascii=False, indent=2)
            else:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(self._format_report_txt(report))
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        self.log("实验报告已导出 → %s" % path)
        messagebox.showinfo("导出成功", "实验报告已保存到：\n%s" % path)

    @staticmethod
    def _format_report_txt(report):
        lines = []
        lines.append("=" * 64)
        lines.append(report["报告标题"])
        lines.append("生成时间：%s" % report["生成时间"])
        lines.append("配套教材：%s" % report["配套教材"])
        lines.append("=" * 64)

        d = report["一_数据说明"]
        lines.append("\n一、数据说明")
        lines.append("  数据量：%d 条" % d["数据量"])
        lines.append("  特征列：%s；标签列：%s"
                     % ("、".join(d["特征列"]), d["标签列"]))
        lines.append("  数据来源：%s" % d["数据来源"])

        lines.append("\n二、数据划分")
        s = report["二_数据划分"]
        if isinstance(s, dict):
            lines.append("  训练集 %d 条 / 验证集 %d 条 / 测试集 %d 条"
                         % (s["训练集"], s["验证集"], s["测试集"]))
            lines.append("  比例：%s；随机种子：%s；划分前剔除问题行：%s 条"
                         % (s["比例"], s["随机种子"], s["划分前剔除问题行"]))
        else:
            lines.append("  " + s)

        lines.append("\n三、运行环境")
        for k, v in report["三_运行环境"].items():
            lines.append("  %s：%s" % (k, v))

        lines.append("\n四、实验与优化记录（按时间顺序）")
        if report["四_实验与优化记录"]:
            for i, rec in enumerate(report["四_实验与优化记录"], 1):
                lines.append("  实验%d [%s] %s（%s 实现）"
                             % (i, rec["时间"], rec["算法"], rec["实现"]))
                lines.append("        特征：%s；划分 %s；种子 %s；"
                             "K=%s；树深=%s；剔除问题行 %s 条"
                             % (rec["特征"], rec["划分"], rec["种子"],
                                rec["K值"], rec["树深"],
                                rec.get("剔除异常", 0)))
                extra = ""
                if rec.get("测试R2") != "":
                    extra = "；测试集 R²=%s，MAE=%s" % (rec["测试R2"],
                                                        rec["测试MAE"])
                lines.append("        验证集 R²=%s，MAE=%s，MSE=%s%s"
                             % (rec["验证R2"], rec["验证MAE"],
                                rec["验证MSE"], extra))
        else:
            lines.append("  （无）")

        lines.append("\n五、小结")
        lines.append("  " + report["五_小结"])
        lines.append("\n六、声明")
        lines.append("  " + report["六_声明"])
        lines.append("")
        return "\n".join(lines)

    # -------------------------------------------------------------- 其他功能
    def on_reset(self):
        if not messagebox.askyesno(
                "重置工作台",
                "将恢复内置数据、清空划分结果/模型/实验记录/日志。继续吗？"):
            return
        if self.train_thread and self.train_thread.is_alive():
            self.stop_event.set()
        self.rows = generate_builtin_data()
        self.split_result = None
        self.models.clear()
        self.experiments.clear()
        self._refresh_data_table()
        self.split_info_var.set("尚未划分。设置比例后单击“执行划分”。")
        self.result_tree.delete(*self.result_tree.get_children())
        self.exp_tree.delete(*self.exp_tree.get_children())
        self.apply_model_combo.configure(values=[])
        self.apply_model_var.set("")
        self.predict_result_var.set("——")
        self.predict_detail_var.set("请先训练或加载模型。")
        self.progress.configure(value=0)
        self.train_status_var.set("待命")
        self.var_train_ratio.set("6")
        self.var_val_ratio.set("2")
        self.var_test_ratio.set("2")
        self.var_seed.set("42")
        self.var_k.set("5")
        self.var_depth.set("4")
        if self._plot_mode == "matplotlib":
            self.ax_scatter.clear()
            self.ax_resid.clear()
            self._plot_canvas_widget.draw_idle()
        else:
            self.canvas_scatter.delete("all")
            self.canvas_resid.delete("all")
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        self._log_env_banner()
        self.log("工作台已重置。")

    def on_show_help(self):
        win = tk.Toplevel(self.root)
        win.title("使用说明")
        win.geometry("760x600")
        text = tk.Text(win, wrap="word",
                       font=("TkDefaultFont", self.BASE_FONT_SIZE))
        vsb = ttk.Scrollbar(win, command=text.yview)
        text.configure(yscrollcommand=vsb.set)
        text.insert("1.0", HELP_TEXT)
        text.configure(state="disabled")
        text.pack(side="left", fill="both", expand=True, padx=(8, 0),
                  pady=8)
        vsb.pack(side="right", fill="y", pady=8)
        ttk.Button(win, text="关闭", command=win.destroy).pack(pady=4)

    def on_show_about(self):
        messagebox.showinfo(
            "关于",
            APP_TITLE + "\n\n配套清华大学出版社《信息科技》八年级下册\n"
            "第1单元第4节《用机器学习解决问题》（P29—38）\n\n"
            "本程序不联网、不上传数据、不保存身份信息。\n" + DISCLAIMER)

    def on_close(self):
        if self.train_thread and self.train_thread.is_alive():
            self.stop_event.set()
            self.train_thread.join(timeout=2.0)
        self.root.destroy()


def launch_gui():
    root = tk.Tk()
    WorkbenchApp(root)
    root.mainloop()


# ===========================================================================
# 入口
# ===========================================================================
def main(argv):
    if "--selftest" in argv:
        return run_selftest()
    if not HAVE_TK:
        print("错误：当前 Python 缺少 tkinter，无法启动图形界面。")
        print("Ubuntu/Debian 可执行：sudo apt-get install python3-tk")
        print("也可先运行自检验证核心功能：python3 %s --selftest"
              % os.path.basename(__file__))
        return 1
    launch_gui()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
