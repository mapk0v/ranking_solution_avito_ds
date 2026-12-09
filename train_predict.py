from __future__ import annotations

import argparse
from pathlib import Path
import gc
import re

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

KEYS = ["search_id", "item_id"]
NUMERIC_BASE = [
    "day", "pctr", "price", "item_age_days", "user_known",
    "user_history_present", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_item_hours_since_view",
    "user_logcat_view_share_7d", "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
]
CAT_BASE = ["category", "location_id"]


def _text_tokens(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return re.findall(r"[\w]+", str(value).lower(), flags=re.UNICODE)


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=frame.index)
    for col in NUMERIC_BASE:
        x[col] = pd.to_numeric(frame[col], errors="coerce") if col in frame else np.nan

    # Категориальные коды передаются LightGBM как строки-категории
    for col in CAT_BASE:
        x[col] = frame[col].astype("string").fillna("__NA__").astype("category")

    # Простые текстовые признаки запроса и заголовка
    q_tokens = frame["query"].map(_text_tokens)
    t_tokens = frame["title"].map(_text_tokens)
    x["query_len"] = q_tokens.map(len).astype("float32")
    x["title_len"] = t_tokens.map(len).astype("float32")
    x["query_unique_tokens"] = q_tokens.map(lambda z: len(set(z))).astype("float32")
    x["title_unique_tokens"] = t_tokens.map(lambda z: len(set(z))).astype("float32")
    x["query_title_overlap"] = [
        len(set(q) & set(t)) / max(1, len(set(q))) for q, t in zip(q_tokens, t_tokens)
    ]
    x["title_has_hidden"] = frame["title"].fillna("").str.contains("скрыто", case=False).astype("int8")

    for col in ["price", "item_age_days", "user_views_7d", "user_item_views_7d",
                "user_logcat_views_7d", "user_logcat_median_view_price_7d"]:
        x[f"log1p_{col}"] = np.log1p(x[col].clip(lower=0))

    grp = frame.groupby("search_id", sort=False)
    x["search_size"] = grp["item_id"].transform("size").astype("float32")
    for col in ["pctr", "price", "item_age_days", "user_views_7d"]:
        s = pd.to_numeric(frame[col], errors="coerce")
        g = s.groupby(frame["search_id"], sort=False)
        mean = g.transform("mean")
        std = g.transform("std").replace(0, np.nan)
        x[f"{col}_group_mean"] = mean
        x[f"{col}_group_std"] = std
        x[f"{col}_group_z"] = (s - mean) / std
        x[f"{col}_group_rank"] = g.rank(method="average", pct=True, ascending=False)
        x[f"{col}_minus_group_mean"] = s - mean

    x["pctr_group_max"] = grp["pctr"].transform("max")
    x["pctr_minus_group_max"] = frame["pctr"] - x["pctr_group_max"]
    x["price_group_median"] = grp["price"].transform("median")
    x["price_vs_group_median"] = np.log1p(frame["price"].clip(lower=0)) - np.log1p(x["price_group_median"].clip(lower=0))
    return x.replace([np.inf, -np.inf], np.nan)


def ndcg_at_10(y_true: np.ndarray, y_score: np.ndarray, groups: pd.Series) -> float:
    data = pd.DataFrame({"group": groups.to_numpy(), "y": y_true, "score": y_score})
    discounts = 1.0 / np.log2(np.arange(2, 12))
    values = []
    for _, g in data.groupby("group", sort=False):
        ideal = np.sort(g.y.to_numpy())[::-1][:10]
        if not np.any(ideal > 0):
            continue
        actual = g.sort_values("score", ascending=False, kind="mergesort").y.to_numpy()[:10]
        dcg = np.sum(actual * discounts[:len(actual)])
        idcg = np.sum(ideal * discounts[:len(ideal)])
        if idcg > 0:
            values.append(dcg / idcg)
    return float(np.mean(values)) if values else 0.0


def read_data(path: Path, train: bool) -> pd.DataFrame:
    dtype = {"search_id": "string", "item_id": "string", "query": "string", "title": "string"}
    data = pd.read_csv(path, compression="infer", dtype=dtype, keep_default_na=True)
    required = set(KEYS + NUMERIC_BASE + CAT_BASE + ["query", "title"])
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"В {path} отсутствуют колонки: {sorted(missing)}")
    if train and "target" not in data:
        raise ValueError("В train-файле отсутствует target")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("train.csv.gz"))
    parser.add_argument("--test", type=Path, default=Path("test.csv.gz"))
    parser.add_argument("--sample", type=Path, default=Path("sample_submission.csv"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--iterations", type=int, default=900)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Чтение обучающей и тестовой выборок...")
    train = read_data(args.train, train=True)
    test = read_data(args.test, train=False)
    y = train["target"].astype("float32").to_numpy()

    print("Построение признаков...")
    x_train = make_features(train)
    x_test = make_features(test)
    # Гарантируем одинаковые категории в train и test.
    for col in CAT_BASE:
        categories = x_train[col].cat.categories.union(x_test[col].cat.categories)
        x_train[col] = x_train[col].cat.set_categories(categories)
        x_test[col] = x_test[col].cat.set_categories(categories)

    del train
    gc.collect()
    model = LGBMRegressor(
        objective="regression", n_estimators=args.iterations, learning_rate=0.045,
        num_leaves=63, max_depth=-1, min_child_samples=80,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
        reg_alpha=0.1, reg_lambda=2.0, max_bin=255,
        random_state=args.seed, n_jobs=-1, verbosity=-1,
    )
    print(f"Обучение LightGBM: {x_train.shape[0]:,} строк, {x_train.shape[1]} признаков...")
    model.fit(x_train, y, categorical_feature=CAT_BASE, callbacks=[log_evaluation(100)])

    print("Расчёт прогнозов...")
    scores = model.predict(x_test, num_threads=-1)
    sample = pd.read_csv(args.sample, dtype={"search_id": "string", "item_id": "string"})
    if set(sample.columns) != set(KEYS + ["score"]):
        raise ValueError("В sample_submission.csv должны быть search_id,item_id,score")
    predictions = test[KEYS].copy()
    predictions["score"] = scores.astype("float64")
    # Сохраняем ровно исходный набор пар и исходный порядок sample_submission.
    result = sample[KEYS].merge(predictions, on=KEYS, how="left", sort=False, validate="one_to_one")
    if result["score"].isna().any() or not np.isfinite(result["score"].to_numpy()).all():
        raise ValueError("Не удалось получить конечный прогноз для каждой пары из sample")
    result.to_csv(args.output, index=False)
    print(f"Готово: {args.output} ({len(result):,} строк)")
    print("Важность признаков (топ-15):")
    print(pd.Series(model.feature_importances_, index=x_train.columns).sort_values(ascending=False).head(15).to_string())


if __name__ == "__main__":
    main()
