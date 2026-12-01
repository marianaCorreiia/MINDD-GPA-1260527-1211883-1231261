"""Machine-learning day-ahead forecasts for MINDD Project 2, Task 3."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "task3_outputs"
SERIES_PATH = HERE / "hourly_series_task1.csv"
WEATHER_PATH = HERE / "daily_weather_task1.csv"
PROTOCOL_PATH = HERE / "protocol_task1.json"
TASK2_DIR = HERE / "task2_outputs"

LEVELS = ("Network", "Nanhu", "Tongxiang", "Xiuzhou")
DISTRICTS = ("Nanhu", "Tongxiang", "Xiuzhou")
LAGS = (24, 48, 72, 168, 336)
REGULAR_FROM = pd.Timestamp("2020-04-01")
TASK2_MODELS = {
    "Network": ("SARIMA (D=24)", "preds_task2_sarima_d24.csv"),
    "Nanhu": ("ETS(A,N,A)", "preds_task2_etsana.csv"),
    "Tongxiang": ("SARIMA (D=24)", "preds_task2_sarima_d24.csv"),
    "Xiuzhou": ("SARIMAX cal", "preds_task2_sarimax_cal.csv"),
}
BASELINE_FILE = "preds_task2_mediahora-7d.csv"
REFERENCE_MASE = {
    "MediaHora-7d": {"Network": 0.825, "Nanhu": 0.639, "Tongxiang": 0.834, "Xiuzhou": 0.890},
    "Task2: SARIMA (D=24)": {"Network": 0.774, "Tongxiang": 0.779},
    "Task2: ETS(A,N,A)": {"Nanhu": 0.616},
    "Task2: SARIMAX cal": {"Xiuzhou": 0.835},
}


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    hourly = pd.read_csv(SERIES_PATH, parse_dates=["hour"])
    hourly = hourly.set_index("hour").sort_index()
    if not hourly.index.is_unique or not hourly.index.equals(
        pd.date_range(hourly.index[0], hourly.index[-1], freq="h")
    ):
        raise ValueError("A série horária tem de ter um índice único e contínuo.")
    if not set(LEVELS).issubset(hourly.columns):
        raise ValueError(f"Colunas de níveis em falta: {set(LEVELS) - set(hourly.columns)}")

    weather = pd.read_csv(WEATHER_PATH, parse_dates=["date", "known_at"])
    weather["date"] = weather["date"].dt.normalize()
    weather["known_at"] = weather["known_at"].dt.normalize()
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    return hourly, weather, protocol


def holiday_dates(protocol: dict[str, Any]) -> set[pd.Timestamp]:
    days: set[pd.Timestamp] = set()
    for holiday in protocol["holidays"]:
        days.update(
            pd.date_range(holiday["from"], holiday["to"], freq="D").normalize()
        )
    return days


def make_feature_row(
    target_idx: int,
    level: str,
    values: dict[str, np.ndarray],
    calendar: pd.DataFrame,
    weather_lookup: dict[tuple[str, pd.Timestamp], tuple[float, float, float, pd.Timestamp]],
    holidays: set[pd.Timestamp],
) -> dict[str, float]:
    """Build features for one target hour, using observations available at its midnight origin."""
    origin_idx = (target_idx // 24) * 24
    horizon = target_idx - origin_idx + 1
    origin = calendar.index[origin_idx].normalize()
    target_time = calendar.index[target_idx]
    target_day = target_time.normalize()
    if any(target_idx - lag >= origin_idx for lag in LAGS):
        raise AssertionError(f"Um lag histórico ultrapassa a emissão em h={horizon}.")

    features: dict[str, float] = {
        "horizon": float(horizon),
        "horizon_sin": float(np.sin(2 * np.pi * horizon / 24)),
        "horizon_cos": float(np.cos(2 * np.pi * horizon / 24)),
        "hour_sin": float(np.sin(2 * np.pi * target_time.hour / 24)),
        "hour_cos": float(np.cos(2 * np.pi * target_time.hour / 24)),
        "dow_sin": float(np.sin(2 * np.pi * target_time.day_of_week / 7)),
        "dow_cos": float(np.cos(2 * np.pi * target_time.day_of_week / 7)),
        "is_weekend": float(target_time.day_of_week >= 5),
        "is_holiday": float(calendar["is_holiday"].iloc[target_idx]),
        "is_makeup_workday": float(calendar["is_makeup_workday"].iloc[target_idx]),
        "day_before_holiday": float(target_day + pd.Timedelta(days=1) in holidays),
        "day_after_holiday": float(target_day - pd.Timedelta(days=1) in holidays),
    }

    y = values[level]
    for lag in LAGS:
        source_idx = target_idx - lag
        if source_idx >= origin_idx:
            raise AssertionError(f"Lag {lag}h leaks beyond issuance at h={horizon}.")
        features[f"own_lag_{lag}"] = float(y[source_idx])

    same_hour_7d = y[target_idx - np.arange(1, 8) * 24]
    same_hour_4w = y[target_idx - np.arange(1, 5) * 168]
    features["own_same_hour_7d_mean"] = float(same_hour_7d.mean())
    features["own_same_hour_4w_mean"] = float(same_hour_4w.mean())
    features["own_recent_7d_mean"] = float(y[origin_idx - 168 : origin_idx].mean())
    features["own_previous_7d_mean"] = float(y[origin_idx - 336 : origin_idx - 168].mean())
    features["own_recent_previous_7d_ratio"] = float(
        (features["own_recent_7d_mean"] + 1.0)
        / (features["own_previous_7d_mean"] + 1.0)
    )
    features["own_previous_24h_mean"] = float(y[origin_idx - 24 : origin_idx].mean())

    for other in LEVELS:
        if other == level:
            continue
        other_y = values[other]
        features[f"{other}_lag_24"] = float(other_y[target_idx - 24])
        features[f"{other}_lag_168"] = float(other_y[target_idx - 168])
        features[f"{other}_previous_24h_mean"] = float(
            other_y[origin_idx - 24 : origin_idx].mean()
        )
        features[f"{other}_previous_7d_mean"] = float(
            other_y[origin_idx - 168 : origin_idx].mean()
        )

    for offset in (1, 2):
        weather_day = target_day - pd.Timedelta(days=offset)
        if level == "Network":
            records = [weather_lookup[(district, weather_day)] for district in DISTRICTS]
            weather_values = np.asarray([record[:3] for record in records], dtype=float).mean(axis=0)
            known_at = max(record[3] for record in records)
        else:
            record = weather_lookup[(level, weather_day)]
            weather_values = np.asarray(record[:3], dtype=float)
            known_at = record[3]
        if known_at > origin:
            raise AssertionError(f"Weather {weather_day.date()} was not known at {origin.date()}.")
        for name, value in zip(("temp", "rh", "prec"), weather_values):
            features[f"weather_dminus{offset}_{name}"] = float(value)

    return features


def prepare_weather(
    weather: pd.DataFrame,
) -> dict[tuple[str, pd.Timestamp], tuple[float, float, float, pd.Timestamp]]:
    lookup = {}
    for row in weather.itertuples(index=False):
        lookup[(row.district, row.date)] = (
            float(row.temp),
            float(row.rh),
            float(row.prec),
            row.known_at,
        )
    return lookup


def make_samples(
    first_target: pd.Timestamp,
    stop_target: pd.Timestamp,
    level: str,
    values: dict[str, np.ndarray],
    calendar: pd.DataFrame,
    weather_lookup: dict[tuple[str, pd.Timestamp], tuple[float, float, float, pd.Timestamp]],
    holidays: set[pd.Timestamp],
) -> tuple[pd.DataFrame, np.ndarray, pd.DatetimeIndex, np.ndarray]:
    timestamps = calendar.index
    start_idx = timestamps.get_loc(first_target)
    stop_idx = timestamps.get_loc(stop_target)
    indices = np.arange(start_idx, stop_idx)
    if start_idx % 24 or stop_idx % 24:
        raise ValueError("Os limites dos exemplos têm de coincidir com a meia-noite.")

    feature_rows: list[dict[str, float]] = []
    labels = values[level][indices].copy()
    for target_idx in indices:
        features = make_feature_row(
            int(target_idx), level, values, calendar, weather_lookup, holidays
        )
        feature_rows.append(features)
    return pd.DataFrame(feature_rows), labels, timestamps[indices], indices


MODEL_GRIDS: dict[str, list[dict[str, Any]]] = {
    "Ridge": [{"alpha": alpha} for alpha in (0.1, 10.0, 100.0)],
    "HistGradientBoosting": [
        {
            "loss": "absolute_error",
            "learning_rate": 0.05,
            "max_iter": 100,
            "max_leaf_nodes": 7,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
        },
        {
            "loss": "absolute_error",
            "learning_rate": 0.05,
            "max_iter": 150,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
        },
        {
            "loss": "absolute_error",
            "learning_rate": 0.03,
            "max_iter": 200,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 40,
            "l2_regularization": 5.0,
        },
    ],
}

CALENDAR_FEATURES = {
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "is_holiday",
    "is_makeup_workday",
    "day_before_holiday",
    "day_after_holiday",
}
ABLATIONS = ("Sem calendário", "Sem agregados", "Sem meteorologia")


def estimator(model_name: str, params: dict[str, Any]):
    if model_name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(**params))
    if model_name == "HistGradientBoosting":
        return HistGradientBoostingRegressor(
            **params, early_stopping=False, random_state=42
        )
    raise ValueError(f"Modelo desconhecido: {model_name}")


def assert_no_future_value_leakage(
    values: dict[str, np.ndarray],
    calendar: pd.DataFrame,
    weather_lookup: dict[tuple[str, pd.Timestamp], tuple[float, float, float, pd.Timestamp]],
    holidays: set[pd.Timestamp],
    origin: pd.Timestamp,
) -> None:
    origin_idx = calendar.index.get_loc(origin)
    changed = {level: series.copy() for level, series in values.items()}
    for series in changed.values():
        series[origin_idx:] = 1_000_000.0
    for level in LEVELS:
        for horizon in range(1, 25):
            target_idx = origin_idx + horizon - 1
            before = make_feature_row(
                target_idx, level, values, calendar, weather_lookup, holidays
            )
            after = make_feature_row(
                target_idx, level, changed, calendar, weather_lookup, holidays
            )
            if before != after:
                raise AssertionError(
                    f"Os atributos de {level}, h={horizon}, mudaram ao alterar valores futuros."
                )


def predict_per_origin(model, features: pd.DataFrame) -> tuple[np.ndarray, float]:
    if len(features) % 24:
        raise ValueError("A previsão operacional tem de conter dias completos de 24 horas.")
    forecasts = []
    started = time.perf_counter()
    for start in range(0, len(features), 24):
        forecasts.append(np.asarray(model.predict(features.iloc[start : start + 24]), dtype=float))
    elapsed = time.perf_counter() - started
    return np.concatenate(forecasts), elapsed / (len(features) / 24) * 1000


def tune_model(
    model_name: str,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    train_times: pd.DatetimeIndex,
    inner_start: pd.Timestamp,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Choose parameters on the last 28 training days, before the outer validation fold."""
    inner_mask = train_times < inner_start
    x_inner_train = x_train.loc[inner_mask]
    y_inner_train = y_train[inner_mask]
    x_inner_valid = x_train.loc[~inner_mask]
    y_inner_valid = y_train[~inner_mask]
    if len(x_inner_train) == 0 or len(x_inner_valid) != 28 * 24:
        raise ValueError("A validação temporal interna não tem os 28 dias esperados.")

    candidates = []
    for candidate_idx, params in enumerate(MODEL_GRIDS[model_name], start=1):
        model = estimator(model_name, params)
        model.fit(x_inner_train, np.log1p(y_inner_train))
        predicted_log, _ = predict_per_origin(model, x_inner_valid)
        predicted = np.maximum(0.0, np.expm1(predicted_log))
        score = float(np.abs(y_inner_valid - predicted).mean())
        candidates.append(
            {
                "model": model_name,
                "candidate": candidate_idx,
                "inner_MAE": score,
                "params": params,
            }
        )
    best = min(candidates, key=lambda row: row["inner_MAE"])
    for row in candidates:
        row["selected"] = row is best
    return best["params"], candidates


def ablation_columns(columns: pd.Index, level: str, ablation: str) -> list[str]:
    if ablation == "Sem calendário":
        excluded = CALENDAR_FEATURES
    elif ablation == "Sem agregados":
        excluded = {f"{other}_" for other in LEVELS if other != level}
        return [col for col in columns if not any(col.startswith(prefix) for prefix in excluded)]
    elif ablation == "Sem meteorologia":
        return [col for col in columns if not col.startswith("weather_")]
    else:
        raise ValueError(f"Ablation desconhecida: {ablation}")
    return [col for col in columns if col not in excluded]


def load_comparison_predictions() -> pd.DataFrame:
    parts = []
    baseline = pd.read_csv(TASK2_DIR / BASELINE_FILE)
    baseline["origin"] = pd.to_datetime(baseline["origin"])
    baseline["timestamp"] = pd.to_datetime(baseline["timestamp"])
    baseline["comparison_model"] = "MediaHora-7d"
    parts.append(baseline)
    for level, (model_name, filename) in TASK2_MODELS.items():
        frame = pd.read_csv(TASK2_DIR / filename)
        frame["origin"] = pd.to_datetime(frame["origin"])
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        frame = frame.loc[frame["level"] == level].copy()
        if set(frame["model"]) != {model_name}:
            raise ValueError(f"Modelo inesperado em {filename}: {frame['model'].unique()}")
        frame["comparison_model"] = f"Task2: {model_name}"
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def calculate_mase_scales(
    values: dict[str, np.ndarray],
    timestamps: pd.DatetimeIndex,
    protocol: dict[str, Any],
) -> dict[tuple[str, str], float]:
    folds = protocol["splits"]["folds"]
    scales: dict[tuple[str, str], float] = {}
    for fold in folds:
        fold_name = fold["name"]
        val_start = pd.Timestamp(fold["validation"][0])
        train_stop_idx = timestamps.get_loc(val_start)
        scale_start_idx = timestamps.get_loc(pd.Timestamp(protocol["metrics"]["mase_scale_from"]))
        for level in LEVELS:
            y = values[level]
            scales[(fold_name, level)] = float(
                np.abs(
                    y[scale_start_idx + 24 : train_stop_idx]
                    - y[scale_start_idx : train_stop_idx - 24]
                ).mean()
            )
    return scales


def summarize_predictions(
    predictions: pd.DataFrame,
    scales: dict[tuple[str, str], float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_rows = []
    for (model, level, fold), group in predictions.groupby(
        ["comparison_model", "level", "fold"], sort=False
    ):
        error = group["y_true"].to_numpy(dtype=float) - group["y_pred"].to_numpy(dtype=float)
        mae = float(np.abs(error).mean())
        fold_rows.append(
            {
                "model": model,
                "level": level,
                "fold": fold,
                "MAE": mae,
                "RMSE": float(np.sqrt(np.mean(error**2))),
                "MASE": mae / scales[(fold, level)],
                "n_hours": len(group),
            }
        )
    by_fold = pd.DataFrame(fold_rows)

    global_rows = []
    for (model, level), group in predictions.groupby(
        ["comparison_model", "level"], sort=False
    ):
        error = group["y_true"].to_numpy(dtype=float) - group["y_pred"].to_numpy(dtype=float)
        fold_metrics = by_fold.loc[
            (by_fold["model"] == model) & (by_fold["level"] == level)
        ]
        global_rows.append(
            {
                "model": model,
                "level": level,
                "MAE": float(np.abs(error).mean()),
                "RMSE": float(np.sqrt(np.mean(error**2))),
                "MASE": float(fold_metrics["MASE"].mean()),
                "MASE_fold_std": float(fold_metrics["MASE"].std()),
                "folds": int(fold_metrics["fold"].nunique()),
                "n_hours": len(group),
            }
        )
    summary = pd.DataFrame(global_rows)

    peak_rows = []
    for (model, level, fold, origin), group in predictions.groupby(
        ["comparison_model", "level", "fold", "origin"], sort=False
    ):
        group = group.sort_values("h")
        actual = group["y_true"].to_numpy(dtype=float)
        predicted = group["y_pred"].to_numpy(dtype=float)
        peak_rows.append(
            {
                "model": model,
                "level": level,
                "fold": fold,
                "origin": origin,
                "peak_hit": float(abs(int(np.argmax(actual)) - int(np.argmax(predicted))) <= 1),
                "peak_value_MAE": float(abs(actual.max() - predicted.max())),
            }
        )
    peaks = pd.DataFrame(peak_rows)
    peak_summary = (
        peaks.groupby(["model", "level"], as_index=False)
        .agg(
            peak_hit=("peak_hit", "mean"),
            peak_value_MAE=("peak_value_MAE", "mean"),
        )
    )
    summary = (
        summary.merge(peak_summary, on=["model", "level"], how="left")
        .sort_values(["level", "MASE"])
        .reset_index(drop=True)
    )

    horizon_fold_rows = []
    for (model, level, fold, horizon), group in predictions.groupby(
        ["comparison_model", "level", "fold", "h"], sort=False
    ):
        error = group["y_true"].to_numpy(dtype=float) - group["y_pred"].to_numpy(dtype=float)
        mae = float(np.abs(error).mean())
        horizon_fold_rows.append(
            {
                "model": model,
                "level": level,
                "fold": fold,
                "h": int(horizon),
                "MAE": mae,
                "MSE": float(np.mean(error**2)),
                "MASE": mae / scales[(fold, level)],
                "n_hours": len(group),
            }
        )
    horizon_fold = pd.DataFrame(horizon_fold_rows)
    horizon_rows = []
    for (model, level, horizon), group in predictions.groupby(
        ["comparison_model", "level", "h"], sort=False
    ):
        error = group["y_true"].to_numpy(dtype=float) - group["y_pred"].to_numpy(dtype=float)
        fold_metrics = horizon_fold.loc[
            (horizon_fold["model"] == model)
            & (horizon_fold["level"] == level)
            & (horizon_fold["h"] == horizon)
        ]
        horizon_rows.append(
            {
                "model": model,
                "level": level,
                "h": int(horizon),
                "MAE": float(np.abs(error).mean()),
                "RMSE": float(np.sqrt(np.mean(error**2))),
                "MASE": float(fold_metrics["MASE"].mean()),
            }
        )
    by_horizon = pd.DataFrame(horizon_rows)
    return by_fold, summary, by_horizon, peaks


def paired_comparisons(
    predictions: pd.DataFrame,
    by_fold: pd.DataFrame,
    scales: dict[tuple[str, str], float],
) -> pd.DataFrame:
    daily_rows = []
    for (model, level, fold, origin), group in predictions.groupby(
        ["comparison_model", "level", "fold", "origin"], sort=False
    ):
        error = group["y_true"].to_numpy(dtype=float) - group["y_pred"].to_numpy(dtype=float)
        daily_rows.append(
            {
                "model": model,
                "level": level,
                "fold": fold,
                "origin": origin,
                "MASE_dia": float(np.abs(error).mean() / scales[(fold, level)]),
            }
        )
    daily = pd.DataFrame(daily_rows)
    selected_task2 = {
        level: f"Task2: {model}" for level, (model, _) in TASK2_MODELS.items()
    }
    comparisons = []
    seed = 0
    for model in ("Ridge", "HistGradientBoosting"):
        for level in LEVELS:
            for comparator in ("MediaHora-7d", selected_task2[level]):
                left = daily.loc[
                    (daily["model"] == model) & (daily["level"] == level)
                ].sort_values(["fold", "origin"])
                right = daily.loc[
                    (daily["model"] == comparator) & (daily["level"] == level)
                ].sort_values(["fold", "origin"])
                if left.empty or right.empty:
                    raise ValueError(f"Sem previsões para comparar: {model} vs. {comparator}, {level}.")
                paired = left.merge(
                    right,
                    on=["level", "fold", "origin"],
                    suffixes=("_model", "_comparator"),
                    validate="one_to_one",
                )
                if len(paired) != len(left) or len(left) != len(right):
                    raise ValueError(
                        f"Origens desalinhadas na comparação {model} vs. {comparator}, {level}."
                    )
                difference = (
                    paired["MASE_dia_model"] - paired["MASE_dia_comparator"]
                ).to_numpy()
                if not np.isfinite(difference).all():
                    raise ValueError(f"Diferenças inválidas em {model} vs. {comparator}, {level}.")
                low, high = paired_block_ci(difference, seed=seed)
                seed += 1
                fold_left = by_fold.loc[
                    (by_fold["model"] == model) & (by_fold["level"] == level)
                ].set_index("fold")["MASE"]
                fold_right = by_fold.loc[
                    (by_fold["model"] == comparator) & (by_fold["level"] == level)
                ].set_index("fold")["MASE"]
                comparisons.append(
                    {
                        "model": model,
                        "level": level,
                        "comparator": comparator,
                        "delta_MASE": float(difference.mean()),
                        "CI95_low": float(low),
                        "CI95_high": float(high),
                        "CI_excludes_zero": bool(high < 0 or low > 0),
                        "improves_comparator": bool(high < 0),
                        "folds_won": int((fold_left < fold_right).sum()),
                        "n_days": len(difference),
                    }
                )
    return pd.DataFrame(comparisons)


def paired_block_ci(
    differences: np.ndarray, block: int = 7, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(differences)
    if n < block:
        raise ValueError(f"São necessários pelo menos {block} dias para o bootstrap.")
    blocks_needed = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, blocks_needed))
    indices = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    samples = differences[indices].mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def run() -> None:
    hourly, weather, protocol = load_inputs()
    values = {level: hourly[level].to_numpy(dtype=float) for level in LEVELS}
    weather_lookup = prepare_weather(weather)
    holidays = holiday_dates(protocol)
    timestamps = hourly.index
    first_validation = pd.Timestamp(protocol["splits"]["folds"][0]["validation"][0])
    assert_no_future_value_leakage(
        values, hourly, weather_lookup, holidays, first_validation
    )
    model_names = ("Ridge", "HistGradientBoosting")
    prediction_parts = []
    fit_rows = []
    tuning_rows = []
    selected_parameters = []

    for fold in protocol["splits"]["folds"]:
        fold_name = fold["name"]
        val_start = pd.Timestamp(fold["validation"][0])
        val_stop = pd.Timestamp(fold["validation"][1]) + pd.Timedelta(days=1)
        for level in LEVELS:
            x_train, y_train, train_times, train_indices = make_samples(
                REGULAR_FROM, val_start, level, values, hourly, weather_lookup, holidays
            )
            x_valid, y_valid, valid_times, _ = make_samples(
                val_start, val_stop, level, values, hourly, weather_lookup, holidays
            )
            if train_indices[-1] >= hourly.index.get_loc(val_start):
                raise AssertionError("Foi detetada uma amostra de treino dentro da validação.")
            if valid_times[0].normalize() != val_start:
                raise AssertionError("A validação não começa na data definida no protocolo.")
            inner_start = val_start - pd.Timedelta(days=28)
            if inner_start <= REGULAR_FROM:
                raise ValueError(f"Treino insuficiente para afinação interna em {fold_name}.")

            for model_name in model_names:
                tuning_started = time.perf_counter()
                best_params, candidates = tune_model(
                    model_name, x_train, y_train, train_times, inner_start
                )
                tuning_seconds = time.perf_counter() - tuning_started
                selected_parameters.append(
                    {
                        "model": model_name,
                        "level": level,
                        "fold": fold_name,
                        "parameters": best_params,
                    }
                )
                for candidate in candidates:
                    tuning_rows.append(
                        {
                            "model": model_name,
                            "level": level,
                            "fold": fold_name,
                            "candidate": candidate["candidate"],
                            "inner_MAE": candidate["inner_MAE"],
                            "selected": candidate["selected"],
                            "parameters": json.dumps(candidate["params"], sort_keys=True),
                        }
                    )

                model = estimator(model_name, best_params)
                fit_started = time.perf_counter()
                model.fit(x_train, np.log1p(y_train))
                fit_seconds = time.perf_counter() - fit_started
                predicted_log, predict_ms_per_origin = predict_per_origin(model, x_valid)
                y_pred = np.maximum(0.0, np.expm1(predicted_log))
                fit_rows.append(
                    {
                        "model": model_name,
                        "level": level,
                        "fold": fold_name,
                        "fit_s": fit_seconds,
                        "tuning_s": tuning_seconds,
                        "predict_ms_per_origin": predict_ms_per_origin,
                        "n_train_hours": len(train_indices),
                        "parameters": json.dumps(best_params, sort_keys=True),
                    }
                )
                prediction_parts.append(
                    pd.DataFrame(
                        {
                            "model": model_name,
                            "level": level,
                            "fold": fold_name,
                            "origin": valid_times.normalize(),
                            "timestamp": valid_times,
                            "h": valid_times.hour + 1,
                            "y_true": y_valid,
                            "y_pred": y_pred,
                        }
                    )
                )

                if model_name == "HistGradientBoosting":
                    for ablation in ABLATIONS:
                        columns = ablation_columns(x_train.columns, level, ablation)
                        ablated = estimator(model_name, best_params)
                        ablated_started = time.perf_counter()
                        ablated.fit(x_train[columns], np.log1p(y_train))
                        ablated_fit_seconds = time.perf_counter() - ablated_started
                        ablated_log, ablated_predict_ms = predict_per_origin(
                            ablated, x_valid[columns]
                        )
                        ablated_prediction = np.maximum(0.0, np.expm1(ablated_log))
                        ablated_name = f"HistGradientBoosting | {ablation.lower()}"
                        fit_rows.append(
                            {
                                "model": ablated_name,
                                "level": level,
                                "fold": fold_name,
                                "fit_s": ablated_fit_seconds,
                                "tuning_s": 0.0,
                                "predict_ms_per_origin": ablated_predict_ms,
                                "n_train_hours": len(train_indices),
                                "parameters": json.dumps(best_params, sort_keys=True),
                            }
                        )
                        prediction_parts.append(
                            pd.DataFrame(
                                {
                                    "model": ablated_name,
                                    "level": level,
                                    "fold": fold_name,
                                    "origin": valid_times.normalize(),
                                    "timestamp": valid_times,
                                    "h": valid_times.hour + 1,
                                    "y_true": y_valid,
                                    "y_pred": ablated_prediction,
                                }
                            )
                        )
            print(f"{fold_name}/{level}: {len(train_indices)} treino.")

    ml_predictions = pd.concat(prediction_parts, ignore_index=True)
    task2_predictions = load_comparison_predictions()
    predictions = pd.concat(
        [
            ml_predictions.assign(comparison_model=ml_predictions["model"]),
            task2_predictions,
        ],
        ignore_index=True,
    )
    scales = calculate_mase_scales(values, timestamps, protocol)
    by_fold, summary, by_horizon, peaks = summarize_predictions(predictions, scales)
    test_start = pd.Timestamp(protocol["splits"]["test"][0])
    if predictions["timestamp"].max() >= test_start:
        raise AssertionError("A avaliação Task 3 não pode tocar no teste final.")
    for model_name, levels in REFERENCE_MASE.items():
        for level, expected in levels.items():
            observed = summary.loc[
                (summary["model"] == model_name) & (summary["level"] == level), "MASE"
            ].iloc[0]
            if abs(observed - expected) >= 5e-4:
                raise AssertionError(
                    f"{model_name}/{level} não reproduz o MASE de referência: {observed:.4f}."
                )
    paired = paired_comparisons(predictions, by_fold, scales)

    OUTPUT_DIR.mkdir(exist_ok=True)
    ml_predictions.to_csv(OUTPUT_DIR / "predictions_task3_ml.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "predictions_task3_comparison.csv", index=False)
    by_fold.to_csv(OUTPUT_DIR / "summary_task3_by_fold.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "summary_task3.csv", index=False)
    by_horizon.to_csv(OUTPUT_DIR / "summary_task3_by_horizon.csv", index=False)
    peaks.to_csv(OUTPUT_DIR / "peaks_task3_by_day.csv", index=False)
    paired.to_csv(OUTPUT_DIR / "paired_comparisons_task3.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(OUTPUT_DIR / "tuning_task3.csv", index=False)
    summary.loc[
        summary["model"].str.startswith("HistGradientBoosting |")
    ].to_csv(OUTPUT_DIR / "ablation_task3.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(OUTPUT_DIR / "fit_times_task3.csv", index=False)

    feature_names = list(x_train.columns)
    run_info = {
        "validation_only": True,
        "validation_folds": [fold["name"] for fold in protocol["splits"]["folds"]],
        "test_period_evaluated": False,
        "strategy": "um modelo global por nível, com horizonte h como atributo",
        "target_transform": "log1p; previsão invertida com expm1 e truncada a zero",
        "training_window_start": str(REGULAR_FROM.date()),
        "features": feature_names,
        "tuning": "seleção por MAE nos últimos 28 dias do treino de cada fold; refit no treino completo",
        "parameter_grids": MODEL_GRIDS,
        "selected_parameters": selected_parameters,
        "feature_ablations": list(ABLATIONS),
        "task2_reference_by_level": {
            level: TASK2_MODELS[level][0] for level in LEVELS
        },
        "weather_policy": "meteorologia de D-1 e D-2; cada linha verifica known_at <= emissão",
    }
    (OUTPUT_DIR / "task3_run_info.json").write_text(
        json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nMASE médio dos folds:")
    print(summary.pivot(index="model", columns="level", values="MASE").round(3).to_string())
    print("\nMAE global:")
    print(summary.pivot(index="model", columns="level", values="MAE").round(3).to_string())
    print("\nRMSE global:")
    print(summary.pivot(index="model", columns="level", values="RMSE").round(3).to_string())
    print("\nComparações pareadas (Δ MASE < 0 favorece o modelo ML):")
    print(
        paired[
            [
                "model",
                "level",
                "comparator",
                "delta_MASE",
                "CI95_low",
                "CI95_high",
                "folds_won",
            ]
        ].round(3).to_string(index=False)
    )
    print(f"\nResultados guardados em {OUTPUT_DIR}")


if __name__ == "__main__":
    run()
