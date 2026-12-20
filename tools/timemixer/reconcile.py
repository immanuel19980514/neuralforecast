import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from hierarchicalforecast.methods import MinTrace

from pipeline import (
    clean_bars,
    close_logging,
    feather_path,
    load_config,
    output_paths,
    setup_logging,
)


def _mae(actual, predicted):
    return float(np.mean(np.abs(actual - predicted)))


def _mse(actual, predicted):
    return float(np.mean((actual - predicted) ** 2))


def _rmse(actual, predicted):
    return float(np.sqrt(_mse(actual, predicted)))


def _mape(actual, predicted):
    mask = np.abs(actual) > 1e-12
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])))


_METRICS = {
    "MAE": _mae,
    "MSE": _mse,
    "RMSE": _rmse,
    "MAPE": _mape,
}

# 上层窗口超出 5m 预测末端时，窗口内至少要有这个比例落在真实预测里
MIN_OVERLAP = 0.5


def evaluate_consistency(left, right, metrics):
    '''
    评估两组预测的一致性。

    :param left: 含 ds 与 predicted_close 的 DataFrame
    :param right: 含 ds 与 predicted_close 的 DataFrame
    :param metrics: 指标名列表，如 ["MAE", "RMSE"]
    :return: 指标字典，n 为对齐后的时间点数量
    '''
    unknown = [name for name in metrics if name not in _METRICS]
    if unknown:
        raise ValueError(f"未知评估指标: {unknown}")

    merged = left[["ds", "predicted_close"]].merge(
        right[["ds", "predicted_close"]],
        on="ds",
        how="inner",
        suffixes=("_left", "_right"),
    )
    if merged.empty:
        return {"n": 0}
    actual = merged["predicted_close_left"].to_numpy(dtype=float)
    predicted = merged["predicted_close_right"].to_numpy(dtype=float)
    result = {"n": int(len(merged))}
    for name in metrics:
        result[name] = _METRICS[name](actual, predicted)
    return result


def load_cached_forecast(connection, config, timeframe):
    '''从 SQLite 读取指定周期最近一次预测。'''
    pair = config["pair"]
    latest = pd.read_sql_query(
        "SELECT forecast_origin FROM predictions "
        "WHERE pair = ? AND timeframe = ? "
        "ORDER BY forecast_origin DESC LIMIT 1",
        connection,
        params=(pair, timeframe),
    )
    if latest.empty:
        return None
    origin = latest["forecast_origin"].iloc[0]
    frame = pd.read_sql_query(
        "SELECT forecast_origin, model_version, last_close, ds, predicted_close "
        "FROM predictions WHERE pair = ? AND timeframe = ? AND forecast_origin = ? "
        "ORDER BY ds",
        connection,
        params=(pair, timeframe, origin),
    )
    frame = frame.drop_duplicates("ds", keep="last")
    frame["ds"] = pd.to_datetime(frame["ds"], utc=True)
    return frame.sort_values("ds").reset_index(drop=True)


def _log_increments(prices, anchor):
    '''价格序列转对数收益，首项相对锚定收盘价。'''
    values = np.log(np.asarray(prices, dtype=np.float64))
    base = np.log(float(anchor))
    return np.diff(np.concatenate(([base], values)))


def _block_size(level, base_timeframe, config):
    base_step = pd.Timedelta(config["timeframes"][base_timeframe]["freq"])
    level_step = pd.Timedelta(config["timeframes"][level]["freq"])
    ratio = level_step / base_step
    if ratio != int(ratio):
        raise ValueError(f"{level} 周期不是 {base_timeframe} 的整数倍，无法建立时间层次")
    return int(ratio)


def _dump_structure(S, labels, logger):
    '''打印 S 的结构，便于核对多尺度聚合范围。'''
    n_upper = len(labels) - S.shape[1]
    logger.info(
        "S 结构: shape=%s 上层节点=%d 底层节点=%d 非零=%d",
        S.shape,
        n_upper,
        S.shape[1],
        int(np.count_nonzero(S)),
    )
    for index in range(min(n_upper, 6)):
        columns = np.flatnonzero(S[index])
        logger.info(
            "  %s 覆盖 %d 根 %s~%s",
            labels[index],
            len(columns),
            columns[0] if len(columns) else "-",
            columns[-1] if len(columns) else "-",
        )
    if S.size <= 12000:
        text = np.array2string(
            S.astype(int), max_line_width=240, threshold=10**9, separator=""
        )
        logger.info("S 矩阵:\n%s", text)


def build_increment_system(base, uppers, base_timeframe, config, logger, closes=None):
    '''
    在对数收益空间构建汇总矩阵 S。

    上层 close 等于窗口内最后一根底层 K 线 close，因此在收益空间里
    上层收益恰好等于窗口内所有底层收益之和，S 为求和矩阵。

    窗口可能超出 5m 预测范围：
    - 左侧超出：缺失区间已经实现，用历史收盘价算出真实收益并从上层收益中扣除，约束仍精确；
    - 右侧超出：在底层向量尾部补若干"虚拟 5m 槽位"，基础预测为 0（随机游走），
      由 MinTrace 按权重把上层收益分散到已覆盖段和未来段。虚拟槽位只参与求解、不写入结果；
      此时要求窗口至少有 MIN_OVERLAP 的比例落在真实 5m 预测里。

    :param base: 底层预测，含 ds、predicted_close、last_close
    :param uppers: {level: DataFrame}
    :param base_timeframe: 底层周期
    :param config: 配置字典
    :param logger: 日志对象
    :param closes: {close 时刻: 收盘价}，用于补齐左侧已实现收益
    :return: S、y_hat、标签、上层行数、各层对齐信息
    '''
    base_times = list(base["ds"])
    base_step = pd.Timedelta(config["timeframes"][base_timeframe]["freq"])
    n_bottom = len(base_times)
    first_time = base_times[0]
    last_time = base_times[-1]
    log_anchor = np.log(float(base["last_close"].iloc[0]))

    # 右侧超出时为窗口补虚拟槽位，使窗口能在扩展轴上完整表达
    extra = 0
    for level, frame in uppers.items():
        size = _block_size(level, base_timeframe, config)
        for time in frame["ds"]:
            if time > last_time:
                continue
            end = time + base_step * (size - 1)
            if end <= last_time:
                continue
            real = min(size, n_bottom) if time < first_time else min(
                size, int((last_time - time) / base_step) + 1
            )
            if real < size * MIN_OVERLAP:
                continue
            extra = max(extra, int((end - last_time) / base_step))
    axis_times = base_times + [
        last_time + base_step * step for step in range(1, extra + 1)
    ]
    position = {time: index for index, time in enumerate(axis_times)}
    n_axis = len(axis_times)

    rows = []
    y_hat = []
    labels = []
    detail = {}
    for level, frame in uppers.items():
        size = _block_size(level, base_timeframe, config)
        increments = _log_increments(
            frame["predicted_close"], frame["last_close"].iloc[0]
        )
        kept = []
        for index, time in enumerate(frame["ds"]):
            end = time + base_step * (size - 1)
            start = position.get(time)
            if start is None:
                # 左侧部分覆盖：缺失段已实现，从上层收益里扣除
                if time >= first_time or not closes:
                    continue
                price = closes.get(time)
                if price is None or price <= 0:
                    continue
                start = 0
                stop = size - int((first_time - time) / base_step)
                offset = log_anchor - np.log(price)
            else:
                stop = start + size
                offset = 0.0
            if stop - start < 1 or stop > n_axis:
                continue
            if axis_times[stop - 1] != end:
                continue
            # 右侧部分覆盖：真实 5m 预测太少就不值得引入，避免过度约束
            if stop > n_bottom and min(stop, n_bottom) - start < size * MIN_OVERLAP:
                continue
            row = np.zeros(n_axis, dtype=np.float64)
            row[start:stop] = 1.0
            rows.append(row)
            y_hat.append(float(increments[index]) - offset)
            labels.append(f"{level}@{time.isoformat()}")
            kept.append((start, stop - start, index))
        detail[level] = kept

    n_upper = len(rows)
    if n_upper == 0:
        return None, None, None, 0, {}

    S = np.vstack(rows + [np.eye(n_axis, dtype=np.float64)])
    y_hat.extend(float(value) for value in _log_increments(
        base["predicted_close"], base["last_close"].iloc[0]
    ))
    y_hat.extend([0.0] * extra)
    labels.extend(f"{base_timeframe}@{time.isoformat()}" for time in axis_times)
    if extra:
        logger.info(
            "右侧部分覆盖: 追加 %d 个虚拟 %s 槽位(基础预测为0)，只参与求解不写入结果",
            extra,
            base_timeframe,
        )
    _dump_structure(S, labels, logger)
    return S, np.asarray(y_hat), labels, n_upper, detail


def load_insample_residuals(config, base_timeframe, S, n_upper, obs, logger):
    '''
    用历史对数收益构造样本内残差矩阵。

    没有归档各模型的样本内预测，这里以随机游走为零预测，
    残差即历史收益本身；上层残差由底层残差按 S 聚合得到。
    '''
    path = feather_path(config, base_timeframe)
    if not path.exists():
        raise FileNotFoundError(f"缺少历史数据用于 mint_shrink: {path}")
    bars = clean_bars(pd.read_feather(path), config, base_timeframe)
    prices = bars["close"].to_numpy(dtype=np.float64)
    returns = np.diff(np.log(prices))
    n_bottom = S.shape[1]
    if len(returns) < n_bottom + 1:
        raise ValueError(
            f"历史收益仅 {len(returns)} 个，不足以构造 {n_bottom} 维残差样本"
        )
    windows = np.lib.stride_tricks.sliding_window_view(returns, n_bottom)
    windows = windows[-int(obs) :]
    upper = windows @ S[:n_upper].T
    residuals = np.concatenate((upper, windows), axis=1).T
    logger.info("样本内残差: shape=%s 样本数=%d", residuals.shape, residuals.shape[1])
    return residuals, np.zeros_like(residuals)


def _historical_closes(config, base_timeframe):
    '''返回 收盘时刻 -> 收盘价，用于补齐 5m 起点之前已实现的收益。'''
    path = feather_path(config, base_timeframe)
    if not path.exists():
        return {}
    bars = clean_bars(pd.read_feather(path), config, base_timeframe)
    step = pd.Timedelta(config["timeframes"][base_timeframe]["freq"])
    return {time + step: float(price) for time, price in zip(bars["ds"], bars["close"])}


def reconcile_system(S, y_hat, method, y_insample=None, y_hat_insample=None):
    '''调用 HierarchicalForecast 的 MinTrace 求解协调后的收益。'''
    reconciler = MinTrace(method)
    reconciler.fit(
        S=S,
        y_hat=y_hat,
        y_insample=y_insample,
        y_hat_insample=y_hat_insample,
    )
    return S @ (reconciler.P @ y_hat)


def build_reconciled_frames(y_tilde, n_upper, base, uppers, detail, base_timeframe):
    '''
    收益空间还原为价格，上层取窗口最后一根底层的价格。

    path 覆盖扩展轴（含右侧虚拟槽位），frames 只写入真实 5m 预测范围内的点。
    '''
    anchor = float(base["last_close"].iloc[0])
    path = np.exp(np.log(anchor) + np.cumsum(y_tilde[n_upper:]))
    n_bottom = len(base)

    frames = {
        base_timeframe: pd.DataFrame(
            {
                "ds": base["ds"].to_numpy(),
                "predicted_close": path[:n_bottom],
                "model_version": base["model_version"].to_numpy(),
            }
        )
    }
    for level, kept in detail.items():
        if not kept:
            continue
        frame = uppers[level]
        frames[level] = pd.DataFrame(
            {
                "ds": [frame["ds"].iloc[index] for _, _, index in kept],
                "predicted_close": [path[start + size - 1] for start, size, _ in kept],
                "model_version": [
                    frame["model_version"].iloc[index] for _, _, index in kept
                ],
            }
        )
    return frames, path


def _aligned_from_path(path, frame, kept):
    '''
    取出上层窗口内最后一根底层的价格，并按上层自身 ds 标注。

    上层 K 线的 ds 是开盘时间，其 close 时刻等于窗口最后一根底层 K 线的 close，
    因此同一时刻在两层里的 ds 并不相同，比较时必须按窗口映射。
    '''
    return pd.DataFrame(
        {
            "ds": [frame["ds"].iloc[index] for _, _, index in kept],
            "predicted_close": [path[start + size - 1] for start, size, _ in kept],
        }
    )


def save_reconciled(connection, config, method, base_timeframe, base_origin, frames):
    '''协调结果写入独立表；表本身即代表协调值，无需额外标记列。'''
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS reconciled_predictions (
            pair TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            level TEXT NOT NULL,
            ds TEXT NOT NULL,
            base_origin TEXT NOT NULL,
            model_version TEXT NOT NULL,
            predicted_close REAL NOT NULL,
            method TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (pair, timeframe, level, ds, base_origin, method)
        )
        """
    )
    created_at = pd.Timestamp.now(tz="UTC").isoformat()
    records = []
    for level, frame in frames.items():
        for row in frame.itertuples(index=False):
            records.append(
                (
                    config["pair"],
                    base_timeframe,
                    level,
                    pd.Timestamp(row.ds).isoformat(),
                    base_origin,
                    str(row.model_version),
                    float(row.predicted_close),
                    method,
                    created_at,
                )
            )
    connection.executemany(
        "INSERT OR REPLACE INTO reconciled_predictions (pair, timeframe, level, ds, "
        "base_origin, model_version, predicted_close, method, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        records,
    )
    return len(records)


def _log_metrics(logger, title, result, metrics):
    if result.get("n", 0) == 0:
        logger.warning("%s: 没有可对齐的时间点", title)
        return
    text = " ".join(
        f"{name}={result[name]:.6g}" for name in metrics if name in result
    )
    logger.info("%s: n=%d %s", title, result["n"], text)


def _age_limit(level, configured, config):
    '''上层预测允许的最大滞后：缺省为两倍周期。'''
    if isinstance(configured, dict):
        value = configured.get(level)
        if value is not None:
            return pd.Timedelta(minutes=float(value))
    elif configured is not None:
        return pd.Timedelta(minutes=float(configured))
    return 2 * pd.Timedelta(config["timeframes"][level]["freq"])


def run_reconciliation(config, timeframe, logger, database=None):
    '''
    读取缓存的 5m/30m/4h 预测，在对数收益空间做时间层次协调。

    :param config: 配置字典
    :param timeframe: 底层周期，通常为 5m
    :param logger: 日志对象
    :param database: 结果数据库路径，缺省取配置
    '''
    database = database or output_paths(config)["database"]
    if not Path(database).exists():
        logger.warning("数据库不存在，跳过协调: %s", database)
        return None

    connection = sqlite3.connect(database)
    try:
        result = _reconcile(connection, config, timeframe, logger)
        connection.commit()
        return result
    finally:
        connection.close()


def _reconcile(connection, config, timeframe, logger):
    settings = config.get("reconcile", {})
    method = str(settings.get("method", "mint_shrink"))
    metrics = list(settings.get("metrics", ["MAE", "RMSE", "MAPE"]))
    levels = list(settings.get("levels", ["30m", "4h"]))
    age_limits = settings.get("max_age_minutes")
    obs = int(settings.get("insample_obs", 500))

    base = load_cached_forecast(connection, config, timeframe)
    if base is None or base.empty:
        logger.warning("%s 没有可用的预测结果，跳过协调", timeframe)
        return None
    base_origin = base["forecast_origin"].iloc[0]
    base_time = pd.Timestamp(base_origin)

    uppers = {}
    for level in levels:
        frame = load_cached_forecast(connection, config, level)
        if frame is None or frame.empty:
            logger.warning("%s 没有缓存的预测结果，本次协调忽略该层", level)
            continue
        age = base_time - pd.Timestamp(frame["forecast_origin"].iloc[0])
        if age > _age_limit(level, age_limits, config):
            logger.warning(
                "%s 缓存预测已滞后 %s，超过 max_age_minutes，忽略该层", level, age
            )
            continue
        uppers[level] = frame

    if not uppers:
        logger.warning("没有可用的上层预测，跳过协调")
        return None

    # 上层窗口若从 5m 预测起点之前开始，需要历史收盘价补齐已实现收益
    closes = {}
    if any((frame["ds"] < base["ds"].iloc[0]).any() for frame in uppers.values()):
        try:
            closes = _historical_closes(config, timeframe)
        except Exception as error:
            logger.warning("读取历史收盘价失败(%s)，左侧部分覆盖的节点将被跳过", error)

    S, y_hat, labels, n_upper, detail = build_increment_system(
        base, uppers, timeframe, config, logger, closes=closes
    )
    if S is None:
        logger.warning("没有上层窗口被底层完整覆盖，跳过协调")
        return None
    logger.info(
        "协调输入: %s=%d 根(%s)；覆盖节点 %s；方法=%s",
        timeframe,
        len(base),
        base_origin,
        {name: len(kept) for name, kept in detail.items()},
        method,
    )

    y_insample = y_hat_insample = None
    if method in ("mint_shrink", "mint_cov", "wls_var"):
        try:
            y_insample, y_hat_insample = load_insample_residuals(
                config, timeframe, S, n_upper, obs, logger
            )
        except Exception as error:
            logger.warning("%s 需要样本内残差，构造失败(%s)，回退 wls_struct", method, error)
            method = "wls_struct"

    y_tilde = reconcile_system(S, y_hat, method, y_insample, y_hat_insample)
    frames, path = build_reconciled_frames(
        y_tilde, n_upper, base, uppers, detail, timeframe
    )

    for level, kept in detail.items():
        if not kept:
            continue
        aligned = _aligned_from_path(path, uppers[level], kept)
        raw = pd.DataFrame(
            {
                "ds": aligned["ds"],
                "predicted_close": [
                    uppers[level]["predicted_close"].iloc[index]
                    for _, _, index in kept
                ],
            }
        )
        after = evaluate_consistency(aligned, frames[level], metrics)
        before = evaluate_consistency(aligned, raw, metrics)
        _log_metrics(logger, f"协调前 {timeframe} vs {level}", before, metrics)
        _log_metrics(logger, f"协调后 {timeframe} vs {level}", after, metrics)

    coherence = 0.0
    for level, kept in detail.items():
        if not kept:
            continue
        aligned = _aligned_from_path(path, uppers[level], kept)
        coherence = max(
            coherence,
            float(
                np.max(
                    np.abs(
                        aligned["predicted_close"].to_numpy()
                        - frames[level]["predicted_close"].to_numpy()
                    )
                )
            ),
        )
    logger.info("协调一致性校验: 上层与底层最大偏差 %.3e", coherence)

    impact = evaluate_consistency(base, frames[timeframe], metrics)
    _log_metrics(logger, f"{timeframe} 协调前后自身变化", impact, metrics)

    written = save_reconciled(
        connection, config, method, timeframe, str(base_origin), frames
    )
    logger.info("协调结果已写入 reconciled_predictions: %d 行", written)
    return {"frames": frames, "detail": detail, "written": written}


def main():
    parser = argparse.ArgumentParser(description="对多周期预测结果做时间层次协调")
    parser.add_argument(
        "--config", default=str(Path(__file__).with_name("config.json"))
    )
    parser.add_argument("--timeframe", default=None, help="底层周期，缺省取配置")
    args = parser.parse_args()

    config = load_config(args.config)
    timeframe = args.timeframe or config.get("reconcile", {}).get(
        "base_timeframe", "5m"
    )
    logger = setup_logging(config, timeframe, "reconcile")
    try:
        run_reconciliation(config, timeframe, logger)
    except Exception:
        logger.exception("协调失败: %s", timeframe)
        raise
    finally:
        close_logging(logger)


if __name__ == "__main__":
    main()
