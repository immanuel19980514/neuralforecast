import argparse
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from neuralforecast import NeuralForecast

from pipeline import (
    architecture_metadata,
    close_logging,
    channel_id,
    find_latest_checkpoint,
    inverse_target,
    load_bars,
    load_config,
    make_feature_frame,
    output_paths,
    read_metadata,
    setup_logging,
    StepTimer,
)
from reconcile import run_reconciliation

'''
python tools/timemixer/predict.py --config tools/timemixer/config.json --timeframe 4h
python tools/timemixer/predict.py --config tools/timemixer/config.json --timeframe 30m
python tools/timemixer/predict.py --config tools/timemixer/config.json --timeframe 5m
'''



def save_sqlite(predictions, database):
    database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                pair TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                model_version TEXT NOT NULL,
                forecast_origin TEXT NOT NULL,
                ds TEXT NOT NULL,
                horizon_step INTEGER NOT NULL,
                predicted_fracdiff REAL NOT NULL,
                predicted_log_close REAL NOT NULL,
                predicted_close REAL NOT NULL,
                last_close REAL NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (pair, timeframe, model_version, forecast_origin, ds)
            )
            """
        )
        columns = [
            "pair",
            "timeframe",
            "model_version",
            "forecast_origin",
            "ds",
            "horizon_step",
            "predicted_fracdiff",
            "predicted_log_close",
            "predicted_close",
            "last_close",
            "created_at",
        ]
        records = predictions[columns].copy()
        records["ds"] = records["ds"].map(lambda value: pd.Timestamp(value).isoformat())
        connection.executemany(
            f"INSERT OR REPLACE INTO predictions ({', '.join(columns)}) "
            f"VALUES ({', '.join(['?'] * len(columns))})",
            records.itertuples(index=False, name=None),
        )


def save_figure(bars, predictions, config, timeframe, version, origin):
    figure_dir = output_paths(config)["figure_dir"]
    figure_dir.mkdir(parents=True, exist_ok=True)
    history_bars = int(config["prediction"].get("history_bars", 200))
    history = bars.tail(history_bars)

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(history["ds"], history["close"], label="Observed close", linewidth=1.2)
    ax.plot(
        predictions["ds"],
        predictions["predicted_close"],
        label="Forecast close",
        marker="o",
        markersize=3,
        linewidth=1.5,
    )
    ax.axvline(origin, color="gray", linestyle="--", linewidth=1)
    ax.set_title(f"{config['pair']} {timeframe} TimeMixer | model {version}")
    ax.set_xlabel("UTC time")
    ax.set_ylabel("Close price")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    filename = f"{timeframe}_{origin.strftime('%Y%m%dT%H%M%S')}.png"
    path = figure_dir / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _level_shift(level, base_timeframe, config):
    '''
    上层 K 线的 ds 是开盘时间，其 close 时刻等于窗口最后一根底层的 close。
    画图时按此平移，避免与底层曲线错位。
    '''
    base_step = pd.Timedelta(config["timeframes"][base_timeframe]["freq"])
    level_step = pd.Timedelta(config["timeframes"][level]["freq"])
    return level_step - base_step


def save_reconciled_figure(bars, predictions, frames, config, timeframe, origin):
    '''
    绘制协调后的多尺度预测，同时保留协调前的底层曲线作对比。

    :param bars: 原始K线，用于画历史
    :param predictions: 协调前的底层预测
    :param frames: {level: DataFrame}，含底层与各上层协调结果
    :param config: 配置字典
    :param timeframe: 底层周期
    :param origin: 预测起点
    :return: 图片路径
    '''
    figure_dir = output_paths(config)["figure_dir"]
    figure_dir.mkdir(parents=True, exist_ok=True)
    history_bars = int(config["prediction"].get("history_bars", 200))
    history = bars.tail(history_bars)

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(
        history["ds"],
        history["close"],
        label="Observed close",
        linewidth=1.2,
        color="black",
    )
    ax.plot(
        predictions["ds"],
        predictions["predicted_close"],
        label=f"{timeframe} raw",
        linestyle="--",
        linewidth=1.0,
        color="tab:gray",
    )
    colors = {"5m": "tab:blue", "30m": "tab:orange", "4h": "tab:green"}
    for level, frame in frames.items():
        shift = (
            pd.Timedelta(0)
            if level == timeframe
            else _level_shift(level, timeframe, config)
        )
        ax.plot(
            pd.to_datetime(frame["ds"], utc=True) + shift,
            frame["predicted_close"],
            label=f"{level} reconciled",
            marker="o" if level != timeframe else None,
            markersize=3,
            linewidth=1.4,
            color=colors.get(level),
        )
    ax.axvline(origin, color="gray", linestyle="--", linewidth=1)
    ax.set_title(
        f"{config['pair']} {timeframe} TimeMixer reconciliation | "
        f"origin {origin.strftime('%Y-%m-%d %H:%M')} UTC"
    )
    ax.set_xlabel("UTC time")
    ax.set_ylabel("Close price")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    filename = f"{timeframe}_{origin.strftime('%Y%m%dT%H%M%S')}_reconciled.png"
    path = figure_dir / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def predict(config_path, timeframe):
    '''
    预测
    
    :param config_path: 配置文件路径
    :param timeframe: 时间周期
    '''
    config = load_config(config_path)
    if timeframe not in config["timeframes"]:
        raise ValueError(f"未知周期 {timeframe!r}")
    logger = setup_logging(config, timeframe, "predict")

    try:
        timer = StepTimer(logger)
        # 查找最新模型checkpoint
        latest = find_latest_checkpoint(config, timeframe)
        if latest is None:
            raise FileNotFoundError(f"{timeframe} 没有完整 checkpoint，请先运行 fit.py")
        metadata = read_metadata(latest)
        if metadata.get("architecture") != architecture_metadata(config, timeframe):
            raise ValueError(
                f"当前 config 与最近模型 {metadata['version']} 不兼容；"
                "修改 horizon、input_size、通道或模型结构后请先全量训练"
            )
        
        # 加载原始K线数据
        bars = load_bars(config, timeframe, logger)
        tf = config["timeframes"][timeframe]
        warmup = int(config["features"]["fracdiff"]["window"]) - 1
        raw_needed = int(tf["input_size"]) + warmup
        if len(bars) < raw_needed:
            raise ValueError(f"预测需要至少 {raw_needed} 根原始K线，当前只有 {len(bars)}")
        timer.mark("读取K线")

        # 生成特征矩阵
        features = make_feature_frame(bars.tail(raw_needed), config, timeframe)
        features = features.groupby("unique_id", group_keys=False).tail(int(tf["input_size"]))
        timer.mark("特征工程")
        
        # 加载模型
        logger.info("加载模型版本 %s: %s", metadata["version"], latest / "model")
        nf = NeuralForecast.load(str(latest / "model"))
        timer.mark("加载模型")

        # 必须传最新 df；否则 predict 会使用 checkpoint 中训练截止时的数据集。
        output = nf.predict(df=features)
        timer.mark("推理")

        alias = metadata["alias"]
        close_id = channel_id(config, config["features"]["target"])
        close_predictions = output.loc[
            output["unique_id"] == close_id, ["ds", alias]
        ].sort_values("ds")
        if len(close_predictions) != int(tf["horizon"]):
            raise RuntimeError("close 通道预测数量与 horizon 不一致")

        predicted_diff = close_predictions[alias].to_numpy()
        predicted_log, predicted_close = inverse_target(
            predicted_diff, bars[config["features"]["target"]].to_numpy(), config
        )
        origin = bars["ds"].iloc[-1]
        created_at = pd.Timestamp.now(tz="UTC")
        predictions = pd.DataFrame(
            {
                "pair": config["pair"],
                "timeframe": timeframe,
                "model_version": metadata["version"],
                "forecast_origin": origin.isoformat(),
                "ds": close_predictions["ds"].to_numpy(),
                "horizon_step": range(1, len(close_predictions) + 1),
                "predicted_fracdiff": predicted_diff,
                "predicted_log_close": predicted_log,
                "predicted_close": predicted_close,
                "last_close": float(bars["close"].iloc[-1]),
                "created_at": created_at.isoformat(),
            }
        )        
        logger.info( "预测结果:\n%s",predictions[["ds", "predicted_close"]].to_string(index=False), )

        # 保存预测结果到 SQLite
        database = output_paths(config)["database"]
        save_sqlite(predictions, database)        
        logger.info("预测已写入 SQLite: %s", database)
        timer.mark("写入SQLite")

        # 保存预测图
        figure = save_figure(
            bars, predictions, config, timeframe, metadata["version"], origin
        )
        logger.info("预测已写入 预测图: %s", figure)
        timer.mark("绘制图表")

        # 底层周期预测完成后，用缓存的 30m/4h 预测做时间层次协调
        settings = config.get("reconcile", {})
        if settings.get("enabled") and timeframe == settings.get("base_timeframe", "5m"):
            try:
                reconciled = run_reconciliation(
                    config, timeframe, logger, database=database
                )
                if reconciled:
                    figure = save_reconciled_figure(
                        bars,
                        predictions,
                        reconciled["frames"],
                        config,
                        timeframe,
                        origin,
                    )
                    logger.info("协调结果已写入 协调图: %s", figure)
                timer.mark("时间层次协调")
            except Exception:
                # 协调失败不影响已保存的原始预测
                logger.exception("时间层次协调失败，已保留原始预测")

        timer.finish()

        return predictions
    except Exception:
        logger.exception("预测失败: %s", timeframe)
        raise
    finally:
        close_logging(logger)


def main():
    parser = argparse.ArgumentParser(description="加载checkpoint 并预测")
    parser.add_argument(
        "--config", default=str(Path(__file__).with_name("config.json"))
    )
    parser.add_argument("--timeframe", required=True, help="5m、30m 或 4h")
    args = parser.parse_args()

    # 预测
    predict(args.config, args.timeframe)


if __name__ == "__main__":
    main()
