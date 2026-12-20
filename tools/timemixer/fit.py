import argparse
from pathlib import Path

from neuralforecast import NeuralForecast

from pipeline import (
    architecture_metadata,
    close_logging,
    build_model_TimeMixer,
    channel_ids,
    configure_daily_model,
    find_latest_checkpoint,
    load_bars,
    load_config,
    make_feature_frame,
    read_metadata,
    save_checkpoint,
    setup_logging,
    split_report,
    StepTimer,
    training_schedule,
    update_metadata,
    utc_today,
)

'''
python tools/timemixer/fit.py --config tools/timemixer/config.json --timeframe 4h
python tools/timemixer/fit.py --config tools/timemixer/config.json --timeframe 30m
python tools/timemixer/fit.py --config tools/timemixer/config.json --timeframe 5m

'''

def train(config_path, timeframe, requested_mode):
    """
    训练K线多周期模型

    :param config_path: 配置文件路径 config.json
    :param timeframe: 周期 5min、15min、30min、1h、4h、1d、1w
    :param requested_mode: 训练模式，auto、daily、weekly
    """
    config = load_config(config_path)
    if timeframe not in config["timeframes"]:
        raise ValueError(f"未知周期 {timeframe!r}，请在 config.json 中添加")

    logger = setup_logging(config, timeframe, "fit")
    try:
        tf = config["timeframes"][timeframe]
        '''
        "5m": {
            "freq": "5min",
            "horizon": 48,
            "input_size": 288,
            "down_sampling_window": 6,
            "down_sampling_layers": 2,
            "scale_labels": ["5m", "30m", "3h"]
        },'''
        today = utc_today()
        scheduled_mode = requested_mode
        if requested_mode == "auto":
            scheduled_mode = (
                "weekly"
                if today.weekday() == int(config["training"]["weekly_weekday"])
                else "daily"
            )

        timer = StepTimer(logger)
        bars = load_bars(config, timeframe, logger)
        timer.mark("读取K线")
        features = make_feature_frame(bars, config, timeframe)
        timer.mark("特征工程")

        # 初始化NeuralForecast模型
        nf = None

        parent_version = None
        train_features = features
        actual_mode = scheduled_mode
        if scheduled_mode == "daily":
            # 每日增量训练
            latest = find_latest_checkpoint(config, timeframe, not_after=today)
            if latest is not None:
                parent = read_metadata(latest)
                compatible = parent.get("architecture") == architecture_metadata(
                    config, timeframe
                )
                if compatible:
                    logger.info("加载 %s 的权重进行每日增量微调", parent["version"])
                    nf = NeuralForecast.load(str(latest / "model"))
                    configure_daily_model(nf, config, timeframe, today.isoformat())
                    parent_version = parent["version"]
                    daily_rows = int(config["training"]["daily_rows"].get(timeframe, 0))
                    if daily_rows > 0:
                        train_features = features.groupby(
                            "unique_id", group_keys=False
                        ).tail(daily_rows)
                else:
                    logger.warning("配置与最近 checkpoint 不兼容，自动改为全量重训")
                    actual_mode = "full"
            else:
                logger.warning("没有可用 checkpoint，每日任务自动改为全量训练")
                actual_mode = "full"

        if nf is None:
            if scheduled_mode == "weekly":
                actual_mode = "weekly"
            # 每周全量训练
            model = build_model_TimeMixer(
                config,
                timeframe,
                today.isoformat(),
                int(tf["max_steps"]),
            )
            nf = NeuralForecast(models=[model], freq=tf["freq"])
        timer.mark("模型准备")

        # 训练/验证/测试按配置比例划分，验证与测试从序列末尾向前取
        report = split_report(train_features, config, timeframe)
        val_size = report["val"]["rows"]
        test_size = report["test"]["rows"]

        # NeuralForecast.fit 没有 test_size 参数，测试段先手动截掉，保证不参与训练
        if test_size > 0:
            fit_features = train_features.groupby("unique_id", group_keys=False).head(
                -test_size
            )
        else:
            fit_features = train_features

        # 最小样本数=训练段需要容纳input_size+horizon，另加验证段
        min_rows = int(tf["input_size"]) + int(tf["horizon"]) + val_size
        counts = fit_features.groupby("unique_id").size()
        if len(counts) != len(channel_ids(config)) or counts.min() < min_rows:
            raise ValueError(
                f"{timeframe} 每通道至少需要 {min_rows} 行特征，当前最少 "
                f"{counts.min() if len(counts) else 0} 行"
            )

        # 每日微调使用 daily_max_steps，全量训练使用该周期的 max_steps
        active_max_steps = (
            int(config["training"]["daily_max_steps"])
            if parent_version is not None
            else int(tf["max_steps"])
        )
        schedule = training_schedule(
            fit_features, config, timeframe, val_size, 0, active_max_steps
        )
        logger.info(
            "开始训练: mode=%s horizon=%s input_size=%s scales=%s channels=%s rows=%s",
            actual_mode,
            tf["horizon"],
            tf["input_size"],
            tf["scale_labels"],
            list(config["features"]["channels"]),
            counts.to_dict(),
        )
        logger.info(
            "数据划分(每序列): 总数=%d 训练=%d(%.2f%%) 验证=%d(%.2f%%) 测试=%d(%.2f%%)",
            report["total"],
            report["train"]["rows"],
            report["train"]["ratio"],
            report["val"]["rows"],
            report["val"]["ratio"],
            report["test"]["rows"],
            report["test"]["ratio"],
        )
        for name, label in (("train", "训练集"), ("val", "验证集"), ("test", "测试集")):
            part = report[name]
            logger.info(
                "%s: %d 行 %s -> %s",
                label,
                part["rows"],
                part["start"],
                part["end"],
            )
        logger.info(
            "训练窗口: 每序列 %d 个，合计 %d 个；batch_size=%s（每批序列数），"
            "windows_batch_size=%d（每步窗口数）",
            schedule["windows_per_series"],
            schedule["windows_total"],
            config["model"].get("batch_size"),
            schedule["windows_batch_size"],
        )
        logger.info(
            "steps_per_epoch=ceil(%d/%d)=%d，epochs=max_steps/steps_per_epoch=%d/%d≈%.2f",
            schedule["windows_total"],
            schedule["windows_batch_size"],
            schedule["steps_per_epoch"],
            schedule["max_steps"],
            schedule["steps_per_epoch"],
            schedule["epochs"],
        )
        # False 保留已加载权重；True 会重新初始化模型，不能用于每日微调。
        nf.fit(df=fit_features, val_size=val_size, use_init_models=False)
        timer.mark("训练")

        # 保存模型checkpoint
        directory = save_checkpoint(
            nf,
            train_features,
            config,
            timeframe,
            today.isoformat(),
            actual_mode,
            parent_version,
            {"split": report},
        )
        timer.mark("保存checkpoint")
        update_metadata(directory, {"timings": timer.finish()})
        logger.info("训练完成，checkpoint: %s", directory)
        return directory
    except Exception:
        logger.exception("训练失败: %s", timeframe)
        raise
    finally:
        close_logging(logger)


def main():
    parser = argparse.ArgumentParser(description="训练K线多周期模型")
    parser.add_argument(
        "--config", default=str(Path(__file__).with_name("config.json"))
    )
    parser.add_argument("--timeframe", required=True, help="5m、30m 或 4h")
    parser.add_argument(
        "--mode",
        choices=["auto", "daily", "weekly"],
        default="auto",
        help="auto：周一凌晨全量、周二-周日凌晨增量；也可显式指定",
    )
    args = parser.parse_args()
    train(args.config, args.timeframe, args.mode)


if __name__ == "__main__":
    main()
