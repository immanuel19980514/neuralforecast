"""tools/zigzag/zigzag.py —— 多周期 ZigZag 枢轴点识别 CLI 入口。

用法：
    python tools/zigzag/zigzag.py --timeframes 5m,15m,30m
    python tools/zigzag/zigzag.py --config tools/zigzag/config.json
    python tools/zigzag/zigzag.py --config tools/zigzag/config.json --timeframes 5m,30m

波浪识别已迁到 tools/wave，本工具只负责取数、计算枢轴与出图。
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import chart  # noqa: E402
import data  # noqa: E402
import db  # noqa: E402
import pivots  # noqa: E402

logger = logging.getLogger("zigzag")


def setup_logging(config):
    paths = data.output_paths(config)
    paths["logs_dir"].mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")
    log_file = paths["logs_dir"] / f"zigzag_{now.strftime('%Y%m%d')}.log"
    level = getattr(logging, str(config.get("logging", {}).get("level", "INFO")).upper(),
                    logging.INFO)
    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(log_file, mode="a", encoding="utf-8"),
                    logging.StreamHandler()):
        handler.setLevel(level)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.info("日志文件: %s", log_file)


def close_logging():
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)


def run(config_path, timeframes=None, erase=False, update=1):
    """erase=True 时先清理对齐起点之后的非锁定枢轴，再从头重算。

    update：整窗重算时的更新标记（1~5），已有枢轴保留并更新，新枢轴写入该值。
    """
    config = data.load_config(config_path)
    selected = list(config["timeframes"])
    if timeframes:
        #--timeframes必须在config.json中存在，否则报错。如果--timeframe没有，则使用配置文件中所有的周期
        chosen = [tf.strip() for tf in timeframes.split(",") if tf.strip()]
        missing = [tf for tf in chosen if tf not in config["timeframes"]]
        if missing:
            raise ValueError(f"配置中不存在周期: {missing}，可选 {list(config['timeframes'])}")
        selected = chosen
        config["timeframes"] = {tf: config["timeframes"][tf] for tf in selected}

    setup_logging(config)
    database = data.output_paths(config)["database"]
    conn = db.connect(database)
    started = data.utc_iso(pd.Timestamp.now(tz="UTC"))
    logger.info("开始运行: 周期=%s 数据库=%s 开始时间=%s",
                selected, database, started)

    try:
        # 加载每个周期的数据，返回最新 history_bars 根。非binance原生周期，通过resample计算。
        bars = {}
        for timeframe in selected:
            bars[timeframe] = data.load_bars(config, timeframe)

        # --erase：从各周期共同覆盖的起点清理非锁定枢轴
        seed_limit = pivots.erase(conn, selected, bars) if erase else None

        # 各周期都从 K 线窗口起点整窗重算，不再按"最后枢轴"做对齐/回退；
        # 这里只需要建立粗 -> 细的父子配对，父级算完后把枢轴注入子级作为锚点。
        ordered = sorted(selected, key=lambda tf: data.TIMEFRAME_MINUTES[tf], reverse=True)
        pairs = list(zip(ordered, ordered[1:]))

        stats = {}
        parent_map = {child: parent for parent, child in pairs}
        # 粗 -> 细：父级先算完并注入锚点，子周期再带着锚点计算自身枢轴。
        for timeframe in sorted(selected, key=lambda tf: data.TIMEFRAME_MINUTES[tf],
                                reverse=True):
            stats[timeframe] = pivots.sync(
                conn, config, timeframe, bars[timeframe], seed_limit=seed_limit,
                parent=parent_map.get(timeframe), update=update,
            )

        figures = chart.render(conn, config, selected, bars)

        detail = {
            "erase_anchor": seed_limit,
            "pivots_inserted": {tf: stats[tf]["inserted"] for tf in selected},
            "pivots_updated": {tf: stats[tf]["updated"] for tf in selected},
            "parent_anchors_injected": {tf: stats[tf]["injected"] for tf in selected},
            "pending": {tf: (stats[tf]["pending"] or {}).get("probability")
                        for tf in selected},
            "figures": figures,
        }
        logger.info("运行完成: 状态=ok 开始时间=%s 结束时间=%s ",
                    started, data.utc_iso(pd.Timestamp.now(tz="UTC")))
        return detail
    except Exception as exc:
        logger.error("运行失败: 状态=error 开始时间=%s 结束时间=%s 错误=%s",
                     started, data.utc_iso(pd.Timestamp.now(tz="UTC")), exc)
        logger.exception("运行失败")
        raise
    finally:
        close_logging()
        conn.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="多周期 ZigZag 枢轴点识别")
    parser.add_argument("--config",
                        default=str(Path(__file__).resolve().parent / "config.json"),
                        help="配置文件路径，默认 tools/zigzag/config.json")
    parser.add_argument("--timeframes", help="只处理指定周期，逗号分隔，如 5m,15m,30m")
    parser.add_argument("--erase", action="store_true",
                        help="从各周期共同覆盖的起点清理所有非锁定枢轴后重算"
                             "（锁定枢轴始终保留）")
    parser.add_argument("--update", type=int, choices=(1, 2, 3, 4, 5), default=1,
                        help="从当前数据窗口起点整窗重算，已有枢轴保留并更新、"
                             "不存在则新增；同时取 config 里 zigzag.default.update 的第 N 组"
                             "参数（超出取最后一组），新增枢轴的 update 字段也写入该值（默认 1）")
    args = parser.parse_args(argv)
    run(args.config, timeframes=args.timeframes, erase=args.erase, update=args.update)


if __name__ == "__main__":
    main()
