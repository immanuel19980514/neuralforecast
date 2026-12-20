"""tools/wave/wave.py —— 基于 zigzag 枢轴点的波浪识别 CLI。

用法：
    python tools/wave/wave.py
    python tools/wave/wave.py --timeframe 30m
    python tools/wave/wave.py --timeframe 30m --range 202612171420-202612171620
    python tools/wave/wave.py --timeframe 15m --range 20261217-        # end 省略表示到最新

--range 省略时默认取该周期最近 100 根 K 线（含未收盘那根）的 open_time 作为起点。
锁定/解锁见 wavetools.py。

流程：建目录 -> 只读读取 zigzag 枢轴 -> 同步波型规则库 -> 逐父浪 leg 识别 -> 落库排序。
枢轴不复制到本库：wave.sqlite 只存波浪。
"""

import argparse
import json
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402
import db  # noqa: E402
import detect  # noqa: E402
import patterns as pt  # noqa: E402

logger = logging.getLogger("wave")


def run(config_path, timeframe=None, range=None):
    '''
    运行波浪识别流程。
    '''
    config = common.load_config(config_path)
    paths = common.output_paths(config)

    # db / logs / figure 三个目录就绪
    common.ensure_dirs(paths)
    common.setup_logging(config, paths, logger, "wave")

    # 波型是启动时从 patterns/models 目录自动发现的：这里报告加载结果与配置差异
    pt.check_config(config["waves"].get("patterns", []))

    source_path = common.source_database(config)
    logger.info("枢轴数据库: %s", source_path)
    logger.info("波浪数据库: %s", paths["database"])

    conn = db.connect(paths["database"])
    # 识别只需读源库，锁定状态的写入在 wavetools.py 里完成
    source = db.connect_source(source_path, readonly=True)
    try:
        patterns = db.sync_patterns(conn, pt.pattern_descriptors())
        logger.info("波型规则库同步 %d 个模板", patterns)

        # 源库重算会删除/重建枢轴，本库的软引用需要主动清理
        db.prune_orphan_waves(conn, source, list(config["timeframes"]))

        selected = timeframe or config["timeframes"][-1]
        start, end = common.parse_range(range, selected)
        if start is None:
            start = common.default_start(selected, common.DEFAULT_BARS)
            logger.info("未指定 --rang，默认回看最近 %d 根 K 线", common.DEFAULT_BARS)
        logger.info("识别范围: %s ~ %s", common.utc_iso(start), common.utc_iso(end) if end is not None else "最新")

        # 识别波浪
        detail = detect.detect(conn, source, config, selected, start, end)
        logger.info("运行完成: %s", json.dumps(detail, ensure_ascii=False))
        return detail
    except Exception as exc:
        logger.error("运行失败: %s", exc)
        logger.exception("运行失败")
        raise
    finally:
        common.close_logging(logger)
        source.close()
        conn.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="基于 zigzag 枢轴点的波浪识别")
    parser.add_argument("--config",
                        default=str(Path(__file__).resolve().parent / "config.json"),
                        help="配置文件路径，默认 tools/wave/config.json")
    parser.add_argument("--timeframe", help="只识别一个周期，如 30m；默认取 config 中最粗周期")
    parser.add_argument("--range", dest="range",
                        help="时间范围 start-end，如 202612171420-202612171620；"
                             "时间可写 20261217 / 2026121714 / 202612171420 / 20261217142022；"
                             "end 留空表示到最新；省略则取该周期最近 100 根 K 线")
    args = parser.parse_args(argv)

    run(args.config, timeframe=args.timeframe, range=args.range)


if __name__ == "__main__":
    main()
