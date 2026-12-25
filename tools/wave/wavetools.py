"""tools/wave/wavetools.py —— 波浪工具：锁定/解锁波浪，并把波浪画到 K 线图上。

用法：
    python tools/wave/wavetools.py --lock 12,15
    python tools/wave/wavetools.py --unlock 12
    python tools/wave/wavetools.py --lock 20,21 --unlock 12,15

    # 画图：30m 最新一页 K 线（根数取 zigzag 配置的 draw.bars），每个 leg 画得分第一的波浪
    python tools/wave/wavetools.py --figure --timeframe 30m
    # 只画指定 id，K 线窗口自动让它们居中，参数可用全称或首字母
    python tools/wave/wavetools.py --figure 3677,3678 --params z,l,n,r,p
    # 第 1/2/3 名各出一张图（第 k 张只画得分第 k 名），画完自动打开
    python tools/wave/wavetools.py --figure --timeframe 30m --top 3 --params z,l,n,r,p,o,d
    # 只看默认分形
    python tools/wave/wavetools.py --figure --timeframe 30m --top 0

    python tools/wave/wavetools.py --figure --timeframe 5m --top 2 --params z,l,n,r,p,o,c --range 20261217


语义：
- 只有 --figure 才会画图，--params / --timeframe / --range / --top 只是它的修饰参数；
- --figure 带 id 时 --timeframe 可省略，按这些波浪所属周期取最细的；不带 id 时必须给 --timeframe；
- 未给 --range 时默认取该周期最近一页（zigzag 配置的 draw.bars 根）；
- 画布 K 线数量取 zigzag 配置的 draw.bars（一张图最适合的根数）：不足一页向后（再向前）补齐，
  1.5 页以内压成一张，超出则按页切成多张，文件名末尾加 _page1/_page2；--range 同理；
- 文件名只含周期、窗口与 topN（如 30m_202611010000-202611080000_top1.png），
  带 --figure id 时把 id 追加在 topN 后（如 ..._top1_6424_6425.png）；
- --params child(c) 把递归子浪一起画；up(u) 叠加更粗一个周期的 rank=1 波浪（只画线，不画 leg 框）；
- --params wavecompose(w) 把 wave_compose 中的组合波浪单独画成一张 {周期}_{窗口}_compose.png；
- --top 未指定时等于 1，即每个 leg 得分第一的波浪；0 只画默认分形；
- n>1 时逐个名次出图，某 leg 不足 n 名时用它的最后一名；
- wave.locked=1 的波浪不会被识别流程删除或改写；
- 这些波浪引用的枢轴在 zigzag 库置 pivot.locked=1，枢轴重算同样受保护；
- 解锁时，仍被其它锁定波浪引用的枢轴会保持锁定；
- 同一个 id 同时出现在 --lock 与 --unlock 时以 --lock 为准（先解锁、后锁定）。
"""

import argparse
import json
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import chart  # noqa: E402
import common  # noqa: E402
import db  # noqa: E402
import patterns as pt  # noqa: E402

logger = logging.getLogger("wavetools")


def run(config_path, lock=None, unlock=None, figure=None, params=None, timeframe=None,
        range_spec=None, top=None):
    '''
    按 id 锁定/解锁波浪；给了绘图参数时同时生成波浪图。
    '''
    
    top = 1 if top is None else int(top)
    if top < 0:
        top = 0
        logger.warning("--top 不能为负数，已按 0 处理：只画每个 leg 的默认分形")
    # 只有 --figure 才是画图；--params / --timeframe / --range / --top 只是它的修饰参数
    figure_ids = _parse_ids(figure)
    draw = figure is not None
    if not lock and not unlock and not draw:
        raise ValueError("至少需要 --lock / --unlock / --figure 之一")

    config = common.load_config(config_path)
    paths = common.output_paths(config)
    common.ensure_dirs(paths)
    common.setup_logging(config, paths, logger, "wavetools")
    chart.attach_logger(logger)

    # 波型是启动时从 patterns/models 目录自动发现的：这里报告加载结果与配置差异
    pt.check_config(config["waves"].get("patterns", []))

    source_path = common.source_database(config)
    logger.info("波浪数据库: %s", paths["database"])
    logger.info("枢轴数据库: %s", source_path)

    conn = db.connect(paths["database"])
    # 锁定需要把 pivot.locked 写回 zigzag 库，这里用可写连接；纯绘图只读即可
    source = db.connect_source(source_path, readonly=not (lock or unlock))
    try:
        detail = {}
        if lock or unlock:
            lock_ids = _parse_ids(lock)
            unlock_ids = _parse_ids(unlock)
            # 先解锁再锁定：同一个 id 同时出现时最终为锁定状态
            unlocked = (db.set_locked(conn, source, unlock_ids, locked=False)
                        if unlock_ids else 0)
            locked = db.set_locked(conn, source, lock_ids, locked=True) if lock_ids else 0
            detail.update({"locked": locked, "unlocked": unlocked,
                           "lock_ids": lock_ids, "unlock_ids": unlock_ids})

        if draw:
            chosen = chart.parse_params(params)
            detail["figures"] = chart.render(
                conn, source, config, timeframe=timeframe, figure_ids=figure_ids or None,
                params=chosen, top=top, range_spec=range_spec)
            detail["params"] = sorted(chosen)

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


def _parse_ids(text):
    """解析逗号分隔的波浪 id；空值返回空列表。"""
    if not text:
        return []
    try:
        return [int(item.strip()) for item in str(text).split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError(f"波浪 id 必须是逗号分隔的整数，收到 {text!r}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description="锁定/解锁波浪，或把波浪画到 K 线图上")
    parser.add_argument("--config",
                        default=str(Path(__file__).resolve().parent / "config.json"),
                        help="配置文件路径，默认 tools/wave/config.json")

    # 锁定/解锁参数
    parser.add_argument("--lock", help="锁定波浪，逗号分隔的 wave.id，可与 --unlock 同时使用")
    parser.add_argument("--unlock", help="解锁波浪，逗号分隔的 wave.id，可与 --lock 同时使用")

    # 画图参数
    parser.add_argument("--figure", nargs="?", const="", default=None,
                        help="画图开关；不带值时画窗口内所有 leg 的波浪，"
                             "带 id（逗号分隔）时只画这些波浪并让它们居中")    
    parser.add_argument("--timeframe",
                        help="绘图周期，如 30m；--figure 带 id 时可省略（按这些 id 所属周期，"
                             "跨周期取最细的）；不带 id 时必须明确提供")
    parser.add_argument("--params",
                        help="绘图开关，逗号分隔，可全称或首字母："
                             "zigzag(z) / label(l) / name(n) / rect(r) / pattern(p) / "
                             "child(c) / up(u) / delete(d) / open(o) / wavecompose(w)；"
                             "默认全部展示项（wavecompose 除外）；"
                             "up=叠加更粗一个周期的 rank=1 波浪（只画线）；"
                             "w=把 wave_compose 里的组合波浪单独画成一张 *_compose.png")
    parser.add_argument("--range", dest="range",
                        help="绘图时间范围 start-end，如 202612050000-202612161200；"
                             "可写 20261205 / 2026120500 / 202612050000 / 20261205000000；"
                             "end 留空表示到最新；省略则取该周期最近一页"
                             "（zigzag 配置 draw.bars 根）")
    parser.add_argument("--top", type=int, default=None,
                        help="默认值：1。0=每个 leg 只画默认分形；1=画得分第一；"
                             "n>1 按名次逐张出图，第 k 张只画得分第 k 名，"
                             "某 leg 不足 k 名时用它的最后一名")
    args = parser.parse_args(argv)

    run(args.config, lock=args.lock, unlock=args.unlock, figure=args.figure,
        params=args.params, timeframe=args.timeframe, range_spec=args.range, top=args.top)


if __name__ == "__main__":
    main()
