"""wave.sqlite 的表结构、连接管理与锁定维护。

表来源：
- pivot / kline   ：不复制。枢轴属于 tools/zigzag 的 zigzag.sqlite，这里通过只读连接
                   直接读取；`wave.start_pivot_id` / `wave_pivot.pivot_id` 是软引用
                   （SQLite 不支持跨库外键），失效引用由 prune_orphan_waves 清理。
- wave            ：识别出的波浪，一个波浪 = n 条 leg + n+1 个枢轴点。
- wave_pivot      ：wave 与 pivot 的多对多，带浪内序号、标签、价格/时长比例。
- wave_pattern    ：波型（波浪模板）定义，含 is_elliot / category 与规则清单，
                   由 patterns 包（同目录一个文件一个波型，自动发现）在每次运行时同步写入，
                   便于直接用 SQL 查看规则库。
"""

import logging
import sqlite3
from pathlib import Path

logger = logging.getLogger("wave.db")

SCHEMA = """
PRAGMA journal_mode = WAL;

-- 波型定义（波浪模板）：is_elliot=0 表示自定义非艾略特波浪
CREATE TABLE IF NOT EXISTS wave_pattern (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL UNIQUE,     -- impulse / zigzag / flat ...
    category    TEXT    NOT NULL CHECK (category IN ('impulse', 'corrective', 'both')),
                                           -- both = 推动浪与调整浪都适用（如默认分形模板）
    is_elliot   INTEGER NOT NULL DEFAULT 1,  -- 1=艾略特理论中的波型
    leg_count   INTEGER,                     -- 固定浪数；NULL 表示任意奇数浪（分形模板）
    extends     TEXT,                        -- 更通用的同族波型（继承链上一级），NULL=没有上级
    hard_rules  TEXT,                        -- JSON: 硬规则（违反即淘汰）
    soft_rules  TEXT,                        -- JSON: 软规则（连续打分）
    description TEXT,
    updated_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

-- 波浪
CREATE TABLE IF NOT EXISTS wave (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    timeframe         TEXT    NOT NULL,
    degree            INTEGER NOT NULL DEFAULT 1,   -- 周期层级，最小周期为 1
    direction         TEXT    NOT NULL CHECK (direction IN ('up', 'down', 'flat')),
    leg_count         INTEGER NOT NULL,             -- 浪数（奇数）
    category          TEXT    NOT NULL CHECK (category IN ('impulse', 'corrective')),
    layer             INTEGER NOT NULL DEFAULT 2,   -- 结构嵌套层级：MonoWave=1、PolyWave=2、MultiWave=最深子浪+1（绘图线宽）
    pattern           TEXT    NOT NULL,             -- 命中的波型名（fractal 表示默认分形）
    start_pivot_id    INTEGER NOT NULL,             -- zigzag.sqlite 的 pivot.id（软引用）
    end_pivot_id      INTEGER NOT NULL,
    start_time        TEXT    NOT NULL,
    end_time          TEXT    NOT NULL,
    net_change        REAL,
    price_ratios      TEXT,                         -- JSON 数组，长度 leg_count-1
    duration_ratios   TEXT,                         -- JSON 数组，长度 leg_count-1
    price_score       REAL,                         -- 价格比例与斐波那契的贴合度
    duration_score    REAL,                         -- 时长比例的贴合度
    rule_score        REAL,                         -- 该波型 soft 规则的满足度
    structure_score   REAL,                         -- 已废弃：恒为常数，新数据写 NULL
    coverage_score    REAL,                         -- 已废弃：由切分构造保证恒为 1，新数据写 NULL
    score             REAL,                         -- 三维加权（price / rule / duration）
    prob              REAL,                         -- 同窗口候选 softmax 相对概率（含默认分形基线；
                                                    -- 被 top_k 截掉的候选仍占概率质量，故已存行之和可能 < 1）
    margin            REAL,                         -- 同窗口第一名与第二名的得分差；窗口只有一个候选时为 NULL
    entropy           REAL,                         -- 同窗口候选的归一化熵（0=唯一解，1=全部一样可信）
    rank              INTEGER,                      -- 同一父浪 leg 内的得分排名（1 起），分形与候选一起排
    signature         TEXT    NOT NULL,             -- 起止枢轴 id；MultiWave 用 + 连接各子浪签名
    parent_tf         TEXT,                         -- 识别窗口所属的父周期（仅标识来源，不表示父子关系）
    parent_wave_id    INTEGER REFERENCES wave(id) ON DELETE SET NULL,  -- 递归父浪：子浪挂到所属 MultiWave
    parent_leg        INTEGER,                      -- 父级枢轴的全局 seq：该子波浪对应以它为起点的那条父浪 leg
    locked            INTEGER NOT NULL DEFAULT 0,   -- 1=锁定：不允许删除或改写
    created_at        TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
-- 同一条枢轴路径在同一父浪下只保留一条同波型记录；顶层（parent_wave_id 为空）按 0 参与唯一比较
CREATE UNIQUE INDEX IF NOT EXISTS ux_wave
    ON wave (timeframe, signature, pattern, COALESCE(parent_wave_id, 0));
CREATE INDEX IF NOT EXISTS idx_wave_tf_time    ON wave (timeframe, start_time);
CREATE INDEX IF NOT EXISTS idx_wave_tf_score   ON wave (timeframe, score);
CREATE INDEX IF NOT EXISTS idx_wave_parent     ON wave (parent_tf, parent_leg);

-- wave 与 pivot 多对多：一个 n 浪波浪有 n+1 条记录（seq=0 为起点）
CREATE TABLE IF NOT EXISTS wave_pivot (
    wave_id        INTEGER NOT NULL REFERENCES wave(id)  ON DELETE CASCADE,
    pivot_id       INTEGER NOT NULL,            -- zigzag.sqlite 的 pivot.id（软引用）
    seq            INTEGER NOT NULL,            -- 0..leg_count
    label          TEXT,                        -- 0=起点；推动浪 1..n；调整浪 a..z
    leg_direction  TEXT CHECK (leg_direction IN ('up', 'down', 'flat') OR leg_direction IS NULL),
    price_ratio    REAL,                        -- |leg_k| / |leg_{k-1}|，k>=2
    duration_ratio REAL,                        -- dur_k / dur_{k-1}，k>=2
    PRIMARY KEY (wave_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_wave_pivot_pivot ON wave_pivot (pivot_id);
"""


def connect(path):
    """打开（必要时创建）波浪库，并把旧的“枢轴副本”结构重建掉。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    _migrate(conn)
    _rebuild_wave_table(conn)
    # 波型只声明上涨形态，下跌由 evaluate 镜像价格后自动适用，direction 字段已废弃
    if "direction" in {row["name"] for row in conn.execute("PRAGMA table_info(wave_pattern)")}:
        conn.execute("ALTER TABLE wave_pattern DROP COLUMN direction")
        logger.info("wave_pattern.direction 已移除（下跌由镜像价格自动适用）")
    # 波型类别取值 any -> both；表内容每轮由 sync_patterns 重新写入，重建无损
    table = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'wave_pattern'").fetchone()
    if table and "'any'" in table["sql"]:
        conn.execute("DROP TABLE wave_pattern")
        conn.executescript(SCHEMA)
        logger.info("wave_pattern 类别 any 已改为 both，表已重建")
    # 父浪 leg 标签是 parent_leg 的派生物，且与父波自身的标签约定冲突，已废弃
    if "parent_leg_label" in {row["name"] for row in conn.execute("PRAGMA table_info(wave)")}:
        conn.execute("ALTER TABLE wave DROP COLUMN parent_leg_label")
        logger.info("wave.parent_leg_label 已移除（标签由 parent_leg 派生）")
    # 绘图需要结构嵌套层级：PolyWave=2、MultiWave=1+最深子浪；旧库补列后由下一次识别回填
    if "layer" not in {row["name"] for row in conn.execute("PRAGMA table_info(wave)")}:
        conn.execute("ALTER TABLE wave ADD COLUMN layer INTEGER NOT NULL DEFAULT 2")
        logger.info("wave 增加 layer（结构嵌套层级，供绘图决定线宽）")
    # 波型继承链（extends）晚于建表版本，旧库补列即可，内容由 sync_patterns 写入
    if "extends" not in {row["name"] for row in conn.execute("PRAGMA table_info(wave_pattern)")}:
        conn.execute("ALTER TABLE wave_pattern ADD COLUMN extends TEXT")
        logger.info("wave_pattern 增加 extends（波型的通用上级）")
    # 同窗口候选的相对概率（prob/margin/entropy），旧库补列后由下一次识别回填
    wave_columns = {row["name"] for row in conn.execute("PRAGMA table_info(wave)")}
    for column, ddl in (("prob", "REAL"), ("margin", "REAL"), ("entropy", "REAL")):
        if column not in wave_columns:
            conn.execute(f"ALTER TABLE wave ADD COLUMN {column} {ddl}")
            logger.info("wave 增加 %s（同窗口候选的相对概率）", column)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.commit()
    return conn


def connect_source(path, readonly=True):
    """打开 zigzag.sqlite：识别时只读，锁定命令需要回写 pivot.locked 时用可写。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到 zigzag 数据库: {path}")
    mode = "ro" if readonly else "rw"
    conn = sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _migrate(conn):
    """旧版本 wave.sqlite 存有 pivot/kline 副本且 wave 带跨库外键，这里重建为只存波浪。

    波浪行本身保留（自包含 start_time/end_time/比例组合），失效的枢轴引用
    由 prune_orphan_waves 在每次识别前清理。
    """
    tables = {row["name"] for row in
              conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    legacy = ("kline" in tables or "pivot" in tables
              or _references_pivot(conn, "wave") or _references_pivot(conn, "wave_pivot"))
    if not legacy:
        return

    conn.commit()
    kept = {}
    for table in ("wave", "wave_pivot"):
        if table in tables:
            conn.execute(f"ALTER TABLE {table} RENAME TO {table}_legacy")
            kept[table] = [row["name"] for row in
                           conn.execute(f"PRAGMA table_info({table}_legacy)")]
    conn.execute("DROP TABLE IF EXISTS kline")
    conn.execute("DROP TABLE IF EXISTS pivot")
    # 索引名被 legacy 表占用，先删掉，SCHEMA 才能把索引建到新表上
    for index in ("idx_wave_tf_time", "idx_wave_tf_score", "idx_wave_parent",
                  "idx_wave_pivot_pivot"):
        conn.execute(f"DROP INDEX IF EXISTS {index}")
    conn.executescript(SCHEMA)
    for table, columns in kept.items():
        current = [row["name"] for row in conn.execute(f"PRAGMA table_info({table})")]
        shared = ", ".join(name for name in columns if name in current)
        conn.execute(f"INSERT INTO {table} ({shared}) SELECT {shared} FROM {table}_legacy")
        conn.execute(f"DROP TABLE {table}_legacy")
    conn.commit()
    logger.info("wave.sqlite 已重建：取消 pivot/kline 副本，波浪行保留")


def _rebuild_wave_table(conn):
    """wave 表结构迁移：唯一键改为 (timeframe, signature, pattern)，去掉派生列。

    旧版把波型拼在 signature 末尾，pattern 列是重复信息；现 signature 只表示
    枢轴路径（MultiWave 用 + 连接子浪），同一条路径命中不同波型各占一行。
    派生列 is_elliot / label_seq / wave_class 也随这次重建去掉：
    - is_elliot 由 pattern 决定；
    - label_seq 由 category + leg_count 决定；
    - wave_class 由 pattern='fractal' 判断（每个识别窗口必有且只有一条分形）。
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'wave'").fetchone()
    if row is None:
        return
    columns = {item["name"] for item in conn.execute("PRAGMA table_info(wave)")}
    # 旧表把唯一键写在表定义里（UNIQUE (timeframe, signature, pattern)），
    # 新表改为带 COALESCE(parent_wave_id, 0) 的独立唯一索引 ux_wave
    legacy_unique = "UNIQUE (timeframe, signature, pattern)" in (row["sql"] or "")
    if not legacy_unique and "wave_class" not in columns:
        return

    conn.commit()
    kept = {}
    for table in ("wave", "wave_pivot"):
        conn.execute(f"ALTER TABLE {table} RENAME TO {table}_legacy")
        kept[table] = [item["name"] for item in
                       conn.execute(f"PRAGMA table_info({table}_legacy)")]
    # 索引名被 legacy 表占用，先删掉，SCHEMA 才能把索引建到新表上
    for index in ("ux_wave", "idx_wave_tf_time", "idx_wave_tf_score", "idx_wave_parent",
                  "idx_wave_pivot_pivot"):
        conn.execute(f"DROP INDEX IF EXISTS {index}")
    conn.executescript(SCHEMA)
    for table, columns in kept.items():
        current = [item["name"] for item in conn.execute(f"PRAGMA table_info({table})")]
        shared = ", ".join(name for name in columns if name in current)
        conn.execute(f"INSERT INTO {table} ({shared}) SELECT {shared} FROM {table}_legacy")
        conn.execute(f"DROP TABLE {table}_legacy")
    conn.commit()
    logger.info("wave 表已重建：唯一键 (timeframe, signature, pattern)，派生列 wave_class 等已移除")


def _references_pivot(conn, table):
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
                       (table,)).fetchone()
    return row is not None and "REFERENCES pivot" in (row["sql"] or "")


def prune_orphan_waves(conn, source, timeframes):
    """删除源库中已不存在的枢轴所对应的波浪（软引用需自行清理）。"""
    removed = 0
    for timeframe in timeframes:
        ids = {row["id"] for row in
               source.execute("SELECT id FROM pivot WHERE timeframe = ?", (timeframe,))}
        rows = conn.execute(
            "SELECT id, start_pivot_id, end_pivot_id FROM wave WHERE timeframe = ?",
            (timeframe,)).fetchall()
        orphan = [(row["id"],) for row in rows
                  if row["start_pivot_id"] not in ids or row["end_pivot_id"] not in ids]
        if orphan:
            conn.executemany("DELETE FROM wave WHERE id = ?", orphan)
            removed += len(orphan)
    conn.commit()
    if removed:
        logger.info("清理失效波浪 %d 条（源库枢轴已不存在）", removed)
    return removed


def set_locked(conn, source, wave_ids, locked):
    """锁定/解锁波浪，并同步 zigzag.sqlite 的 pivot.locked（锁定状态的唯一来源）。"""
    marks = ",".join("?" for _ in wave_ids)
    changed = conn.execute(
        f"UPDATE wave SET locked = ? WHERE id IN ({marks})",
        (1 if locked else 0, *wave_ids)).rowcount
    if not changed:
        return 0

    pivots = {row[0] for row in conn.execute(
        f"SELECT pivot_id FROM wave_pivot WHERE wave_id IN ({marks})", tuple(wave_ids))}
    if not locked:
        # 仍被其它锁定波浪占用的枢轴保持锁定
        pivots -= {row[0] for row in conn.execute(
            """SELECT DISTINCT wp.pivot_id FROM wave_pivot wp
               JOIN wave w ON w.id = wp.wave_id WHERE w.locked = 1""")}
    source.executemany("UPDATE pivot SET locked = ? WHERE id = ?",
                       [(1 if locked else 0, pivot_id) for pivot_id in sorted(pivots)])
    source.commit()
    conn.commit()
    logger.info("波浪 %s %s：%d 条波浪，%d 个枢轴同步到 zigzag 库",
                wave_ids, "锁定" if locked else "解锁", changed, len(pivots))
    return changed


def sync_patterns(conn, descriptors):
    """把 Python 里声明的波型写入 wave_pattern，保证数据库可直接查看规则库。"""
    import json
    for item in descriptors:
        conn.execute(
            """INSERT INTO wave_pattern
               (name, category, is_elliot, leg_count, extends, hard_rules, soft_rules,
                description, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
               ON CONFLICT (name) DO UPDATE SET
                 category = excluded.category,
                 is_elliot = excluded.is_elliot,
                 leg_count = excluded.leg_count,
                 extends = excluded.extends,
                 hard_rules = excluded.hard_rules,
                 soft_rules = excluded.soft_rules,
                 description = excluded.description,
                 updated_at = excluded.updated_at""",
            (item["name"], item["category"], int(item["is_elliot"]), item["leg_count"],
             item["extends"] or None,
             json.dumps(item["hard_rules"], ensure_ascii=False),
             json.dumps(item["soft_rules"], ensure_ascii=False),
             item["description"]),
        )
    conn.commit()
    return len(descriptors)
