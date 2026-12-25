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
    label       TEXT,                        -- 中文名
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
    structure         TEXT    NOT NULL DEFAULT 'poly',  -- 结构类型：mono / poly / multi（layer 无法区分 PolyWave 与同层 MultiWave）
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
    locked            INTEGER NOT NULL DEFAULT 0,   -- 1=锁定：不允许删除或改写
    created_at        TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
-- 同一条枢轴路径在同一父浪下只保留一条同波型记录；顶层（parent_wave_id 为空）按 0 参与唯一比较
CREATE UNIQUE INDEX IF NOT EXISTS ux_wave
    ON wave (timeframe, signature, pattern, COALESCE(parent_wave_id, 0));
CREATE INDEX IF NOT EXISTS idx_wave_tf_time    ON wave (timeframe, start_time);
CREATE INDEX IF NOT EXISTS idx_wave_tf_score   ON wave (timeframe, score);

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

-- 组合波浪：把一段连续 MonoWave 与紧邻的 wave 组合成的新波浪（wavecompose 产出）。
-- 与 wave 表完全独立：不参与 rank 排名，生命周期由 wavecompose 每轮“先删后建”维护。
CREATE TABLE IF NOT EXISTS wave_compose (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timeframe       TEXT    NOT NULL,
    degree          INTEGER NOT NULL DEFAULT 1,
    direction       TEXT    NOT NULL CHECK (direction IN ('up', 'down', 'flat')),
    leg_count       INTEGER NOT NULL,
    category        TEXT    NOT NULL CHECK (category IN ('impulse', 'corrective', 'both')),
    structure       TEXT    NOT NULL,           -- poly / multi：组合后仍是 PolyWave 还是 MultiWave
    pattern         TEXT    NOT NULL,           -- 命中的波型名
    score           REAL,                       -- 命中波型的得分
    signature       TEXT    NOT NULL,           -- 完整枢轴路径（MultiWave 用 + 连接子浪签名）
    start_pivot_id  INTEGER NOT NULL,           -- zigzag.sqlite 的 pivot.id（软引用）
    end_pivot_id    INTEGER NOT NULL,
    start_time      TEXT    NOT NULL,
    end_time        TEXT    NOT NULL,
    parent_tf       TEXT,                       -- 种子 wave 的父周期（仅标识来源）
    seed_wave_id    INTEGER,                    -- 种子 wave.id（软引用）
    seed_rank       INTEGER,                    -- 种子在 wave.rank 的名次
    compose_n       INTEGER NOT NULL,           -- 组合段数：mono=2/4/6、junction=3/5/7 浪数、wave=2 条上级 leg、leg=核心 leg 数
    compose_dir     TEXT    NOT NULL CHECK (compose_dir IN ('front', 'back')),  -- 与种子波浪的前后关系
    compose_mode    TEXT    NOT NULL DEFAULT 'mono'
                    CHECK (compose_mode IN ('mono', 'junction', 'wave', 'leg')),  -- mono=mono组+种子浪；junction=相邻非mono浪连接点扩展；wave=本级wave前后接两条上级leg；leg=核心leg+邻leg子leg
    split_before    INTEGER,                    -- junction 模式：连接点之前的腿数
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
-- 同一路径 + 波型 + 模式 + 种子 + N + 方向只保留一条；每轮重建时不会重复堆积
CREATE UNIQUE INDEX IF NOT EXISTS ux_wave_compose
    ON wave_compose (timeframe, signature, pattern, compose_mode, seed_wave_id,
                     compose_n, compose_dir);
CREATE INDEX IF NOT EXISTS idx_wave_compose_tf_time ON wave_compose (timeframe, start_time);

-- 组合波浪的枢轴序列（第一层端点，绘图与标签用）
CREATE TABLE IF NOT EXISTS wave_compose_pivot (
    compose_id     INTEGER NOT NULL REFERENCES wave_compose(id) ON DELETE CASCADE,
    pivot_id       INTEGER NOT NULL,            -- zigzag.sqlite 的 pivot.id（软引用）
    pivot_time     TEXT,                        -- 组合实际使用时间；上级点已对齐到本级极值 K 线
    seq            INTEGER NOT NULL,            -- 0..leg_count
    label          TEXT,                        -- 0=起点；推动浪 1..n；调整浪 a..z
    leg_direction  TEXT,
    PRIMARY KEY (compose_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_wave_compose_pivot_pivot ON wave_compose_pivot (pivot_id);

-- 波浪形态预测：基于“已完成腿链 + 上下级未确认 leg”的规则枚举结果。
-- 每轮按 (timeframe, as_of) 重建；--test 只计算不写库。
-- 所有已完成的腿都来自 pivot.is_confirmed=1，未确认枢轴不作为波型终点参与匹配；
-- 但它是已经形成的枢轴，预测出来的第一个枢轴时间不会早于它。
CREATE TABLE IF NOT EXISTS wave_forecast (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    timeframe           TEXT    NOT NULL,        -- 本级周期（被预测的波型）
    parent_tf           TEXT    NOT NULL,        -- 上级周期（未确认 leg 的来源）
    as_of               TEXT    NOT NULL,        -- 预测生成时间（UTC），同一时刻一批结果
    direction           TEXT    NOT NULL CHECK (direction IN ('up', 'down', 'flat')),
    start_pivot_id      INTEGER NOT NULL,        -- 已确认腿链起点（zigzag.pivot.id，软引用）
    last_pivot_id       INTEGER NOT NULL,        -- 已确认腿链终点
    legs_done           INTEGER NOT NULL,        -- 已完成腿数
    target_legs         INTEGER NOT NULL,        -- 目标波型腿数（奇数）
    legs_needed         INTEGER NOT NULL,        -- 还差几条腿
    pattern             TEXT    NOT NULL,        -- 候选波型名
    weight              REAL    NOT NULL,        -- 归一化权重（同批结果之和为 1）
    soft_score          REAL,                    -- 可行采样里的最高得分
    price_score         REAL,
    duration_score      REAL,
    next_kind           TEXT,                    -- 下一个枢轴类型 high / low
    next_price_lo       REAL,                    -- 下一枢轴价格区间
    next_price_hi       REAL,
    next_time_lo        TEXT,                    -- 下一枢轴时间区间
    next_time_hi        TEXT,
    terminal_price_lo   REAL,                    -- 波型终点价格区间
    terminal_price_hi   REAL,
    terminal_time_lo    TEXT,
    terminal_time_hi    TEXT,
    invalidate_price    REAL,                    -- 否定价格：越过该值即否定本波型
    invalidate_side     TEXT CHECK (invalidate_side IN ('above', 'below') OR invalidate_side IS NULL),
    parent_pending_id   INTEGER,                 -- 上级未确认枢轴（zigzag.pivot.id，软引用）
    parent_pending_probability REAL,             -- 上级未确认枢轴的确认概率
    window_start        TEXT,                    -- 预测窗口（上级 leg）
    window_end          TEXT,
    path_json           TEXT,                    -- 完整点序列：已确认腿链 + legs_needed 个预测枢轴（绘图用）
    created_at          TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_wave_forecast
    ON wave_forecast (timeframe, as_of, start_pivot_id, pattern, target_legs);
CREATE INDEX IF NOT EXISTS idx_wave_forecast_tf ON wave_forecast (timeframe, as_of);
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
    _rebuild_wave_compose(conn)
    if "pivot_time" not in {row["name"] for row in
                            conn.execute("PRAGMA table_info(wave_compose_pivot)")}:
        conn.execute("ALTER TABLE wave_compose_pivot ADD COLUMN pivot_time TEXT")
        logger.info("wave_compose_pivot 增加 pivot_time（保存上级点在本级极值处的准确时间）")
    # 父浪 leg 改由 wave.start_time/父周期枢轴窗口推导，wave.parent_leg 已废弃
    conn.execute("DROP INDEX IF EXISTS idx_wave_parent")
    if "parent_leg" in {row["name"] for row in conn.execute("PRAGMA table_info(wave)")}:
        conn.execute("ALTER TABLE wave DROP COLUMN parent_leg")
        logger.info("wave.parent_leg 已移除（父浪 leg 由时间窗口推导）")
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
        logger.info("wave.parent_leg_label 已移除（父浪 leg 由时间窗口推导）")
    # 绘图需要结构嵌套层级：PolyWave=2、MultiWave=1+最深子浪；旧库补列后由下一次识别回填
    if "layer" not in {row["name"] for row in conn.execute("PRAGMA table_info(wave)")}:
        conn.execute("ALTER TABLE wave ADD COLUMN layer INTEGER NOT NULL DEFAULT 2")
        logger.info("wave 增加 layer（结构嵌套层级，供绘图决定线宽）")
    # 结构类型：layer 不能区分 PolyWave 与只含 MonoWave 的 MultiWave（都是 2），
    # 这里直接落库，避免各处靠 signature 里的 + 号判断；旧库补列后按已存 signature 回填
    if "structure" not in {row["name"] for row in conn.execute("PRAGMA table_info(wave)")}:
        conn.execute("ALTER TABLE wave ADD COLUMN structure TEXT NOT NULL DEFAULT 'poly'")
        conn.execute(
            """UPDATE wave SET structure = CASE
                   WHEN leg_count = 1 THEN 'mono'
                   WHEN instr(signature, '+') > 0 THEN 'multi'
                   ELSE 'poly' END""")
        logger.info("wave 增加 structure（mono / poly / multi）")
    # 波型继承链（extends）晚于建表版本，旧库补列即可，内容由 sync_patterns 写入
    pattern_columns = {row["name"] for row in conn.execute("PRAGMA table_info(wave_pattern)")}
    if "extends" not in pattern_columns:
        conn.execute("ALTER TABLE wave_pattern ADD COLUMN extends TEXT")
        logger.info("wave_pattern 增加 extends（波型的通用上级）")
    if "label" not in pattern_columns:
        conn.execute("ALTER TABLE wave_pattern ADD COLUMN label TEXT")
        logger.info("wave_pattern 增加 label（波型中文名）")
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


def _rebuild_wave_compose(conn):
    """wave_compose 结构迁移：category 支持 both、compose_mode 支持 mono/junction/wave/leg。

    SQLite 不能修改 CHECK 约束，只能重建表；wave_compose_pivot 有外键指向它，
    所以两张表一起改名重建，避免外键停留在 *_legacy 上。旧的 'mono_seed' 迁移为 'mono'。
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'wave_compose'").fetchone()
    if row is None:
        return
    sql = row["sql"] or ""
    columns = {item["name"] for item in conn.execute("PRAGMA table_info(wave_compose)")}
    if ("compose_mode" in columns and "'both'" in sql and "'wave'" in sql
            and "'leg'" in sql and "'mono'" in sql):
        return
    conn.commit()
    kept = {}
    for table in ("wave_compose", "wave_compose_pivot"):
        conn.execute(f"ALTER TABLE {table} RENAME TO {table}_legacy")
        kept[table] = [item["name"] for item in
                       conn.execute(f"PRAGMA table_info({table}_legacy)")]
    for index in ("ux_wave_compose", "idx_wave_compose_tf_time",
                  "idx_wave_compose_pivot_pivot"):
        conn.execute(f"DROP INDEX IF EXISTS {index}")
    conn.executescript(SCHEMA)
    for table, columns in kept.items():
        current = [item["name"] for item in conn.execute(f"PRAGMA table_info({table})")]
        shared = [name for name in columns if name in current]
        # 旧库 CHECK 不允许 'mono'，所以在拷贝时就完成 mono_seed -> mono 的映射
        exprs = [("CASE compose_mode WHEN 'mono_seed' THEN 'mono' ELSE compose_mode END"
                  if table == "wave_compose" and name == "compose_mode" else name)
                 for name in shared]
        conn.execute(f"INSERT INTO {table} ({', '.join(shared)})"
                     f" SELECT {', '.join(exprs)} FROM {table}_legacy")
        conn.execute(f"DROP TABLE {table}_legacy")
    conn.commit()
    logger.info("wave_compose 表已重建：category 支持 both，compose_mode 支持 mono/junction/wave/leg")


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
    # structure 是新列，旧表没有可复制的值：按已存 signature / leg_count 回填一次
    conn.execute(
        """UPDATE wave SET structure = CASE
               WHEN leg_count = 1 THEN 'mono'
               WHEN instr(signature, '+') > 0 THEN 'multi'
               ELSE 'poly' END""")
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
               (name, label, category, is_elliot, leg_count, extends, hard_rules, soft_rules,
                description, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
               ON CONFLICT (name) DO UPDATE SET
                 label = excluded.label,
                 category = excluded.category,
                 is_elliot = excluded.is_elliot,
                 leg_count = excluded.leg_count,
                 extends = excluded.extends,
                 hard_rules = excluded.hard_rules,
                 soft_rules = excluded.soft_rules,
                 description = excluded.description,
                 updated_at = excluded.updated_at""",
            (item["name"], item.get("label", ""), item["category"],
             int(item["is_elliot"]), item["leg_count"],
             item["extends"] or None,
             json.dumps(item["hard_rules"], ensure_ascii=False),
             json.dumps(item["soft_rules"], ensure_ascii=False),
             item["description"]),
        )
    conn.commit()
    return len(descriptors)


FORECAST_COLUMNS = (
    "timeframe", "parent_tf", "as_of", "direction", "start_pivot_id", "last_pivot_id",
    "legs_done", "target_legs", "legs_needed", "pattern", "weight", "soft_score",
    "price_score", "duration_score", "next_kind", "next_price_lo", "next_price_hi",
    "next_time_lo", "next_time_hi", "terminal_price_lo", "terminal_price_hi",
    "terminal_time_lo", "terminal_time_hi", "invalidate_price", "invalidate_side",
    "parent_pending_id", "parent_pending_probability", "window_start", "window_end",
    "path_json",
)


def replace_forecast(conn, timeframe, as_of, rows):
    """重建该周期的预测结果（只保留最新一批），返回写入条数。"""
    conn.execute("DELETE FROM wave_forecast WHERE timeframe = ?", (timeframe,))
    if rows:
        marks = ",".join("?" for _ in FORECAST_COLUMNS)
        conn.executemany(
            f"INSERT INTO wave_forecast ({', '.join(FORECAST_COLUMNS)}) VALUES ({marks})",
            [tuple(row.get(column) for column in FORECAST_COLUMNS) for row in rows])
    conn.commit()
    return len(rows)


def load_forecast(conn, timeframe, as_of=None):
    """读取一批预测结果；as_of 为空时取该周期最新的一批，按权重从高到低。"""
    if as_of is None:
        row = conn.execute(
            "SELECT MAX(as_of) AS value FROM wave_forecast WHERE timeframe = ?",
            (timeframe,)).fetchone()
        as_of = row["value"] if row is not None else None
    if not as_of:
        return []
    rows = conn.execute(
        """SELECT * FROM wave_forecast WHERE timeframe = ? AND as_of = ?
           ORDER BY weight DESC, id""", (timeframe, as_of)).fetchall()
    return [dict(row) for row in rows]


def pattern_counts(conn, timeframe):
    """历史波型频率，作为预测的先验权重（没有识别结果时返回空表）。"""
    rows = conn.execute(
        """SELECT pattern, COUNT(*) AS count FROM wave
           WHERE timeframe = ? GROUP BY pattern""", (timeframe,)).fetchall()
    return {row["pattern"]: int(row["count"]) for row in rows}
