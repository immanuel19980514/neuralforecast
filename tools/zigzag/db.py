"""ZigZag 工具的 SQLite 表结构与连接管理。

设计要点：
- kline  ：只保存“枢轴所在的 K 线”，所有周期共表，用 timeframe 区分；整窗 K 线不落库。
- pivot  ：枢轴视角，记录每个枢轴点价格、类型、HH/LL、是否确认、未确认概率、
           锁定状态（直接维护）与注入来源周期（anchor_tf）。

波浪识别已迁到 tools/wave，通过 wave.sqlite 操作本库的 pivot/kline，这里不再建 wave 表。
"""

import sqlite3
from pathlib import Path

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- K 线视角：只保存枢轴所在的 K 线（整窗 K 线可由数据源重建，不必入库）
CREATE TABLE IF NOT EXISTS kline (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timeframe   TEXT    NOT NULL,              -- 5m / 15m / 30m ...
    open_time   TEXT    NOT NULL,              -- UTC 开盘时间 ISO8601
    open        REAL    NOT NULL,
    high        REAL    NOT NULL,
    low         REAL    NOT NULL,
    close       REAL    NOT NULL,
    volume      REAL,
    is_pending  INTEGER NOT NULL DEFAULT 0,    -- 1=未确认的候选枢轴（0 即已确认枢轴）
    pivot_id    INTEGER REFERENCES pivot(id) ON DELETE SET NULL,
    UNIQUE (timeframe, open_time)
);
CREATE INDEX IF NOT EXISTS idx_kline_tf_time    ON kline (timeframe, open_time);
CREATE INDEX IF NOT EXISTS idx_kline_tf_pending ON kline (timeframe, is_pending);

-- 枢轴观点视角：所有枢轴点信息
CREATE TABLE IF NOT EXISTS pivot (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    timeframe     TEXT    NOT NULL,
    kind          TEXT    NOT NULL CHECK (kind IN ('high', 'low')),
    pivot_time    TEXT    NOT NULL,             -- 枢轴所在 K 线开盘时间
    price         REAL    NOT NULL,
    is_confirmed  INTEGER NOT NULL DEFAULT 1,   -- 0=候选枢轴（未确认）
    probability   REAL,                         -- 未确认枢轴的确认概率 0~1
    hh_ll         TEXT    CHECK (hh_ll IN ('HH', 'LH', 'HL', 'LL') OR hh_ll IS NULL),
    prev_pivot_id INTEGER REFERENCES pivot(id) ON DELETE SET NULL,
    deviation     REAL,                         -- 与上一枢轴点的实际价格偏离
    confirm_time  TEXT,                         -- 确认该枢轴的 K 线时间（non-repainting 的证据）
    anchor_tf     TEXT,                         -- 源头注入周期：父级枢轴注入子周期时记录最初的注入方（30m->15m->5m 记 30m）
    locked        INTEGER NOT NULL DEFAULT 0,   -- 1=锁定：不允许删除或改写（由波浪工具写入维护）
    "update"      INTEGER NOT NULL DEFAULT 1,   -- 新增枢轴时的更新标记（1~5）
    update_at     TEXT,                         -- 最近一次修改该枢轴的时间（UTC ISO8601）
    created_at    TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    UNIQUE (timeframe, pivot_time)
);
CREATE INDEX IF NOT EXISTS idx_pivot_tf_time ON pivot (timeframe, pivot_time);
CREATE INDEX IF NOT EXISTS idx_pivot_tf_conf ON pivot (timeframe, is_confirmed);

-- 未确认枢轴的候选快照：每次运行记录一条，供回溯“候选最终是否被确认”与特征分布。
-- 只记录，不参与识别；outcome 在后续运行中被回填。
CREATE TABLE IF NOT EXISTS pivot_candidate (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    timeframe            TEXT    NOT NULL,
    as_of                TEXT    NOT NULL,      -- 本次计算的运行时间（UTC）
    kind                 TEXT    NOT NULL CHECK (kind IN ('high', 'low')),
    pivot_time           TEXT    NOT NULL,      -- 候选极值所在 K 线开盘时间
    price                REAL    NOT NULL,
    last_pivot_id        INTEGER,               -- 上一已确认枢轴（软引用）
    bars_since           INTEGER,               -- 候选极值到最新 K 线的根数
    need                 REAL,                  -- 确认所需反转幅度（n×ATR）
    rev_ratio            REAL,                  -- 已反转幅度 / need
    age_ratio            REAL,                  -- 存活根数 / depth
    ext_ratio            REAL,                  -- 与上一枢轴价差 / need
    probability          REAL,                  -- 当时的确认概率（与 pivot.probability 同口径）
    outcome              TEXT    NOT NULL DEFAULT 'pending'
                         CHECK (outcome IN ('pending', 'confirmed', 'rejected')),
    outcome_pivot_id     INTEGER,               -- 确认后对应的 pivot.id（软引用）
    outcome_confirm_time TEXT,                  -- 确认该枢轴的 K 线时间
    created_at           TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_pivot_candidate
    ON pivot_candidate (timeframe, kind, pivot_time);
CREATE INDEX IF NOT EXISTS idx_pivot_candidate_tf
    ON pivot_candidate (timeframe, outcome);

-- 旧版本遗留表：波浪识别与 wave_pivot 关联已迁到 tools/wave，
-- 由 _migrate 先把 wave.locked 落到 pivot.locked，再删除这两张表。
-- 运行摘要改为写入日志，增量状态可由 pivot/kline 推导
DROP TABLE IF EXISTS run_log;
DROP TABLE IF EXISTS sync_state;
"""


def connect(path):
    """打开（必要时创建）数据库并确保表结构存在。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    _migrate(conn)
    conn.commit()
    return conn


def _migrate(conn):
    """删除旧版本遗留字段，补齐新增字段，并清掉非枢轴的 K 线。"""
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(pivot)")}
    if "bar_index" in columns:
        conn.execute("ALTER TABLE pivot DROP COLUMN bar_index")
    if "anchor_tf" not in columns:
        conn.execute("ALTER TABLE pivot ADD COLUMN anchor_tf TEXT")
    if "locked" not in columns:
        conn.execute("ALTER TABLE pivot ADD COLUMN locked INTEGER NOT NULL DEFAULT 0")
    if "update" not in columns:
        conn.execute('ALTER TABLE pivot ADD COLUMN "update" INTEGER NOT NULL DEFAULT 1')
    if "update_at" not in columns:
        conn.execute("ALTER TABLE pivot ADD COLUMN update_at TEXT")
    if "seq" in columns:
        conn.execute("ALTER TABLE pivot DROP COLUMN seq")
    _drop_legacy_wave_tables(conn)
    # kline 只保存枢轴所在的 K 线，is_pivot 恒为 1，已由 is_pending 取代
    kline_columns = {row["name"] for row in conn.execute("PRAGMA table_info(kline)")}
    if "is_pivot" in kline_columns:
        conn.execute("DROP INDEX IF EXISTS idx_kline_tf_pivot")
        conn.execute("ALTER TABLE kline DROP COLUMN is_pivot")
    # kline 只保存枢轴所在的 K 线：没有枢轴引用的行都是历史残留
    conn.execute("DELETE FROM kline WHERE pivot_id IS NULL")


def _drop_legacy_wave_tables(conn):
    """把旧 wave.locked 落到 pivot.locked 后删掉波浪表（波浪已迁到 tools/wave）。

    pivot.locked 现在是唯一来源，迁移只做“或”合并，不覆盖已有的人工锁定。
    """
    tables = {row["name"] for row in
              conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "wave" not in tables:
        return
    if "wave_pivot" in tables:
        conn.execute(
            """UPDATE pivot SET locked = 1
               WHERE id IN (SELECT wp.pivot_id FROM wave_pivot wp
                            JOIN wave w ON w.id = wp.wave_id WHERE w.locked = 1)"""
        )
    conn.execute("DROP TABLE IF EXISTS wave_pivot")
    conn.execute("DROP TABLE IF EXISTS wave")
