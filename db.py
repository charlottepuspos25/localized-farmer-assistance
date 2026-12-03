"""
db.py - SQLite storage layer (create / read / update / delete / import).

Only anonymised fields are stored. To move to MySQL or PostgreSQL later, replace the
_conn() function and the SQL placeholders (? -> %s); the rest of the app only calls the
functions in this module.
"""
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

import config as C

DB_PATH = Path(__file__).with_name("farmers.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS farmers (
    farmer_id        TEXT PRIMARY KEY,
    barangay         TEXT NOT NULL,
    age_group        TEXT,
    sex              TEXT,
    farm_size_ha     REAL,
    crop_type        TEXT,
    land_tenure      TEXT,
    years_farming    REAL,
    assistance_type  TEXT,
    assistance_year  INTEGER,
    assistance_count INTEGER
)"""

# Column names that look like personal identifiers: such files are refused on import
PII_PATTERN = re.compile(r"(name|phone|mobile|contact|email|address|birth|dob|gps|latitude|longitude|"
                         r"philsys|rsbsa|tin|ssn|id_number|signature)", re.I)


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute(SCHEMA)
    return conn


def _py(v):
    """Convert pandas/numpy values to plain Python values (NaN -> None) for SQLite."""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def init_db(seed_fn: Optional[Callable[[], pd.DataFrame]] = None) -> None:
    """Create the database; seed it with demo data only the very first time (file did not exist)."""
    existed = DB_PATH.exists()
    with closing(_conn()) as c:
        c.commit()
    if not existed and seed_fn is not None:
        replace_all(seed_fn())


def read_all() -> pd.DataFrame:
    with closing(_conn()) as c:
        df = pd.read_sql_query(f"SELECT {', '.join(C.COLUMNS)} FROM farmers ORDER BY farmer_id", c)
    return df


def is_demo(df: pd.DataFrame) -> bool:
    return len(df) > 0 and bool(df["farmer_id"].astype(str).str.startswith("SYN-").all())


# ----------------------------------------------------------------------------
# NORMALISATION & VALIDATION
# ----------------------------------------------------------------------------
def find_pii_columns(columns) -> list:
    extra = [c for c in columns if c not in C.COLUMNS]
    return [c for c in extra if PII_PATTERN.search(str(c))]


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the known columns, tidy text/case, coerce numbers. Missing values stay missing."""
    out = pd.DataFrame({c: df[c] if c in df.columns else np.nan for c in C.COLUMNS})
    ids = [str(v).strip() if pd.notna(v) and str(v).strip() else None for v in out["farmer_id"]]
    out["farmer_id"] = pd.Series(ids, index=out.index, dtype="object")      # object dtype so new codes can be assigned
    for c in C.TEXT_COLS:
        out[c] = out[c].map(lambda v: re.sub(r"[_]+", " ", str(v)).strip().title()
                            if pd.notna(v) and str(v).strip() != "" else np.nan)
    out["age_group"] = out["age_group"].str.replace("–", "-", regex=False)
    for c in C.NUM_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    none = out["assistance_type"] == "None"                       # no assistance -> count 0, no year
    out.loc[none, "assistance_count"] = 0
    out.loc[none, "assistance_year"] = np.nan
    return out


def validate_record(rec: dict) -> list:
    """Return a list of error messages (empty list = valid). Used by the add / edit forms."""
    e = []
    if not str(rec.get("barangay", "")).strip():
        e.append("Barangay is required.")
    if rec.get("age_group") not in C.AGE_ORDER:
        e.append("Choose a valid age group.")
    if rec.get("sex") not in C.SEXES:
        e.append("Choose a valid sex.")
    if rec.get("crop_type") not in C.CROPS:
        e.append("Choose a valid crop type.")
    if rec.get("land_tenure") not in C.TENURES:
        e.append("Choose a valid land tenure.")
    if not (0 < rec.get("farm_size_ha", 0) <= 500):
        e.append("Farm size must be greater than 0 and at most 500 ha.")
    if not (0 <= rec.get("years_farming", -1) <= 70):
        e.append("Years of farming must be between 0 and 70.")
    if rec.get("assistance_type") not in C.ASSIST_TYPES:
        e.append("Choose a valid assistance type.")
    elif rec["assistance_type"] == "None":
        if rec.get("assistance_count") not in (0, None):
            e.append("Assistance type 'None' must have an assistance count of 0.")
    else:
        if not (1 <= (rec.get("assistance_count") or 0) <= 50):
            e.append("Assisted farmers need an assistance count of at least 1.")
        if not (1990 <= (rec.get("assistance_year") or 0) <= 2100):
            e.append("Enter a valid assistance year (1990-2100).")
    return e


# ----------------------------------------------------------------------------
# CRUD
# ----------------------------------------------------------------------------
def next_id() -> str:
    """Next anonymous code for user-added farmers: BNW-0001, BNW-0002, ..."""
    with closing(_conn()) as c:
        rows = c.execute("SELECT farmer_id FROM farmers WHERE farmer_id LIKE 'BNW-%'").fetchall()
    nums = [int(m.group(1)) for (i,) in rows if (m := re.match(r"BNW-(\d+)$", i))]
    return f"BNW-{(max(nums) + 1) if nums else 1:04d}"


def insert_row(rec: dict) -> None:
    """Insert one record. Raises sqlite3.IntegrityError if farmer_id already exists."""
    with closing(_conn()) as c:
        c.execute(f"INSERT INTO farmers ({', '.join(C.COLUMNS)}) VALUES ({', '.join('?' * len(C.COLUMNS))})",
                  [_py(rec.get(k)) for k in C.COLUMNS])
        c.commit()


def update_row(farmer_id: str, rec: dict) -> None:
    sets = ", ".join(f"{k} = ?" for k in C.DATA_COLUMNS)
    with closing(_conn()) as c:
        c.execute(f"UPDATE farmers SET {sets} WHERE farmer_id = ?", [_py(rec.get(k)) for k in C.DATA_COLUMNS] + [farmer_id])
        c.commit()


def delete_rows(ids: list) -> int:
    with closing(_conn()) as c:
        cur = c.executemany("DELETE FROM farmers WHERE farmer_id = ?", [(i,) for i in ids])
        c.commit()
        return cur.rowcount


def _rows(df: pd.DataFrame) -> list:
    return [[_py(v) for v in row] for row in df[C.COLUMNS].itertuples(index=False, name=None)]


def replace_all(df: pd.DataFrame) -> int:
    """Delete everything and load `df` (new ids are generated for rows without a farmer_id)."""
    d = normalize_df(df)
    missing = d["farmer_id"].isna()
    d.loc[missing, "farmer_id"] = [f"BNW-{i:04d}" for i in range(1, int(missing.sum()) + 1)]
    d = d.drop_duplicates("farmer_id")
    with closing(_conn()) as c:
        c.execute("DELETE FROM farmers")
        c.executemany(f"INSERT INTO farmers ({', '.join(C.COLUMNS)}) VALUES ({', '.join('?' * len(C.COLUMNS))})", _rows(d))
        c.commit()
    return len(d)


def append_df(df: pd.DataFrame) -> tuple:
    """Add rows to the table. Duplicate farmer_ids are skipped. Returns (added, skipped)."""
    d = normalize_df(df)
    missing = d["farmer_id"].isna()
    if missing.any():
        start = int(next_id().split("-")[1])
        d.loc[missing, "farmer_id"] = [f"BNW-{start + i:04d}" for i in range(int(missing.sum()))]
    d = d.drop_duplicates("farmer_id")
    with closing(_conn()) as c:
        before = c.total_changes
        c.executemany(f"INSERT OR IGNORE INTO farmers ({', '.join(C.COLUMNS)}) "
                      f"VALUES ({', '.join('?' * len(C.COLUMNS))})", _rows(d))
        c.commit()
        added = c.total_changes - before
    return added, len(d) - added
