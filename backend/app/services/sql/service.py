from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from app.core.logging import get_logger

logger = get_logger(__name__)

_SQL_INTENT_RE = re.compile(
    r"\b(how many|count|total|sum|average|avg|minimum|min|maximum|max|list all|show all|rows|records)\b",
    re.IGNORECASE,
)
_SAFE_IDENT_RE = re.compile(r"[^a-zA-Z0-9_]+")


def sanitize_table_name(filename: str) -> str:
    stem = Path(filename).stem.lower()
    cleaned = _SAFE_IDENT_RE.sub("_", stem).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned[:48]


def is_sql_question(question: str) -> bool:
    return bool(_SQL_INTENT_RE.search(question))


@dataclass(frozen=True)
class SQLValidationResult:
    valid: bool
    reason: Optional[str] = None
    normalized_sql: Optional[str] = None


def validate_select_sql(sql: str) -> SQLValidationResult:
    """Parse SQL with sqlglot (if installed) and enforce a single safe SELECT."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        return SQLValidationResult(valid=False, reason="Empty SQL query.")
    if ";" in cleaned:
        return SQLValidationResult(valid=False, reason="Multiple SQL statements are not allowed.")
    lowered = cleaned.lower()
    if "sqlite_master" in lowered or "pragma" in lowered or "attach" in lowered:
        return SQLValidationResult(valid=False, reason="System tables and PRAGMA/ATTACH are forbidden.")

    try:
        import sqlglot
        from sqlglot import exp

        parsed = sqlglot.parse(cleaned, read="sqlite")
        if len(parsed) != 1:
            return SQLValidationResult(valid=False, reason="Exactly one SQL statement is required.")
        stmt = parsed[0]
        if not isinstance(stmt, exp.Select):
            return SQLValidationResult(valid=False, reason="Only SELECT statements are allowed.")
        return SQLValidationResult(valid=True, normalized_sql=stmt.sql(dialect="sqlite"))
    except ImportError:
        # Strict fallback if sqlglot is not installed yet
        if not lowered.startswith("select "):
            return SQLValidationResult(valid=False, reason="Only SELECT statements are allowed.")
        forbidden = ("insert ", "update ", "delete ", "drop ", "alter ", "create ", "replace ")
        if any(f in lowered for f in forbidden):
            return SQLValidationResult(valid=False, reason="Write/DDL keywords are forbidden.")
        return SQLValidationResult(valid=True, normalized_sql=cleaned)
    except Exception as exc:
        return SQLValidationResult(valid=False, reason=f"SQL parse error: {exc}")


class SQLQAService:
    """Loads workspace CSVs into SQLite and executes validated read-only SELECTs."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir

    def _tabular_db_path(self, workspace_id: str) -> Path:
        safe_ws = "".join(c for c in workspace_id if c.isalnum() or c in ("-", "_")) or "default"
        ws_dir = self.data_dir / "workspaces" / safe_ws
        ws_dir.mkdir(parents=True, exist_ok=True)
        return ws_dir / "tabular.db"

    def load_csv_into_sqlite(self, csv_path: Path, filename: str, workspace_id: str) -> str:
        table_name = sanitize_table_name(filename)
        df = pd.read_csv(csv_path)
        df.columns = [_SAFE_IDENT_RE.sub("_", str(c).strip().lower()).strip("_") or "col" for c in df.columns]
        db_path = self._tabular_db_path(workspace_id)
        with sqlite3.connect(db_path) as conn:
            df.to_sql(table_name, conn, if_exists="replace", index=False)
        logger.info("csv_loaded_sqlite", workspace_id=workspace_id, table=table_name, rows=len(df))
        return table_name

    def list_tables(self, workspace_id: str) -> list[dict[str, Any]]:
        db_path = self._tabular_db_path(workspace_id)
        if not db_path.exists():
            return []
        uri = f"file:{db_path}?mode=ro"
        tables: list[dict[str, Any]] = []
        with sqlite3.connect(uri, uri=True, timeout=2.0) as conn:
            conn.row_factory = sqlite3.Row
            names = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            for name in names:
                cols = [r["name"] for r in conn.execute(f'PRAGMA table_info("{name}")').fetchall()]
                sample = [dict(r) for r in conn.execute(f'SELECT * FROM "{name}" LIMIT 3').fetchall()]
                tables.append({"table": name, "columns": cols, "sample_rows": sample})
        return tables

    def synthesize_sql(self, question: str, tables: list[dict[str, Any]]) -> tuple[Optional[str], bool]:
        """Deterministic rule-based SQL synthesizer over workspace schema.

        Returns (sql_query, high_confidence). Low-confidence queries are sent to HUMAN_REVIEW.
        """
        if not tables:
            return None, False
        q_lower = question.lower()

        # Pick table matching question words or default to first table
        chosen = tables[0]
        for t in tables:
            if t["table"] in q_lower or any(col in q_lower for col in t["columns"]):
                chosen = t
                break

        tbl = chosen["table"]
        cols: list[str] = chosen["columns"]

        # Simple WHERE filter detection: column = 'value' or numeric
        where_clauses: list[str] = []
        for col in cols:
            if col in q_lower:
                # Look for quoted or word value after column name
                m = re.search(rf"{re.escape(col)}\s*(?:=|is|equals)?\s*['\"]?([a-zA-Z0-9_-]+)['\"]?", q_lower)
                if m and m.group(1) not in {"is", "the", "a", "an", "in", "of", "for", "and", "or"}:
                    val = m.group(1)
                    if val.isdigit():
                        where_clauses.append(f'"{col}" = {val}')
                    else:
                        where_clauses.append(f'LOWER(CAST("{col}" AS TEXT)) = \'{val}\'')

        where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        if any(k in q_lower for k in ("how many", "count", "number of")):
            return f'SELECT COUNT(*) AS count FROM "{tbl}"{where_sql}', True
        if any(k in q_lower for k in ("total", "sum")):
            num_cols = [c for c in cols if c in q_lower]
            if num_cols:
                return f'SELECT SUM("{num_cols[0]}") AS total FROM "{tbl}"{where_sql}', True
        if any(k in q_lower for k in ("average", "avg", "mean")):
            num_cols = [c for c in cols if c in q_lower]
            if num_cols:
                return f'SELECT AVG("{num_cols[0]}") AS average FROM "{tbl}"{where_sql}', True

        return f'SELECT * FROM "{tbl}"{where_sql} LIMIT 20', False

    def execute_readonly(
        self,
        workspace_id: str,
        sql: str,
        row_limit: int = 50,
    ) -> list[dict[str, Any]]:
        validation = validate_select_sql(sql)
        if not validation.valid or not validation.normalized_sql:
            raise ValueError(validation.reason or "Invalid SQL")

        db_path = self._tabular_db_path(workspace_id)
        if not db_path.exists():
            raise ValueError("No tabular database found in workspace")

        uri = f"file:{db_path}?mode=ro"
        with sqlite3.connect(uri, uri=True, timeout=3.0) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(validation.normalized_sql)
            rows = [dict(r) for r in cursor.fetchmany(row_limit)]
        return rows

    @staticmethod
    def render_answer(rows: list[dict[str, Any]]) -> str:
        if not rows:
            return "The query returned 0 matching rows."
        if len(rows) == 1 and len(rows[0]) == 1:
            key, val = next(iter(rows[0].items()))
            return f"The {key} is {val}."
        preview = "; ".join(", ".join(f"{k}={v}" for k, v in r.items()) for r in rows[:5])
        return f"Found {len(rows)} row(s): {preview}."
