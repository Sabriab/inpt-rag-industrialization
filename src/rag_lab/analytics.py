"""Session 7 — Controlled structured analytics via read-only DuckDB.

Why this exists:
  Vector RAG is bad at exact aggregations ("combien d'incidents sur PC-200 ?",
  "temps d'arrêt total en minutes par équipement ?"). Instead of chunking CSV rows
  or letting an LLM run arbitrary SQL, we expose strict parameterized read-only queries.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb

from rag_lab.config import ROOT

DEFAULT_CSV = ROOT / "data" / "structured" / "incidents.csv"

_ANALYTICS_CUES = re.compile(
    r"\b(combien|total|somme|moyenne|statistique|statistiques|arr[eê]t|downtime|incidents?\s+en|top\s+\d)\b",
    re.IGNORECASE,
)


def route_question(question: str) -> str:
    """Simple, transparent router: returns 'analytics' for tabular aggregation queries, else 'rag'."""
    return "analytics" if _ANALYTICS_CUES.search(question) else "rag"


class IncidentAnalytics:
    """Read-only, allow-listed parameterized DuckDB queries over incidents.csv."""

    def __init__(self, csv_path: Path | None = None) -> None:
        self.csv_path = csv_path or DEFAULT_CSV
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Structured dataset not found: {self.csv_path}")

    def _connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(database=":memory:")
        con.read_csv(str(self.csv_path)).create_view("incidents")
        return con

    def summary_by_equipment(
        self,
        equipment: str | None = None,
        severity: str | None = None,
    ) -> list[dict[str, Any]]:
        # <SOLUTION>
        clauses: list[str] = []
        params: list[Any] = []
        if equipment:
            clauses.append("equipment = ?")
            params.append(equipment)
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                equipment,
                COUNT(*)::INT AS incident_count,
                SUM(downtime_min)::INT AS total_downtime_min,
                ROUND(AVG(downtime_min), 1) AS avg_downtime_min
            FROM incidents
            {where}
            GROUP BY equipment
            ORDER BY total_downtime_min DESC
        """
        with self._connect() as con:
            rows = con.execute(sql, params).fetchall()
            cols = [d[0] for d in con.description]
        return [dict(zip(cols, r, strict=True)) for r in rows]
        # </SOLUTION>

    def top_incidents(self, limit: int = 5, equipment: str | None = None) -> list[dict[str, Any]]:
        # <SOLUTION>
        safe_limit = max(1, min(int(limit), 50))
        params: list[Any] = []
        where = ""
        if equipment:
            where = "WHERE equipment = ?"
            params.append(equipment)
        params.append(safe_limit)
        sql = f"""
            SELECT incident_id, CAST(date AS VARCHAR) AS date, equipment, error_code, downtime_min, severity, site
            FROM incidents
            {where}
            ORDER BY downtime_min DESC
            LIMIT ?
        """
        with self._connect() as con:
            rows = con.execute(sql, params).fetchall()
            cols = [d[0] for d in con.description]
        return [dict(zip(cols, r, strict=True)) for r in rows]
        # </SOLUTION>
