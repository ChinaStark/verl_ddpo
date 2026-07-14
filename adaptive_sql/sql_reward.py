# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""External text-to-SQL reward function (Spider/BIRD-style execution accuracy).

This file is passed to verl via ``reward.custom_reward_function.path`` and is used both:
  * by the adaptive-rollout trainer to judge each sampled SQL as correct/wrong online, and
  * as the GRPO reward signal.

``compute_score`` executes the predicted SQL and the gold SQL against the same SQLite
database and compares their result sets (execution accuracy / EX). It returns a dict:

    {"score": 1.0|0.0, "acc": 1.0|0.0, "pred_sql": "...", "error": "..."}

Signature follows verl's convention::

    compute_score(data_source, solution_str, ground_truth, extra_info=None, **reward_kwargs)

Ground-truth / DB resolution is intentionally flexible so it works with common
Spider/BIRD-style datasets. ``ground_truth`` may be:
  * a plain string  -> the gold SQL
  * a dict          -> keys among {sql, query, gold_sql, ground_truth} for the gold SQL,
                       and {db_id, db_path, db} to locate the database.
The DB file is resolved as (first hit wins):
  1. explicit ``db_path`` in ground_truth/extra_info
  2. ``<db_root>/<db_id>/<db_id>.sqlite``
  3. ``<db_root>/<db_id>.sqlite``
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
from typing import Any, Optional


# --------------------------------------------------------------------------- #
# SQL extraction from the model output
# --------------------------------------------------------------------------- #
_SQL_BLOCK_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_SELECT_RE = re.compile(r"(select\b.*)", re.IGNORECASE | re.DOTALL)


def extract_sql(text: str) -> str:
    """Best-effort extraction of a single SQL statement from model output."""
    if not text:
        return ""
    # 1) prefer the last ```sql ... ``` code block
    blocks = _SQL_BLOCK_RE.findall(text)
    if blocks:
        candidate = blocks[-1].strip()
    else:
        # 2) <answer>...</answer>
        m = _ANSWER_TAG_RE.search(text)
        if m:
            candidate = m.group(1).strip()
        else:
            # 3) fall back to the first SELECT ... in the text
            m = _SELECT_RE.search(text)
            candidate = m.group(1).strip() if m else text.strip()

    # keep only the first statement, strip trailing semicolons / fences
    candidate = candidate.split(";")[0].strip()
    candidate = candidate.strip("`").strip()
    return candidate


# --------------------------------------------------------------------------- #
# DB resolution + safe execution
# --------------------------------------------------------------------------- #
def _as_dict(obj: Any) -> dict:
    return obj if isinstance(obj, dict) else {}


def _resolve_gold_sql(ground_truth: Any) -> str:
    if isinstance(ground_truth, str):
        return ground_truth
    d = _as_dict(ground_truth)
    for k in ("sql", "query", "gold_sql", "ground_truth"):
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v
    return ""


def _resolve_db_path(ground_truth: Any, extra_info: Any, db_root: Optional[str]) -> Optional[str]:
    gt = _as_dict(ground_truth)
    ei = _as_dict(extra_info)

    # 1) explicit path
    for src in (gt, ei):
        p = src.get("db_path") or src.get("db")
        if isinstance(p, str) and os.path.exists(p):
            return p

    # 2) db_root + db_id conventions
    db_id = gt.get("db_id") or ei.get("db_id")
    if db_root and db_id:
        cand = os.path.join(db_root, str(db_id), f"{db_id}.sqlite")
        if os.path.exists(cand):
            return cand
        cand = os.path.join(db_root, f"{db_id}.sqlite")
        if os.path.exists(cand):
            return cand
    return None


def _execute(db_path: str, sql: str, timeout: float):
    """Execute ``sql`` on the sqlite DB with a watchdog that interrupts long queries.

    Returns (rows, error_str). ``rows`` is a set of tuples on success, else None.
    """
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.text_factory = lambda b: b.decode(errors="ignore") if isinstance(b, bytes) else b

    timer = threading.Timer(timeout, conn.interrupt)
    timer.start()
    try:
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        # order-insensitive multiset comparison (standard EX metric)
        return _normalize_rows(rows), None
    except Exception as e:  # noqa: BLE001
        return None, str(e)
    finally:
        timer.cancel()
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def _normalize_rows(rows):
    """Normalize a result set to a hashable, order-insensitive representation."""
    norm = []
    for row in rows:
        norm.append(tuple("" if v is None else v for v in row))
    # multiset semantics: sort so [(1,2),(3,4)] == [(3,4),(1,2)]
    try:
        norm.sort(key=lambda t: tuple(str(x) for x in t))
    except Exception:  # noqa: BLE001
        pass
    return tuple(norm)


# --------------------------------------------------------------------------- #
# main entry
# --------------------------------------------------------------------------- #
def compute_score(
    data_source: Any = None,
    solution_str: str = "",
    ground_truth: Any = None,
    extra_info: Any = None,
    db_root: Optional[str] = None,
    exec_timeout: float = 30.0,
    **kwargs,
) -> dict:
    """Return execution-accuracy reward for a single text-to-SQL rollout."""
    pred_sql = extract_sql(solution_str)
    gold_sql = _resolve_gold_sql(ground_truth)

    result = {"score": 0.0, "acc": 0.0, "pred_sql": pred_sql, "error": ""}

    if not pred_sql:
        result["error"] = "no_sql_parsed"
        return result
    if not gold_sql:
        result["error"] = "no_gold_sql"
        return result

    db_path = _resolve_db_path(ground_truth, extra_info, db_root)
    if not db_path:
        result["error"] = "db_not_found"
        return result

    gold_rows, gold_err = _execute(db_path, gold_sql, exec_timeout)
    if gold_err is not None:
        # A broken gold cannot be used to judge; treat as no signal (wrong).
        result["error"] = f"gold_exec_error: {gold_err}"
        return result

    pred_rows, pred_err = _execute(db_path, pred_sql, exec_timeout)
    if pred_err is not None:
        result["error"] = f"pred_exec_error: {pred_err}"
        return result

    is_correct = pred_rows == gold_rows
    result["score"] = 1.0 if is_correct else 0.0
    result["acc"] = 1.0 if is_correct else 0.0
    return result
