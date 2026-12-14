# -*- coding: utf-8 -*-
"""轻量显式状态图与 SQLite 断点持久化（无第三方图框架依赖）。"""
from __future__ import annotations
import asyncio
import inspect
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple
State = Dict[str, Any]
NodeHandler = Callable[[State], Awaitable[Optional[State]] | Optional[State]]
Router = Callable[[State], Optional[str]]

class Interrupt(Exception):
    """节点主动暂停执行，并指定恢复后重新进入的节点。"""
    def __init__(self, payload: Dict[str, Any], next_node: str) -> None:
        super().__init__(str(payload))
        self.payload = dict(payload)
        self.next_node = next_node


class ClaimLostError(RuntimeError):
    """运行归属已被更新的执行者接管，旧执行者必须立即中止且不得写回状态或 Trace。"""

class SQLiteCheckpointer:
    """独立 SQLite 连接保存每次运行的完整状态，可供新实例恢复。"""
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA busy_timeout=15000")
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS workflow_checkpoints (
                    run_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_node TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    interrupt_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )"""
            )
            cols = {
                row["name"]
                for row in self.conn.execute("PRAGMA table_info(workflow_checkpoints)").fetchall()
            }
            if "claim_token" not in cols:
                self.conn.execute(
                    "ALTER TABLE workflow_checkpoints ADD COLUMN claim_token TEXT NOT NULL DEFAULT ''"
                )
            if "lease_until" not in cols:
                self.conn.execute(
                    "ALTER TABLE workflow_checkpoints ADD COLUMN lease_until TEXT NOT NULL DEFAULT ''"
                )
            self.conn.commit()
    def save(
        self,
        run_id: str,
        *,
        session_id: str,
        domain: str,
        status: str,
        current_node: str,
        state: State,
        interrupt: Optional[Dict[str, Any]] = None,
        expected_claim_token: Optional[str] = None,
        initial_claim_token: Optional[str] = None,
        clear_claim: bool = False,
        lease_seconds: float = 300.0,
    ) -> bool:
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        renewed_lease = (
            now_dt + timedelta(seconds=max(1.0, float(lease_seconds)))
        ).isoformat()
        state_json = json.dumps(state, ensure_ascii=False, default=str)
        interrupt_json = (
            json.dumps(interrupt, ensure_ascii=False, default=str)
            if interrupt is not None
            else None
        )
        with self.lock:
            if expected_claim_token is not None:
                new_token = "" if clear_claim else expected_claim_token
                new_lease = "" if clear_claim else renewed_lease
                cur = self.conn.execute(
                    """UPDATE workflow_checkpoints
                    SET session_id=?, domain=?, status=?, current_node=?,
                        state_json=?, interrupt_json=?, updated_at=?,
                        claim_token=?, lease_until=?
                    WHERE run_id=? AND claim_token=?""",
                    (
                        session_id,
                        domain,
                        status,
                        current_node,
                        state_json,
                        interrupt_json,
                        now,
                        new_token,
                        new_lease,
                        run_id,
                        expected_claim_token,
                    ),
                )
                self.conn.commit()
                return cur.rowcount > 0
            init_token = "" if clear_claim else (initial_claim_token or "")
            init_lease = "" if (clear_claim or not init_token) else renewed_lease
            self.conn.execute(
                """INSERT INTO workflow_checkpoints (
                    run_id, session_id, domain, status, current_node,
                    state_json, interrupt_json, created_at, updated_at,
                    claim_token, lease_until
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    session_id=excluded.session_id, domain=excluded.domain,
                    status=excluded.status, current_node=excluded.current_node,
                    state_json=excluded.state_json,
                    interrupt_json=excluded.interrupt_json,
                    updated_at=excluded.updated_at,
                    claim_token=CASE
                        WHEN ? THEN ''
                        WHEN ? != '' THEN ?
                        ELSE workflow_checkpoints.claim_token
                    END,
                    lease_until=CASE
                        WHEN ? THEN ''
                        WHEN ? != '' THEN ?
                        ELSE workflow_checkpoints.lease_until
                    END""",
                (
                    run_id,
                    session_id,
                    domain,
                    status,
                    current_node,
                    state_json,
                    interrupt_json,
                    now,
                    now,
                    init_token,
                    init_lease,
                    1 if clear_claim else 0,
                    init_token,
                    init_token,
                    1 if clear_claim else 0,
                    init_token,
                    init_lease,
                ),
            )
            self.conn.commit()
            return True
    def load(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM workflow_checkpoints WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        record = dict(row)
        record["state"] = json.loads(record.pop("state_json"))
        raw_interrupt = record.pop("interrupt_json")
        record["interrupt"] = json.loads(raw_interrupt) if raw_interrupt else None
        return record
    def update_status(
        self, run_id: str, status: str, current_node: Optional[str] = None
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.lock:
            if current_node is None:
                self.conn.execute(
                    "UPDATE workflow_checkpoints SET status=?, updated_at=? WHERE run_id=?",
                    (status, now, run_id),
                )
            else:
                self.conn.execute(
                    """UPDATE workflow_checkpoints
                    SET status=?, current_node=?, updated_at=? WHERE run_id=?""",
                    (status, current_node, now, run_id),
                )
            self.conn.commit()
    def claim_for_resume(self, run_id: str, *, lease_seconds: float = 300.0) -> Dict[str, Any]:
        """原子抢占 waiting_approval（或租期已过期的失主 resuming/running）-> resuming，写入唯一 claim_token。"""
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        lease_until = (now_dt + timedelta(seconds=max(1.0, float(lease_seconds)))).isoformat()
        claim_token = uuid.uuid4().hex
        with self.lock:
            cur = self.conn.execute(
                """UPDATE workflow_checkpoints
                SET status='resuming', claim_token=?, lease_until=?, updated_at=?
                WHERE run_id=? AND (
                    status='waiting_approval'
                    OR (status IN ('resuming', 'running') AND lease_until != '' AND lease_until < ?)
                )""",
                (claim_token, lease_until, now, run_id, now),
            )
            self.conn.commit()
            if cur.rowcount == 0:
                existing = self.conn.execute(
                    "SELECT status FROM workflow_checkpoints WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                if existing is None:
                    raise KeyError(f"运行不存在: {run_id}")
                raise RuntimeError(
                    f"仅审批暂停中的运行可恢复，当前状态: {existing['status']}"
                )
            row = self.conn.execute(
                "SELECT * FROM workflow_checkpoints WHERE run_id = ?", (run_id,)
            ).fetchone()
        assert row is not None
        record = dict(row)
        record["state"] = json.loads(record.pop("state_json"))
        raw_interrupt = record.pop("interrupt_json")
        record["interrupt"] = json.loads(raw_interrupt) if raw_interrupt else None
        return record

    def commit_terminal_atomic(
        self,
        run_id: str,
        *,
        session_id: str,
        domain: str,
        status: str,
        current_node: str,
        state: State,
        expected_claim_token: Optional[str] = None,
        same_db_trace_params: Optional[Tuple[Any, ...]] = None,
        external_trace_writer: Optional[Callable[[], None]] = None,
    ) -> Tuple[bool, Optional[bool]]:
        """在单一锁/事务临界区内原子执行：验令牌 -> 写 Trace -> 发布含 trace_persisted 的终态并清令牌。

        归属失效时立即返回 (False, None)，绝不写 Trace 也绝不覆盖 checkpoint。
        """
        now = datetime.now(timezone.utc).isoformat()
        with self.lock:
            if same_db_trace_params is not None:
                if self.conn.in_transaction:
                    self.conn.commit()
                self.conn.execute("BEGIN IMMEDIATE")
                try:
                    if expected_claim_token is not None:
                        owned = self.conn.execute(
                            "SELECT 1 FROM workflow_checkpoints WHERE run_id = ? AND claim_token = ?",
                            (run_id, expected_claim_token),
                        ).fetchone()
                        if owned is None:
                            self.conn.rollback()
                            return False, None

                    trace_persisted = True
                    self.conn.execute("SAVEPOINT sp_terminal_trace")
                    try:
                        self.conn.execute(
                            """
                            INSERT OR REPLACE INTO traces (
                                trace_id, session_id, question, rewritten_query, tool_steps_json,
                                total_latency_ms, ttft_ms, prompt_tokens, completion_tokens, total_tokens,
                                status, error_message, grounding_json, spans_json, domain, answer, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            same_db_trace_params,
                        )
                        self.conn.execute("RELEASE SAVEPOINT sp_terminal_trace")
                    except Exception:
                        self.conn.execute("ROLLBACK TO SAVEPOINT sp_terminal_trace")
                        self.conn.execute("RELEASE SAVEPOINT sp_terminal_trace")
                        trace_persisted = False

                    state_to_save = dict(state)
                    state_to_save["trace_persisted"] = trace_persisted
                    state_json = json.dumps(state_to_save, ensure_ascii=False, default=str)
                    if expected_claim_token is not None:
                        cur = self.conn.execute(
                            """UPDATE workflow_checkpoints
                            SET session_id=?, domain=?, status=?, current_node=?,
                                state_json=?, interrupt_json=NULL, updated_at=?,
                                claim_token='', lease_until=''
                            WHERE run_id=? AND claim_token=?""",
                            (
                                session_id,
                                domain,
                                status,
                                current_node,
                                state_json,
                                now,
                                run_id,
                                expected_claim_token,
                            ),
                        )
                        if cur.rowcount == 0:
                            self.conn.rollback()
                            return False, None
                    else:
                        self.conn.execute(
                            """INSERT INTO workflow_checkpoints (
                                run_id, session_id, domain, status, current_node,
                                state_json, interrupt_json, created_at, updated_at,
                                claim_token, lease_until
                            ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, '', '')
                            ON CONFLICT(run_id) DO UPDATE SET
                                session_id=excluded.session_id, domain=excluded.domain,
                                status=excluded.status, current_node=excluded.current_node,
                                state_json=excluded.state_json, interrupt_json=NULL,
                                updated_at=excluded.updated_at,
                                claim_token='', lease_until=''""",
                            (
                                run_id,
                                session_id,
                                domain,
                                status,
                                current_node,
                                state_json,
                                now,
                                now,
                            ),
                        )
                    self.conn.commit()
                    state["trace_persisted"] = trace_persisted
                    return True, trace_persisted
                except Exception:
                    if self.conn.in_transaction:
                        self.conn.rollback()
                    raise

            # 异库或假存储路径：在 self.lock 互斥临界区内先验令牌，再同步写 Trace 并立刻发布终态清令牌
            if expected_claim_token is not None:
                owned = self.conn.execute(
                    "SELECT 1 FROM workflow_checkpoints WHERE run_id = ? AND claim_token = ?",
                    (run_id, expected_claim_token),
                ).fetchone()
                if owned is None:
                    return False, None

            trace_persisted_ext: Optional[bool] = None
            if external_trace_writer is not None:
                try:
                    external_trace_writer()
                    trace_persisted_ext = True
                except Exception:
                    trace_persisted_ext = False

            state_to_save = dict(state)
            if trace_persisted_ext is not None:
                state_to_save["trace_persisted"] = trace_persisted_ext
            state_json = json.dumps(state_to_save, ensure_ascii=False, default=str)
            if expected_claim_token is not None:
                cur = self.conn.execute(
                    """UPDATE workflow_checkpoints
                    SET session_id=?, domain=?, status=?, current_node=?,
                        state_json=?, interrupt_json=NULL, updated_at=?,
                        claim_token='', lease_until=''
                    WHERE run_id=? AND claim_token=?""",
                    (
                        session_id,
                        domain,
                        status,
                        current_node,
                        state_json,
                        now,
                        run_id,
                        expected_claim_token,
                    ),
                )
                self.conn.commit()
                if cur.rowcount == 0:
                    return False, None
            else:
                self.conn.execute(
                    """INSERT INTO workflow_checkpoints (
                        run_id, session_id, domain, status, current_node,
                        state_json, interrupt_json, created_at, updated_at,
                        claim_token, lease_until
                    ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, '', '')
                    ON CONFLICT(run_id) DO UPDATE SET
                        session_id=excluded.session_id, domain=excluded.domain,
                        status=excluded.status, current_node=excluded.current_node,
                        state_json=excluded.state_json, interrupt_json=NULL,
                        updated_at=excluded.updated_at,
                        claim_token='', lease_until=''""",
                    (
                        run_id,
                        session_id,
                        domain,
                        status,
                        current_node,
                        state_json,
                        now,
                        now,
                    ),
                )
                self.conn.commit()
            if trace_persisted_ext is not None:
                state["trace_persisted"] = trace_persisted_ext
            return True, trace_persisted_ext

    def close(self) -> None:
        with self.lock:
            self.conn.close()

class StateGraph:
    """最小显式图定义：普通边或条件边，节点返回字典即合并进状态。"""
    def __init__(self, *, max_steps: int = 32) -> None:
        self.max_steps = max(1, int(max_steps))
        self.nodes: Dict[str, NodeHandler] = {}
        self.edges: Dict[str, str] = {}
        self.routers: Dict[str, Router] = {}
        self.entry_point = ""
    def add_node(self, name: str, handler: NodeHandler) -> "StateGraph":
        if not name or name in self.nodes:
            raise ValueError(f"节点名称为空或重复: {name}")
        self.nodes[name] = handler
        return self
    def add_edge(self, source: str, target: str) -> "StateGraph":
        self.edges[source] = target
        return self
    def add_conditional_edges(self, source: str, router: Router) -> "StateGraph":
        self.routers[source] = router
        return self
    def set_entry_point(self, name: str) -> "StateGraph":
        self.entry_point = name
        return self
    def compile(self, *, checkpointer: SQLiteCheckpointer) -> "CompiledGraph":
        if self.entry_point not in self.nodes:
            raise ValueError("必须先设置有效的入口节点")
        for name in (*self.edges, *self.routers):
            if name not in self.nodes:
                raise ValueError(f"边引用了未知节点: {name}")
        for target in self.edges.values():
            if target not in self.nodes:
                raise ValueError(f"边引用了未知节点: {target}")
        return CompiledGraph(self, checkpointer)

class CompiledGraph:
    def __init__(self, graph: StateGraph, checkpointer: SQLiteCheckpointer) -> None:
        self.graph = graph
        self.checkpointer = checkpointer
    async def ainvoke(
        self,
        state: State,
        *,
        run_id: str,
        session_id: str = "",
        domain: str = "general",
        lease_seconds: float = 300.0,
        defer_terminal_commit: bool = False,
        claim_holder: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        init_token = uuid.uuid4().hex
        if claim_holder is not None:
            claim_holder["claim_token"] = init_token
        return await self._run(
            run_id,
            dict(state),
            session_id,
            domain,
            self.graph.entry_point,
            claim_token=init_token,
            is_initial_save=True,
            lease_seconds=lease_seconds,
            defer_terminal_commit=defer_terminal_commit,
            claim_holder=claim_holder,
        )

    async def aresume(
        self,
        run_id: str,
        updates: Optional[Dict[str, Any]] = None,
        *,
        lease_seconds: float = 300.0,
        defer_terminal_commit: bool = False,
        claim_holder: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not run_id or not run_id.strip():
            raise ValueError("run_id 不能为空")
        claim_future = asyncio.ensure_future(
            asyncio.to_thread(
                self.checkpointer.claim_for_resume, run_id, lease_seconds=lease_seconds
            )
        )
        try:
            record = await asyncio.shield(claim_future)
        except asyncio.CancelledError:
            # 保护认领提交后的取消窗口：defer_terminal_commit=True 时保持可恢复中间态，由调用方统一原子发布
            try:
                claimed = await claim_future
            except Exception:
                claimed = None
            if claimed is not None:
                c_token = str(claimed.get("claim_token") or "")
                c_state = dict(claimed["state"])
                c_err = "CancelledError: 恢复执行在认领后被取消"
                c_state["error"] = c_err
                if claim_holder is not None:
                    if c_token:
                        claim_holder["claim_token"] = c_token
                    claim_holder["cancelled_state"] = c_state
                    claim_holder["cancelled_node"] = claimed["current_node"]
                    claim_holder["cancelled_error"] = c_err
                if not defer_terminal_commit:
                    try:
                        await asyncio.shield(
                            asyncio.to_thread(
                                self.checkpointer.save,
                                run_id,
                                session_id=claimed["session_id"],
                                domain=claimed["domain"],
                                status="failed",
                                current_node=claimed["current_node"],
                                state=c_state,
                                expected_claim_token=c_token or None,
                                clear_claim=True,
                            )
                        )
                    except Exception:
                        pass
            raise
        claim_token = str(record.get("claim_token") or "")
        if claim_holder is not None and claim_token:
            claim_holder["claim_token"] = claim_token
        state = dict(record["state"])
        state.update(updates or {})
        try:
            return await self._run(
                run_id,
                state,
                record["session_id"],
                record["domain"],
                record["current_node"],
                claim_token=claim_token,
                lease_seconds=lease_seconds,
                defer_terminal_commit=defer_terminal_commit,
                claim_holder=claim_holder,
            )
        except asyncio.CancelledError:
            c_err = str(state.get("error") or "CancelledError: 恢复执行被取消")
            state["error"] = c_err
            if claim_holder is not None:
                claim_holder.setdefault("cancelled_state", state)
                claim_holder.setdefault("cancelled_node", record["current_node"])
                claim_holder.setdefault("cancelled_error", c_err)
            if not defer_terminal_commit:
                try:
                    await asyncio.shield(
                        asyncio.to_thread(
                            self.checkpointer.save,
                            run_id,
                            session_id=record["session_id"],
                            domain=record["domain"],
                            status="failed",
                            current_node=record["current_node"],
                            state=state,
                            expected_claim_token=claim_token or None,
                            clear_claim=True,
                        )
                    )
                except Exception:
                    pass
            raise

    async def _run(
        self,
        run_id: str,
        state: State,
        session_id: str,
        domain: str,
        node_name: str,
        *,
        claim_token: Optional[str] = None,
        is_initial_save: bool = False,
        lease_seconds: float = 300.0,
        defer_terminal_commit: bool = False,
        claim_holder: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        steps = 0
        if is_initial_save:
            saved = await asyncio.to_thread(
                self.checkpointer.save,
                run_id,
                session_id=session_id,
                domain=domain,
                status="running",
                current_node=node_name,
                state=state,
                initial_claim_token=claim_token,
                lease_seconds=lease_seconds,
            )
        else:
            saved = await asyncio.to_thread(
                self.checkpointer.save,
                run_id,
                session_id=session_id,
                domain=domain,
                status="running",
                current_node=node_name,
                state=state,
                expected_claim_token=claim_token,
                lease_seconds=lease_seconds,
            )
        if not saved:
            raise ClaimLostError(f"运行归属已失效，中止过期执行: {run_id}")
        while node_name:
            if steps >= self.graph.max_steps:
                return await self._finish(
                    run_id, session_id, domain, "failed", node_name, state,
                    error=f"超过图最大执行步数: {self.graph.max_steps}",
                    claim_token=claim_token,
                    defer_terminal_commit=defer_terminal_commit,
                )
            handler = self.graph.nodes.get(node_name)
            if handler is None:
                return await self._finish(
                    run_id, session_id, domain, "failed", node_name, state,
                    error=f"未知节点: {node_name}",
                    claim_token=claim_token,
                    defer_terminal_commit=defer_terminal_commit,
                )
            steps += 1
            try:
                result = handler(state)
                if inspect.isawaitable(result):
                    result = await result
                if result:
                    state.update(result)
                if node_name in self.graph.routers:
                    next_node = self.graph.routers[node_name](state)
                else:
                    next_node = self.graph.edges.get(node_name)
                if next_node is not None and next_node not in self.graph.nodes:
                    raise ValueError(f"条件边返回未知节点: {next_node}")
            except Interrupt as pause:
                if not defer_terminal_commit:
                    saved = await asyncio.to_thread(
                        self.checkpointer.save,
                        run_id,
                        session_id=session_id,
                        domain=domain,
                        status="waiting_approval",
                        current_node=pause.next_node,
                        state=state,
                        interrupt=pause.payload,
                        expected_claim_token=claim_token,
                        clear_claim=True,
                        lease_seconds=lease_seconds,
                    )
                    if not saved:
                        raise ClaimLostError(f"运行归属已失效，暂停写入被拒绝: {run_id}")
                return self._response(
                    run_id, "waiting_approval", pause.next_node, state, pause.payload,
                    session_id=session_id, domain=domain, claim_token=claim_token,
                )
            except asyncio.CancelledError:
                c_err = f"CancelledError: 节点 {node_name} 执行被取消"
                state["error"] = c_err
                if claim_holder is not None:
                    claim_holder["cancelled_state"] = state
                    claim_holder["cancelled_node"] = node_name
                    claim_holder["cancelled_error"] = c_err
                # defer_terminal_commit=True 时保持可恢复中间态(running)，避免终态早于根段与 Trace 发布
                if not defer_terminal_commit:
                    try:
                        await asyncio.shield(
                            asyncio.to_thread(
                                self.checkpointer.save,
                                run_id,
                                session_id=session_id,
                                domain=domain,
                                status="failed",
                                current_node=node_name,
                                state=state,
                                expected_claim_token=claim_token,
                                clear_claim=True,
                            )
                        )
                    except Exception:
                        pass
                raise
            except ClaimLostError:
                raise
            except Exception as exc:
                return await self._finish(
                    run_id, session_id, domain, "failed", node_name, state,
                    error=f"{type(exc).__name__}: {exc}",
                    claim_token=claim_token,
                    defer_terminal_commit=defer_terminal_commit,
                )
            if next_node is None:
                status = "cancelled" if state.get("cancelled") else "completed"
                return await self._finish(
                    run_id, session_id, domain, status, node_name, state,
                    claim_token=claim_token,
                    defer_terminal_commit=defer_terminal_commit,
                )
            saved = await asyncio.to_thread(
                self.checkpointer.save,
                run_id,
                session_id=session_id,
                domain=domain,
                status="running",
                current_node=next_node,
                state=state,
                expected_claim_token=claim_token,
                lease_seconds=lease_seconds,
            )
            if not saved:
                raise ClaimLostError(f"运行归属已失效，中止过期执行: {run_id}")
            node_name = next_node
        raise AssertionError("unreachable")

    async def _finish(
        self,
        run_id: str,
        session_id: str,
        domain: str,
        status: str,
        node: str,
        state: State,
        error: str = "",
        claim_token: Optional[str] = None,
        defer_terminal_commit: bool = False,
    ) -> Dict[str, Any]:
        if error:
            state["error"] = error
        if not defer_terminal_commit:
            saved = await asyncio.to_thread(
                self.checkpointer.save,
                run_id,
                session_id=session_id,
                domain=domain,
                status=status,
                current_node=node,
                state=state,
                expected_claim_token=claim_token,
                clear_claim=True,
            )
            if not saved:
                raise ClaimLostError(f"运行归属已失效，终态写入被拒绝: {run_id}")
        response = self._response(
            run_id, status, node, state,
            session_id=session_id, domain=domain, claim_token=claim_token,
        )
        if error:
            response["error"] = error
        return response

    @staticmethod
    def _response(
        run_id: str,
        status: str,
        node: str,
        state: State,
        interrupt: Optional[Dict[str, Any]] = None,
        *,
        session_id: Optional[str] = None,
        domain: Optional[str] = None,
        claim_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "run_id": run_id,
            "status": status,
            "current_node": node,
            "state": state,
            "interrupt": interrupt,
        }
        if session_id is not None:
            out["session_id"] = session_id
        if domain is not None:
            out["domain"] = domain
        if claim_token:
            out["_claim_token"] = claim_token
        return out
