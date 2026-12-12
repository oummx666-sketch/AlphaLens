# -*- coding: utf-8 -*-
"""轻量显式状态图与 SQLite 断点持久化（无第三方图框架依赖）。"""
from __future__ import annotations
import asyncio
import inspect
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional
State = Dict[str, Any]
NodeHandler = Callable[[State], Awaitable[Optional[State]] | Optional[State]]
Router = Callable[[State], Optional[str]]

class Interrupt(Exception):
    """节点主动暂停执行，并指定恢复后重新进入的节点。"""
    def __init__(self, payload: Dict[str, Any], next_node: str) -> None:
        super().__init__(str(payload))
        self.payload = dict(payload)
        self.next_node = next_node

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
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        state_json = json.dumps(state, ensure_ascii=False, default=str)
        interrupt_json = (
            json.dumps(interrupt, ensure_ascii=False, default=str)
            if interrupt is not None
            else None
        )
        with self.lock:
            self.conn.execute(
                """INSERT INTO workflow_checkpoints (
                    run_id, session_id, domain, status, current_node,
                    state_json, interrupt_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    session_id=excluded.session_id, domain=excluded.domain,
                    status=excluded.status, current_node=excluded.current_node,
                    state_json=excluded.state_json,
                    interrupt_json=excluded.interrupt_json,
                    updated_at=excluded.updated_at""",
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
                ),
            )
            self.conn.commit()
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
    def claim_for_resume(self, run_id: str) -> Dict[str, Any]:
        """单条条件 SQL 原子抢占 waiting_approval -> resuming，防止并发双击重入。"""
        now = datetime.now(timezone.utc).isoformat()
        with self.lock:
            cur = self.conn.execute(
                """UPDATE workflow_checkpoints
                SET status='resuming', updated_at=?
                WHERE run_id=? AND status='waiting_approval'""",
                (now, run_id),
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
    ) -> Dict[str, Any]:
        return await self._run(
            run_id, dict(state), session_id, domain, self.graph.entry_point
        )
    async def aresume(self, run_id: str, updates: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not run_id or not run_id.strip():
            raise ValueError("run_id 不能为空")
        record = await asyncio.to_thread(self.checkpointer.claim_for_resume, run_id)
        state = dict(record["state"])
        state.update(updates or {})
        return await self._run(
            run_id,
            state,
            record["session_id"],
            record["domain"],
            record["current_node"],
        )
    async def _run(
        self, run_id: str, state: State, session_id: str, domain: str, node_name: str
    ) -> Dict[str, Any]:
        steps = 0
        await asyncio.to_thread(
            self.checkpointer.save,
            run_id,
            session_id=session_id,
            domain=domain,
            status="running",
            current_node=node_name,
            state=state,
        )
        while node_name:
            if steps >= self.graph.max_steps:
                return await self._finish(
                    run_id, session_id, domain, "failed", node_name, state,
                    error=f"超过图最大执行步数: {self.graph.max_steps}",
                )
            handler = self.graph.nodes.get(node_name)
            if handler is None:
                return await self._finish(
                    run_id, session_id, domain, "failed", node_name, state,
                    error=f"未知节点: {node_name}",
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
                await asyncio.to_thread(
                    self.checkpointer.save,
                    run_id,
                    session_id=session_id,
                    domain=domain,
                    status="waiting_approval",
                    current_node=pause.next_node,
                    state=state,
                    interrupt=pause.payload,
                )
                return self._response(
                    run_id, "waiting_approval", pause.next_node, state, pause.payload
                )
            except Exception as exc:
                return await self._finish(
                    run_id, session_id, domain, "failed", node_name, state,
                    error=f"{type(exc).__name__}: {exc}",
                )
            if next_node is None:
                status = "cancelled" if state.get("cancelled") else "completed"
                return await self._finish(
                    run_id, session_id, domain, status, node_name, state
                )
            await asyncio.to_thread(
                self.checkpointer.save,
                run_id,
                session_id=session_id,
                domain=domain,
                status="running",
                current_node=next_node,
                state=state,
            )
            node_name = next_node
        raise AssertionError("unreachable")
    async def _finish(self, run_id: str, session_id: str, domain: str, status: str,
                      node: str, state: State, error: str = "") -> Dict[str, Any]:
        if error:
            state["error"] = error
        await asyncio.to_thread(
            self.checkpointer.save,
            run_id,
            session_id=session_id,
            domain=domain,
            status=status,
            current_node=node,
            state=state,
        )
        response = self._response(run_id, status, node, state)
        if error:
            response["error"] = error
        return response
    @staticmethod
    def _response(run_id: str, status: str, node: str, state: State,
                  interrupt: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "run_id": run_id,
            "status": status,
            "current_node": node,
            "state": state,
            "interrupt": interrupt,
        }
