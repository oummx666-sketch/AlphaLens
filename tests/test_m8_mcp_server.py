# -*- coding: utf-8 -*-
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.deps import AppContainer
from src.core.config import Settings
from src.core.embeddings.base import BaseEmbedder
from src.core.retrieval import QdrantVectorStore
from src.core.storage import SQLiteStore
from src.mcp import MCP_PROTOCOL_VERSION, AlphaLensMCPServer, create_mcp_router


class DummyEmbedder(BaseEmbedder):
    @property
    def dimension(self) -> int:
        return 4

    @property
    def model_name(self) -> str:
        return "dummy-4d"

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class DummyLLM:
    async def close(self) -> None:
        return None


def _seed_document(
    store: SQLiteStore,
    *,
    doc_id: str,
    domain: str,
    label: str,
    text: str,
) -> None:
    store.upsert_document(
        doc_id=doc_id,
        source_path=f"memory://{doc_id}.pdf",
        file_name=f"{doc_id}.pdf",
        sha256=f"sha-{doc_id}",
        domain=domain,
        total_pages=1,
        chunk_count=1,
        metadata={"doc_label": label, "summary": f"{label} 的摘要"},
    )
    store.insert_chunks(
        [
            {
                "chunk_id": f"{doc_id}:p1",
                "doc_id": doc_id,
                "chunk_type": "parent",
                "page_num": 1,
                "chunk_index": 0,
                "text": text,
                "metadata": {"domain": domain, "doc_label": label},
            }
        ]
    )


@pytest.fixture()
def container(tmp_path: Path):
    settings = Settings(
        storage_dir=tmp_path / "storage",
        deepseek_api_key="",
        siliconflow_api_key="",
        embedding_dim=4,
        _env_file=None,
    )
    store = SQLiteStore(tmp_path / "mcp_test.db")
    vectors = QdrantVectorStore(path=":memory:", vector_dim=4)
    instance = AppContainer(
        settings=settings,
        sqlite_store=store,
        vector_store=vectors,
        embedder=DummyEmbedder(),
        llm_client=DummyLLM(),  # type: ignore[arg-type]
        upload_dir=tmp_path / "uploads",
    )
    _seed_document(
        store,
        doc_id="general-doc",
        domain="general",
        label="通用手册",
        text="第一页：通用文档完整正文。",
    )
    _seed_document(
        store,
        doc_id="finance-doc",
        domain="finance",
        label="示例财报",
        text="第一页：营业收入 100 亿元。",
    )
    _seed_document(
        store,
        doc_id="paper-doc",
        domain="papers",
        label="示例论文",
        text="第一页：消融实验完整表格。",
    )
    try:
        yield instance
    finally:
        vectors.close()
        store.close()


@pytest.fixture()
def server(container: AppContainer) -> AlphaLensMCPServer:
    return AlphaLensMCPServer(lambda: container)


async def _request(
    server: AlphaLensMCPServer,
    method: str,
    params: Dict[str, Any] | None = None,
    request_id: int = 1,
) -> Dict[str, Any]:
    message: Dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    response = await server.handle_message(message)
    assert response is not None
    assert "error" not in response, response
    return response["result"]


async def test_mcp_initialize_initialized_and_ping(server: AlphaLensMCPServer):
    initialized = await _request(
        server,
        "initialize",
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "1.0"},
        },
    )
    assert initialized["protocolVersion"] == MCP_PROTOCOL_VERSION
    assert initialized["serverInfo"]["name"] == "alphalens"
    assert "tools" in initialized["capabilities"]
    assert "resources" in initialized["capabilities"]

    notification = await server.handle_message(
        {"jsonrpc": "2.0", "method": "notifications/initialized"}
    )
    assert notification is None
    assert await _request(server, "ping") == {}

    fallback = await _request(
        server, "initialize", {"protocolVersion": "1900-01-01"}, request_id=2
    )
    assert fallback["protocolVersion"] == MCP_PROTOCOL_VERSION


async def test_tools_list_domain_filter_and_namespacing(server: AlphaLensMCPServer):
    default = await _request(server, "tools/list", {})
    names = {tool["name"] for tool in default["tools"]}
    assert {"rag_search", "read_page", "list_documents"} <= names
    assert "finance__query_financial_sql" in names
    assert "finance__read_page" in names
    assert "papers__query_papers_sql" in names
    assert "query_financial_sql" not in names
    assert all("inputSchema" in tool for tool in default["tools"])

    finance = await _request(server, "tools/list", {"domain": "finance"})
    finance_names = {tool["name"] for tool in finance["tools"]}
    assert "query_financial_sql" in finance_names
    assert "read_page" in finance_names
    assert all(not name.startswith("finance__") for name in finance_names)
    assert all(
        tool["_meta"]["alphalens/domain"] == "finance" for tool in finance["tools"]
    )


async def test_tools_call_uses_registry_and_enforces_domain(server: AlphaLensMCPServer):
    general = await _request(
        server,
        "tools/call",
        {"name": "list_documents", "arguments": {"limit": 100}},
    )
    general_data = general["structuredContent"]
    assert general_data["ok"] is True
    assert general_data["total"] == 1
    assert [d["doc_id"] for d in general_data["documents"]] == ["general-doc"]
    assert general["isError"] is False

    finance = await _request(
        server,
        "tools/call",
        {"name": "finance__list_documents", "arguments": {}},
    )
    assert finance["structuredContent"]["total"] == 1
    assert finance["structuredContent"]["documents"][0]["doc_id"] == "finance-doc"

    explicit = await _request(
        server,
        "tools/call",
        {
            "name": "read_page",
            "domain": "papers",
            "arguments": {"doc_id": "paper-doc", "start_page": 1},
        },
    )
    assert "消融实验完整表格" in explicit["structuredContent"]["pages"][0]["text"]

    argument_domain = await _request(
        server,
        "tools/call",
        {
            "name": "read_page",
            "arguments": {"domain": "finance", "doc_id": "finance-doc", "start_page": 1},
        },
    )
    assert argument_domain["structuredContent"]["doc_id"] == "finance-doc"


@pytest.mark.parametrize(
    ("tool_name", "domain", "doc_id"),
    [
        ("finance__read_page", None, "general-doc"),
        ("read_page", None, "finance-doc"),
        ("read_page", "papers", "finance-doc"),
    ],
)
async def test_tools_call_blocks_cross_domain_reads(
    server: AlphaLensMCPServer,
    tool_name: str,
    domain: str | None,
    doc_id: str,
):
    params: Dict[str, Any] = {
        "name": tool_name,
        "arguments": {"doc_id": doc_id, "start_page": 1},
    }
    if domain is not None:
        params["domain"] = domain
    response = await server.handle_message(
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": params}
    )
    assert response is not None
    assert response["error"]["code"] == -32602
    assert "越权拦截" in response["error"]["message"]


async def test_resources_list_summary_and_page_read(server: AlphaLensMCPServer):
    listed = await _request(server, "resources/list", {})
    resources = {item["_meta"]["alphalens/docId"]: item for item in listed["resources"]}
    assert set(resources) == {"general-doc", "finance-doc", "paper-doc"}
    finance_uri = resources["finance-doc"]["uri"]
    assert finance_uri == "alphalens://domains/finance/documents/finance-doc"

    finance_only = await _request(server, "resources/list", {"domain": "finance"})
    assert len(finance_only["resources"]) == 1
    assert finance_only["resources"][0]["uri"] == finance_uri

    summary = await _request(server, "resources/read", {"uri": finance_uri})
    summary_payload = json.loads(summary["contents"][0]["text"])
    assert summary_payload["summary"] == "示例财报 的摘要"
    assert summary_payload["document"]["doc_id"] == "finance-doc"
    assert "source_path" not in summary_payload["document"]
    assert "page_content" not in summary_payload

    page = await _request(
        server,
        "resources/read",
        {"uri": finance_uri + "?start_page=1&end_page=3"},
    )
    page_payload = json.loads(page["contents"][0]["text"])
    # 原 read_page 工具单次最多精读 3 页，此处越界页自然只返回实际存在的第 1 页。
    assert page_payload["page_content"]["pages"][0]["page"] == 1
    assert "营业收入 100 亿元" in page_payload["page_content"]["pages"][0]["text"]


async def test_resources_read_rejects_uri_domain_spoofing(server: AlphaLensMCPServer):
    spoofed = "alphalens://domains/papers/documents/finance-doc"
    response = await server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "resources/read",
            "params": {"uri": spoofed},
        }
    )
    assert response is not None
    assert response["error"]["code"] == -32602
    assert "越权拦截" in response["error"]["message"]


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("{not-json", -32700),
        (json.dumps({"jsonrpc": "1.0", "id": 1, "method": "ping"}), -32600),
        (json.dumps({"jsonrpc": "2.0", "id": 1, "method": "missing/method"}), -32601),
        (
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "finance__read_page", "arguments": []},
                }
            ),
            -32602,
        ),
    ],
)
async def test_json_rpc_error_codes(server: AlphaLensMCPServer, raw: str, code: int):
    response = await server.handle_raw(raw)
    assert response is not None
    assert response["jsonrpc"] == "2.0"
    assert response["error"]["code"] == code


async def test_unknown_notification_has_no_response(server: AlphaLensMCPServer):
    response = await server.handle_message(
        {"jsonrpc": "2.0", "method": "missing/notification"}
    )
    assert response is None


def test_streamable_http_router(container: AppContainer):
    app = FastAPI()
    app.include_router(create_mcp_router(lambda: container))
    with TestClient(app) as client:
        info = client.get("/mcp/info")
        assert info.status_code == 200
        assert info.json()["transports"]["http"] == "/mcp"

        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": "http-1",
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26"},
            },
        )
        assert response.status_code == 200
        assert response.json()["id"] == "http-1"
        assert response.json()["result"]["protocolVersion"] == "2025-03-26"

        tools = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": "http-2",
                "method": "tools/list",
                "params": {"domain": "finance"},
            },
        )
        assert tools.status_code == 200
        assert any(
            tool["name"] == "query_financial_sql"
            for tool in tools.json()["result"]["tools"]
        )

        notification = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert notification.status_code == 202
        assert notification.content == b""

        malformed = client.post(
            "/mcp", content=b"{bad", headers={"Content-Type": "application/json"}
        )
        assert malformed.status_code == 200
        assert malformed.json()["error"]["code"] == -32700


def test_stdio_end_to_end_pipeline(tmp_path: Path):
    project_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(project_root),
            "PYTHONIOENCODING": "utf-8",
            "ALPHALENS_STORAGE_DIR": str(tmp_path / "stdio-storage"),
            "DEEPSEEK_API_KEY": "",
            "SILICONFLOW_API_KEY": "",
            "EMBEDDING_PROVIDER": "api",
        }
    )
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": MCP_PROTOCOL_VERSION},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"domain": "general"}},
    ]
    payload = "".join(json.dumps(m) + "\n" for m in messages).encode("utf-8")
    completed = subprocess.run(
        [sys.executable, "-m", "src.mcp"],
        cwd=project_root,
        env=env,
        input=payload,
        capture_output=True,
        timeout=45,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")
    lines = [line for line in completed.stdout.decode("utf-8").splitlines() if line.strip()]
    assert len(lines) == 2  # initialized notification 不响应，且日志未污染 stdout
    responses = [json.loads(line) for line in lines]
    assert responses[0]["id"] == 1
    assert responses[0]["result"]["serverInfo"]["name"] == "alphalens"
    assert responses[1]["id"] == 2
    assert any(tool["name"] == "read_page" for tool in responses[1]["result"]["tools"])
    assert not (tmp_path / "stdio-storage").resolve().is_relative_to(
        (project_root / "storage").resolve()
    )


def test_mcp_mounted_on_main_fastapi_app(container: AppContainer):
    """验证主应用 create_app(container) 已集成 Streamable HTTP /mcp 与 /mcp/info 路由。"""
    from src.api.server import create_app

    app = create_app(container=container)
    with TestClient(app) as client:
        info = client.get("/mcp/info")
        assert info.status_code == 200
        assert info.json()["transports"]["http"] == "/mcp"

        resp = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": "main-app-1",
                "method": "tools/list",
                "params": {"domain": "finance"},
            },
        )
        assert resp.status_code == 200
        tools = resp.json()["result"]["tools"]
        assert any(t["name"] == "read_page" for t in tools)

        all_resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": "main-app-2", "method": "tools/list", "params": {}},
        )
        assert all_resp.status_code == 200
        all_tools = all_resp.json()["result"]["tools"]
        assert any(t["name"] == "finance__read_page" for t in all_tools)
