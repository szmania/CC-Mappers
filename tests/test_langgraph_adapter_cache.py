"""Assert-based self-check for the MCP process-leak fixes (plan §6 Phase 4).

No test framework required: run directly with ``python tests/test_langgraph_adapter_cache.py``.
Covers:
  - TC-1: two sequential run_agent() calls with the same config create the
    MCPAdapter set exactly once (cache hit on the second call).
  - TC-2: a server whose list_tools() fails is closed immediately and NOT
    cached; other servers still load.
  - TC-3: aclose() drains the cache; a second aclose() is a no-op.
  - TC-4: concurrent MCPManager.get_session() for the same server creates
    exactly one session (no leaked exit stack).
"""

import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapper_tools import langgraph_agent, mcp_manager


# --- Stubs -----------------------------------------------------------------

class _StubClient:
    def __init__(self):
        self.closed = False

    async def __aexit__(self, *exc):
        self.closed = True


class _StubTool:
    def __init__(self, name):
        self.name = name
        self.description = "stub"


class _StubAdapter:
    """Stands in for langchain.mcp.MCPAdapter."""
    instances = []

    def __init__(self, config):
        self.config = config
        self.client = _StubClient()
        self.fail = False
        _StubAdapter.instances.append(self)

    async def list_tools(self):
        if self.fail:
            raise RuntimeError("boom")
        server = next(iter(self.config["mcpServers"]))
        return [_StubTool(f"{server}_do_thing")]


class _StubModel:
    async def ainvoke(self, state, config=None):
        from langchain_core.messages import AIMessage
        return {"messages": [AIMessage(content='{"ok": true}')]}


async def _run_agent_once(prompt="hi"):
    return await langgraph_agent.run_agent(
        prompt=prompt,
        tier_config={"model": "stub/model"},
        mcp_servers_config={
            "srv_a": {"transport": "stdio", "command": "echo", "args": ["a"]},
            "srv_b": {"transport": "stdio", "command": "echo", "args": ["b"]},
        },
        model=_StubModel(),
        tools=None,  # force the adapter-creation path
    )


def test_tc1_adapter_created_once():
    langgraph_agent.LANGGRAPH_AVAILABLE = True
    orig_adapter = langgraph_agent.MCPAdapter
    orig_create = langgraph_agent.create_react_agent
    langgraph_agent.MCPAdapter = _StubAdapter
    langgraph_agent.create_react_agent = lambda model, tools, prompt=None: _StubModel()
    try:
        _StubAdapter.instances.clear()
        langgraph_agent._adapter_cache.clear()
        langgraph_agent._active_adapters.clear()

        asyncio.run(_run_agent_once("first"))
        asyncio.run(_run_agent_once("second"))

        assert len(_StubAdapter.instances) == 2, (
            f"expected exactly 2 adapters (one per server) across 2 calls, "
            f"got {len(_StubAdapter.instances)}"
        )
        assert len(langgraph_agent._adapter_cache) == 1, "expected one cache entry"
        print("TC-1 PASS: run_agent() x2 with 2 servers -> 2 adapters total (cache hit on 2nd call)")
    finally:
        langgraph_agent.MCPAdapter = orig_adapter
        langgraph_agent.create_react_agent = orig_create


def test_tc2_failed_server_closed_not_cached():
    langgraph_agent.LANGGRAPH_AVAILABLE = True
    orig_adapter = langgraph_agent.MCPAdapter
    orig_create = langgraph_agent.create_react_agent
    langgraph_agent.create_react_agent = lambda model, tools, prompt=None: _StubModel()

    class _FlakyAdapter(_StubAdapter):
        def __init__(self, config):
            super().__init__(config)
            server = next(iter(config["mcpServers"]))
            if server == "srv_bad":
                self.fail = True

    langgraph_agent.MCPAdapter = _FlakyAdapter
    try:
        _StubAdapter.instances.clear()
        langgraph_agent._adapter_cache.clear()
        langgraph_agent._active_adapters.clear()

        async def run():
            return await langgraph_agent.run_agent(
                prompt="hi",
                tier_config={"model": "stub/model"},
                mcp_servers_config={
                    "srv_bad": {"transport": "stdio", "command": "echo", "args": ["bad"]},
                    "srv_good": {"transport": "stdio", "command": "echo", "args": ["good"]},
                },
                model=_StubModel(),
                tools=None,
            )

        asyncio.run(run())
        bad = [a for a in _StubAdapter.instances if "srv_bad" in a.config["mcpServers"]]
        good = [a for a in _StubAdapter.instances if "srv_good" in a.config["mcpServers"]]
        assert len(bad) == 1 and bad[0].client.closed, "failed adapter must be closed immediately"
        assert len(good) == 1 and not good[0].client.closed, "good adapter must stay open"
        # Cache holds only the good adapter.
        cached_adapters = next(iter(langgraph_agent._adapter_cache.values()))[0]
        assert len(cached_adapters) == 1 and cached_adapters[0] is good[0]
        print("TC-2 PASS: failed list_tools() -> adapter closed immediately, not cached; good server cached")
    finally:
        langgraph_agent.MCPAdapter = orig_adapter
        langgraph_agent.create_react_agent = orig_create


def test_tc3_aclose_idempotent():
    langgraph_agent.LANGGRAPH_AVAILABLE = True
    orig_adapter = langgraph_agent.MCPAdapter
    orig_create = langgraph_agent.create_react_agent
    langgraph_agent.MCPAdapter = _StubAdapter
    langgraph_agent.create_react_agent = lambda model, tools, prompt=None: _StubModel()
    try:
        _StubAdapter.instances.clear()
        langgraph_agent._adapter_cache.clear()
        langgraph_agent._active_adapters.clear()
        asyncio.run(_run_agent_once())
        adapters = list(_StubAdapter.instances)

        asyncio.run(langgraph_agent.aclose())
        assert len(langgraph_agent._adapter_cache) == 0, "cache must be drained"
        assert len(langgraph_agent._active_adapters) == 0, "legacy list must be drained"
        assert all(a.client.closed for a in adapters), "every adapter must be closed"

        asyncio.run(langgraph_agent.aclose())  # second call: no-op, no exception
        print("TC-3 PASS: aclose() drains cache + adapters; second aclose() is a no-op")
    finally:
        langgraph_agent.MCPAdapter = orig_adapter
        langgraph_agent.create_react_agent = orig_create


def test_tc4_concurrent_get_session_single_session():
    # Stub the transport layer so no real subprocess is spawned.
    class _FakeSession:
        def __init__(self):
            self.initialized = False

        async def initialize(self):
            self.initialized = True

    created = {"count": 0}

    class _FakeStack:
        async def enter_async_context(self, cm):
            if hasattr(cm, "__aenter__"):
                return await cm.__aenter__()
            return cm

        async def aclose(self):
            pass

    orig_stack = mcp_manager.AsyncExitStack
    orig_stdio = mcp_manager.stdio_client
    orig_session_cls = mcp_manager.ClientSession
    orig_params = mcp_manager.StdioServerParameters

    class _FakeStdio:
        async def __aenter__(self):
            return ("read", "write")

        async def __aexit__(self, *exc):
            pass

    class _FakeClientSession:
        def __init__(self, read, write):
            created["count"] += 1
            self._s = _FakeSession()

        async def __aenter__(self):
            return self._s

        async def __aexit__(self, *exc):
            pass

    mcp_manager.AsyncExitStack = _FakeStack
    mcp_manager.stdio_client = lambda params: _FakeStdio()
    mcp_manager.ClientSession = _FakeClientSession
    mcp_manager.StdioServerParameters = lambda **kw: object()
    try:
        mgr = mcp_manager.MCPManager({"srv": {"transport": "stdio", "command": "echo", "args": []}})

        async def run():
            return await asyncio.gather(
                mgr.get_session("srv"),
                mgr.get_session("srv"),
                mgr.get_session("srv"),
            )

        sessions = asyncio.run(run())
        assert created["count"] == 1, f"expected exactly 1 session created, got {created['count']}"
        assert all(s is sessions[0] for s in sessions), "all callers must share the one session"
        assert len(mgr._exit_stacks) == 1, "exactly one exit stack must remain (no leak)"
        print("TC-4 PASS: 3 concurrent get_session('srv') -> 1 session, 1 exit stack")
    finally:
        mcp_manager.AsyncExitStack = orig_stack
        mcp_manager.stdio_client = orig_stdio
        mcp_manager.ClientSession = orig_session_cls
        mcp_manager.StdioServerParameters = orig_params


if __name__ == "__main__":
    test_tc1_adapter_created_once()
    test_tc2_failed_server_closed_not_cached()
    test_tc3_aclose_idempotent()
    test_tc4_concurrent_get_session_single_session()
    print("\nALL SELF-CHECKS PASSED")
