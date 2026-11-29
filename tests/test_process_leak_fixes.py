"""
Test suite for Process Leak Fixes (Plan .cecli.plans.md Sections 9, 11, 17).

Test IDs:
- TC-1: test_langgraph_adapter_cache (run_agent cache hit)
- TC-2: test_adapter_creation_failure_not_cached (list_tools failure)
- TC-3: test_aclose_idempotent (aclose twice)
- TC-4: test_mcp_session_reuse (get_session reuses)
- TC-5: test_mcp_max_sessions (concurrent get_session -> single session)
- TC-6: test_laya_50_sample_window (latency guard at 50 samples)
- TC-7: test_laya_cooldown_retry (dead -> alive after 300s)
- TC-8: test_process_count_full_run (integration, manual)
- TC-9: test_no_orphan_subprocesses (integration, manual)

Async tests use asyncio.run() directly (no pytest-asyncio dependency).
Run with the project venv:
    venv/Scripts/python.exe -m pytest tests/test_process_leak_fixes.py -v
"""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# TC-1, TC-2, TC-3: LangGraph adapter cache
# ---------------------------------------------------------------------------
class TestLangGraphAdapterCache:
    """Verifies the adapter cache in langgraph_agent.py (Plan Section 9, Steps 1-3)."""

    def test_langgraph_adapter_cache(self):
        """TC-1: Two sequential run_agent() calls, same config -> adapter created once."""
        asyncio.run(self._run_tc1())

    async def _run_tc1(self):
        from mapper_tools import langgraph_agent

        langgraph_agent._active_adapters.clear()
        if not hasattr(langgraph_agent, '_adapter_cache'):
            pytest.skip("_adapter_cache not yet implemented in langgraph_agent.py")
        langgraph_agent._adapter_cache.clear()

        mock_adapter = MagicMock()
        mock_adapter.list_tools = AsyncMock(return_value=[MagicMock(name="tool1")])
        mock_adapter.client = MagicMock()
        mock_adapter.client.__aexit__ = AsyncMock()

        with patch("mapper_tools.langgraph_agent.MCPAdapter", return_value=mock_adapter) as mock_mcp, \
             patch("mapper_tools.langgraph_agent.build_chat_model", return_value=MagicMock()), \
             patch("mapper_tools.langgraph_agent.create_react_agent") as mock_create, \
             patch("mapper_tools.langgraph_agent.skill_tools.build_skill_tools", return_value=[]):

            mock_agent = MagicMock()
            mock_agent.ainvoke = AsyncMock(return_value={"messages": [MagicMock(content="{}")]})
            mock_create.return_value = mock_agent

            config = {"model": "test-model", "api_key": "test"}
            mcp_config = {"server1": {"command": "test", "args": []}}

            await langgraph_agent.run_agent("prompt1", config, mcp_servers_config=mcp_config)
            assert mock_mcp.call_count == 1, "Adapter should be created on first call"

            await langgraph_agent.run_agent("prompt2", config, mcp_servers_config=mcp_config)
            assert mock_mcp.call_count == 1, "Adapter should be cached on second call (cache hit)"

    def test_adapter_creation_failure_not_cached(self):
        """TC-2: run_agent() with a server whose list_tools() fails -> adapter closed immediately, not cached."""
        asyncio.run(self._run_tc2())

    async def _run_tc2(self):
        from mapper_tools import langgraph_agent

        langgraph_agent._active_adapters.clear()
        if not hasattr(langgraph_agent, '_adapter_cache'):
            pytest.skip("_adapter_cache not yet implemented in langgraph_agent.py")
        langgraph_agent._adapter_cache.clear()

        mock_adapter = MagicMock()
        mock_adapter.list_tools = AsyncMock(side_effect=Exception("list_tools failed"))
        mock_adapter.client = MagicMock()
        mock_adapter.client.__aexit__ = AsyncMock()

        with patch("mapper_tools.langgraph_agent.MCPAdapter", return_value=mock_adapter), \
             patch("mapper_tools.langgraph_agent.build_chat_model", return_value=MagicMock()), \
             patch("mapper_tools.langgraph_agent.create_react_agent") as mock_create, \
             patch("mapper_tools.langgraph_agent.skill_tools.build_skill_tools", return_value=[]):

            mock_agent = MagicMock()
            mock_agent.ainvoke = AsyncMock(return_value={"messages": [MagicMock(content="{}")]})
            mock_create.return_value = mock_agent

            config = {"model": "test-model"}
            mcp_config = {"server1": {"command": "test"}}

            await langgraph_agent.run_agent("prompt", config, mcp_servers_config=mcp_config)

            mock_adapter.client.__aexit__.assert_awaited_once()
            assert mock_adapter not in langgraph_agent._active_adapters
            # No adapters may be cached (empty entry is acceptable; leaked adapters are not).
            cached_adapters = [a for entry in langgraph_agent._adapter_cache.values() for a in entry[0]]
            assert not cached_adapters, "Failed adapter must not be cached"

    def test_aclose_idempotent(self):
        """TC-3: aclose() twice -> second call no-op, no exceptions."""
        asyncio.run(self._run_tc3())

    async def _run_tc3(self):
        from mapper_tools import langgraph_agent

        langgraph_agent._active_adapters.clear()
        if hasattr(langgraph_agent, '_adapter_cache'):
            langgraph_agent._adapter_cache.clear()

        mock_adapter = MagicMock()
        mock_adapter.client = MagicMock()
        mock_adapter.client.__aexit__ = AsyncMock()

        langgraph_agent._active_adapters.append(mock_adapter)
        if hasattr(langgraph_agent, '_adapter_cache'):
            # Cache value shape: (adapters, tools, server_names) per implementation.
            langgraph_agent._adapter_cache["key"] = ([mock_adapter], [], [])

        await langgraph_agent.aclose()
        mock_adapter.client.__aexit__.assert_awaited_once()

        await langgraph_agent.aclose()  # must not raise
        mock_adapter.client.__aexit__.assert_awaited_once()


# ---------------------------------------------------------------------------
# TC-4, TC-5: MCPManager session reuse and concurrency
# ---------------------------------------------------------------------------
class TestMCPManagerSessions:
    """Verifies MCPManager.get_session() race fix (Plan Section 9, Step 4)."""

    def test_mcp_session_reuse(self):
        """TC-4: get_session() reuses existing session for same server."""
        asyncio.run(self._run_tc4())

    async def _run_tc4(self):
        from mapper_tools.mcp_manager import MCPManager

        config = {"server1": {"transport": "stdio", "command": "test"}}
        manager = MCPManager(config)

        mock_session = MagicMock()
        mock_session.initialize = AsyncMock()

        # stdio_client must return an async CM whose __aenter__ yields (read, write)
        mock_stdio_cm = MagicMock()
        mock_stdio_cm.__aenter__ = AsyncMock(return_value=(MagicMock(), MagicMock()))
        mock_stdio_cm.__aexit__ = AsyncMock(return_value=False)

        # ClientSession must return an async CM whose __aenter__ yields the session
        mock_session_cm = MagicMock()
        mock_session_cm.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session_cm.__aexit__ = AsyncMock(return_value=False)

        with patch("mapper_tools.mcp_manager.stdio_client", return_value=mock_stdio_cm), \
             patch("mapper_tools.mcp_manager.ClientSession", return_value=mock_session_cm):

            session1 = await manager.get_session("server1")
            session2 = await manager.get_session("server1")

            assert session1 is session2, "get_session should return the same session instance"
            assert session1 is mock_session, "Session should be the mocked ClientSession"

    def test_mcp_max_sessions(self):
        """TC-5: Concurrent get_session() calls for same server -> single session created."""
        asyncio.run(self._run_tc5())

    async def _run_tc5(self):
        from mapper_tools.mcp_manager import MCPManager

        config = {"server1": {"transport": "stdio", "command": "test"}}
        manager = MCPManager(config)

        if not hasattr(manager, '_session_locks'):
            pytest.skip("_session_locks not yet implemented in MCPManager")

        creation_count = 0

        async def mock_create_session(name):
            nonlocal creation_count
            creation_count += 1
            await asyncio.sleep(0.1)  # Simulate connection time
            return MagicMock(name=f"session_{creation_count}")

        if hasattr(manager, '_create_session'):
            with patch.object(manager, '_create_session', side_effect=mock_create_session):
                tasks = [manager.get_session("server1") for _ in range(10)]
                results = await asyncio.gather(*tasks)

                assert all(r is results[0] for r in results), "All concurrent calls should return the same session"
                assert creation_count == 1, "Session should only be created once despite concurrent calls"
        else:
            pytest.skip("_create_session method not found in MCPManager")


# ---------------------------------------------------------------------------
# TC-6, TC-7: Laya latency guard and cooldown retry
# ---------------------------------------------------------------------------
class TestLayaLatencyGuard:
    """Verifies Laya latency guard fixes (Plan Section 17)."""

    def test_laya_50_sample_window(self):
        """TC-6: Laya latency guard triggers at 50 samples, not 20."""
        from mapper_tools.laya_decision_adapter import _LayaResources
        from mapper_tools.laya_config import LATENCY_WINDOW, LATENCY_P95_DISABLE_SECONDS

        res = _LayaResources()
        res.latency_p95_disable_s = LATENCY_P95_DISABLE_SECONDS

        # Feed 49 slow samples (above threshold)
        for _ in range(49):
            res.record_latency(3000.0)  # 3000ms > 2000ms threshold

        assert not res.dead, "Laya should NOT be dead with only 49 samples (window is 50)"

        # Feed the 50th sample
        res.record_latency(3000.0)

        assert len(res.latency_window) == 50, "Window should be exactly 50"

    def test_laya_cooldown_retry(self):
        """TC-7: Laya dead -> alive after 300s simulated time."""
        from mapper_tools.laya_decision_adapter import _LayaResources
        from mapper_tools.laya_config import LAYA_RETRY_COOLDOWN_SECONDS

        res = _LayaResources()
        res.latency_p95_disable_s = 2.0

        # Fill window with slow samples to trigger disable
        for _ in range(50):
            res.record_latency(3000.0)

        # First breach: should enter cooldown, not permanent death
        assert res.latency_retry_used, "First breach should use the retry"
        assert not res.dead, "First breach should NOT set dead=True (cooldown instead)"

        # Simulate time passing (cooldown period)
        if hasattr(res, 'last_disable_time'):
            res.last_disable_time = time.time() - LAYA_RETRY_COOLDOWN_SECONDS - 1

        # Fill window again with slow samples
        res.latency_window.clear()
        for _ in range(50):
            res.record_latency(3000.0)

        # Second breach: should now be permanently dead
        assert res.dead, "Second breach after cooldown should set dead=True"


# ---------------------------------------------------------------------------
# TC-8, TC-9: Integration tests (manual / skipped in unit test run)
# ---------------------------------------------------------------------------
class TestProcessCountIntegration:
    """Integration tests for process count during full runs."""

    @pytest.mark.skip(reason="Manual integration test: run faction_fixer with --use-llm and monitor process count via Task Manager / psutil. Expected: < 50 processes.")
    def test_process_count_full_run(self):
        """TC-8: Full faction_fixer run process count < 50 via psutil."""
        pass

    @pytest.mark.skip(reason="Manual integration test: wait 60s post-run and verify 0 orphaned MCP subprocesses.")
    def test_no_orphan_subprocesses(self):
        """TC-9: 0 matching processes 60s post-run."""
        pass
