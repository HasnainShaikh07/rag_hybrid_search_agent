"""Agent wiring, tested with Pydantic AI's TestModel (no LLM calls)."""

from pydantic_ai.models.test import TestModel

from src.agent import create_agent
from src.cli import run_turn


async def test_agent_calls_search_tool(settings, deps, fake_store) -> None:
    agent = create_agent(settings)

    with agent.override(model=TestModel()):
        result = await agent.run("What is the revenue goal?", deps=deps)

    assert fake_store.keyword_queries, "the agent should have searched the knowledge base"
    assert "search_knowledge_base" in result.output


async def test_cli_streaming_turn_returns_history(settings, deps) -> None:
    agent = create_agent(settings)

    with agent.override(model=TestModel()):
        history = await run_turn(agent, "hello", deps, [])
        history = await run_turn(agent, "and again", deps, history)

    assert len(history) >= 4  # two user turns + model replies are remembered
