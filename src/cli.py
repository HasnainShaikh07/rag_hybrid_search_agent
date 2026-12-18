"""Interactive chat CLI with streaming output and visible tool calls.

Run with:  uv run python -m src.cli
"""

import asyncio
import logging
import os

# Keep the chat clean: no Pydantic AI startup banner or daily update check.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

from pydantic_ai import Agent  # noqa: E402  (must come after the env vars above)
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
)
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from src.agent import create_agent
from src.dependencies import AgentDependencies, create_dependencies
from src.settings import Settings, get_settings

console = Console()


async def run_turn(
    agent: Agent[AgentDependencies, str],
    user_input: str,
    deps: AgentDependencies,
    history: list[ModelMessage],
) -> list[ModelMessage]:
    """Run one user turn, streaming text and tool calls to the terminal.

    `agent.iter()` exposes each step of the agent loop as a "node":
      - ModelRequestNode: the LLM is generating (we stream its text)
      - CallToolsNode:    the LLM asked for tools (we show which, and with what args)

    Args:
        agent: The RAG agent.
        user_input: What the user typed.
        deps: Shared dependencies.
        history: Previous messages, so the agent remembers the conversation.

    Returns:
        The full updated message history.
    """
    async with agent.iter(user_input, deps=deps, message_history=history) as run:
        async for node in run:
            if Agent.is_model_request_node(node):
                started = False
                async with node.stream(run.ctx) as stream:
                    async for event in stream:
                        text = ""
                        if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                            text = event.part.content
                        elif isinstance(event, PartDeltaEvent) and isinstance(
                            event.delta, TextPartDelta
                        ):
                            text = event.delta.content_delta
                        if text:
                            if not started:
                                console.print("[bold blue]Assistant:[/bold blue] ", end="")
                                started = True
                            console.print(text, end="", markup=False, highlight=False)
                if started:
                    console.print()

            elif Agent.is_call_tools_node(node):
                async with node.stream(run.ctx) as stream:
                    async for event in stream:
                        if isinstance(event, FunctionToolCallEvent):
                            args = event.part.args_as_dict()
                            console.print(
                                f"  [cyan]→ {event.part.tool_name}[/cyan] "
                                f"[dim]query={args.get('query')!r} "
                                f"type={args.get('search_type', 'auto')} "
                                f"match_count={args.get('match_count', 5)}[/dim]"
                            )
                        elif isinstance(event, FunctionToolResultEvent):
                            content = event.part.content
                            first_line = content.splitlines()[0] if isinstance(content, str) else ""
                            console.print(f"  [green]✓ {first_line}[/green]")

    assert run.result is not None
    return run.result.all_messages()


def show_welcome(settings: Settings) -> None:
    """Print the banner with the active configuration."""
    console.print(
        Panel(
            f"[bold]Gemini + Pinecone RAG Agent[/bold]\n\n"
            f"LLM:        {settings.llm_model}\n"
            f"Embeddings: {settings.embedding_model} ({settings.embedding_dimension} dims)\n"
            f"Indexes:    {settings.pinecone_index_name} (dense) + "
            f"{settings.pinecone_sparse_index_name} (sparse)\n"
            f"Search:     keyword first ({settings.sparse_model}), semantic fallback "
            f"if best rerank score < {settings.relevance_threshold}\n"
            f"Reranker:   {settings.rerank_model}\n\n"
            "Commands: [cyan]clear[/cyan] (forget conversation), [cyan]exit[/cyan]",
            border_style="blue",
        )
    )


async def main() -> None:
    """Chat loop."""
    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()
    agent = create_agent(settings)
    show_welcome(settings)

    async with create_dependencies(settings) as deps:
        history: list[ModelMessage] = []
        while True:
            try:
                user_input = Prompt.ask("\n[bold green]You[/bold green]").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if user_input.lower() in {"exit", "quit", "q"}:
                break
            if user_input.lower() == "clear":
                history = []
                console.print("[dim]Conversation cleared.[/dim]")
                continue
            if not user_input:
                continue
            try:
                history = await run_turn(agent, user_input, deps, history)
            except Exception as e:  # show the error but keep the chat alive
                console.print(f"[red]Error: {type(e).__name__}: {e}[/red]")

    console.print("[dim]Goodbye![/dim]")


if __name__ == "__main__":
    asyncio.run(main())
