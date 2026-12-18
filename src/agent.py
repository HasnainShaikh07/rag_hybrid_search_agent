"""The Pydantic AI agent: a Gemini model + one retrieval tool.

The LLM decides *whether* and *what* to search; the tool does the searching.
"""

from pydantic_ai import Agent, RunContext

from src.dependencies import AgentDependencies
from src.prompts import MAIN_SYSTEM_PROMPT
from src.providers import get_llm_model
from src.settings import Settings
from src.tools import SearchType, format_results_for_llm, search_documents


def create_agent(settings: Settings) -> Agent[AgentDependencies, str]:
    """Build the RAG agent.

    Args:
        settings: Application settings (picks the Gemini model).

    Returns:
        A Pydantic AI Agent that expects AgentDependencies at run time.
    """
    agent = Agent(
        get_llm_model(settings),
        deps_type=AgentDependencies,
        instructions=MAIN_SYSTEM_PROMPT,
    )
    agent.tool(search_knowledge_base)
    return agent


async def search_knowledge_base(
    ctx: RunContext[AgentDependencies],
    query: str,
    match_count: int = 5,
    search_type: SearchType = "hybrid",
) -> str:
    """Search the company knowledge base for passages relevant to the query.

    Args:
        ctx: Run context; `ctx.deps` holds the embedder and vector store.
        query: A focused search query written in natural language.
        match_count: How many passages to return (1-15).
        search_type: "hybrid" (default, best for almost everything: keyword + semantic
            search merged), "fallback" (keyword first, semantic only if needed),
            "keyword" (exact words only) or "semantic" (meaning only).

    Returns:
        Numbered passages with their source documents.
    """
    results = await search_documents(ctx.deps, query, match_count, search_type)
    return format_results_for_llm(results)
