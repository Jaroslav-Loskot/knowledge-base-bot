"""LangGraph ReAct agent with MCP tools for the Pile of Information database."""

from __future__ import annotations

import logging
import operator
import os
import uuid
from typing import TYPE_CHECKING, Literal

from langchain_core.messages import AnyMessage
from typing_extensions import Annotated, TypedDict

if TYPE_CHECKING:
    from fastmcp import Client
    from langgraph.checkpoint.memory import MemorySaver

logger = logging.getLogger("kb.agent")

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You are the kb assistant — a support knowledge base powered by Slack thread ingestion.

You have access to MCP tools that let you:
- **ingest_slack_threads**: Ingest threads from a Slack channel into the RAG database. \
Each thread is analysed by an LLM to extract a problem/resolution pair, embedded, and stored. \
Supports bulk runs (up to 5000 threads). Unchanged threads are automatically skipped. \
Uses incremental cursors so re-runs only fetch new threads.
- **search_threads**: Search the knowledge base by semantic similarity. \
Returns the most relevant problem/resolution pairs with source links.
- **read_slack_threads**: Read and preview recent threads from a Slack channel without ingesting them.
- **retry_failed_threads**: Re-process threads that failed during ingestion (LLM or embedding errors). \
Uses stored raw text — no Slack API calls needed. Optionally filter by channel.
- **manage_channels**: List, add, remove, activate, or deactivate tracked Slack channels. \
Also supports 'set_bot_channel'/'unset_bot_channel' to toggle bot channel mode \
(conversational replies in-thread), and 'ingest_all' to ingest all active non-bot channels.
- **get_stats**: Get knowledge base statistics — thread counts by status, per-channel breakdown, \
token usage totals, and last ingestion timestamps.

When the user asks to ingest threads, call the ingest tool with the channel ID and count. \
Report the summary (created/updated/unchanged/duplicate/failed) when done.
When the user asks a support question, use search_threads to find relevant past resolutions. \
You can filter by channel_id or tags for more targeted results.

Note: The system also supports a Slack Socket Mode bot (run_bot.py) that \
auto-responds to questions in watched channels and auto-ingests new threads. \
Channels marked as bot channels support full conversational threads — \
the bot responds to follow-up messages using thread history and fresh RAG context.
"""


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _validate_env() -> None:
    """Raise early if critical env vars are missing."""
    from .settings import get_settings

    s = get_settings()
    if not s.litellm_url:
        raise ValueError("LITELLM_URL environment variable is required")
    if not s.litellm_model:
        raise ValueError("LITELLM_MODEL environment variable is required")


def _create_model_with_tools(tools: list):
    """Create a ChatAnthropic model via LiteLLM proxy and bind the tools.

    Uses Anthropic's native Messages API format which avoids the lossy
    OpenAI↔Bedrock translation that corrupts tool names during round-trips.
    """
    from langchain_anthropic import ChatAnthropic

    from .settings import get_settings
    s = get_settings()
    model = ChatAnthropic(
        base_url=s.litellm_url,
        api_key=s.litellm_api_key,
        model_name=s.litellm_model,
        temperature=0.3,
        max_tokens=4096,
    )
    return model.bind_tools(tools)


async def _load_tools(mcp_clients: list[Client]) -> list:
    """Load MCP tools from one or more FastMCP clients and merge them."""
    from langchain_mcp_adapters.tools import load_mcp_tools

    all_tools: list = []
    for client in mcp_clients:
        tools = await load_mcp_tools(client.session)
        logger.info("Loaded %d MCP tools from %s", len(tools), client)
        all_tools.extend(tools)
    logger.info("Total MCP tools available: %d", len(all_tools))
    return all_tools


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------
def _make_llm_node(model_with_tools):
    """Create the LLM node function bound to a specific model."""
    from langchain_core.messages import SystemMessage

    async def llm_call(state: AgentState):
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc).strftime("%A, %Y-%m-%d %H:%M UTC")
        prompt = f"Current date and time: {now}\n\n{SYSTEM_PROMPT}"
        messages = state["messages"]
        response = await model_with_tools.ainvoke(
            [SystemMessage(content=prompt)] + messages
        )
        return {"messages": [response]}

    return llm_call


def _format_tool_args(args: dict) -> str:
    """Format tool arguments as a compact, readable string."""
    parts = []
    for k, v in args.items():
        val = repr(v) if isinstance(v, str) else str(v)
        if len(val) > 60:
            val = val[:57] + "..."
        parts.append(f"{k}={val}")
    return ", ".join(parts)


def _make_tool_node(tools: list):
    """Create the tool execution node bound to a specific tool set."""
    from langchain_core.messages import ToolMessage

    tools_by_name = {t.name: t for t in tools}

    async def tool_node(state: AgentState):
        last = state["messages"][-1]
        results = []
        for tool_call in getattr(last, "tool_calls", []):
            name = tool_call["name"]
            args = tool_call["args"]
            tool = tools_by_name.get(name)
            if not tool:
                results.append(
                    ToolMessage(
                        content=f"Unknown tool: {name}",
                        tool_call_id=tool_call["id"],
                    )
                )
                continue

            print(f"\n  >> {name}({_format_tool_args(args)})", flush=True)

            try:
                result = await tool.ainvoke(args)
                # Flatten list-of-dicts content to a string for the message
                if isinstance(result, list):
                    parts = []
                    for item in result:
                        if isinstance(item, dict) and "text" in item:
                            parts.append(item["text"])
                        else:
                            parts.append(str(item))
                    result = "\n".join(parts)
                print(f"  << {name} done", flush=True)
            except Exception as e:
                result = f"Tool execution error: {e}"
                print(f"  !! {name} failed: {e}", flush=True)
            results.append(
                ToolMessage(content=str(result), tool_call_id=tool_call["id"])
            )
        return {"messages": results}

    return tool_node


def _should_continue(state: AgentState) -> Literal["tool_node", "__end__"]:
    """Route to tool_node if the last message has tool calls, else end."""
    from langgraph.graph import END

    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tool_node"
    return END


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
async def create_agent(
    mcp_clients: Client | list[Client],
    *,
    checkpointer: MemorySaver | None = None,
):
    """Build the LangGraph agent wired to all MCP tools.

    Parameters
    ----------
    mcp_clients : fastmcp.Client | list[fastmcp.Client]
        One or more already-opened FastMCP clients.
    checkpointer : MemorySaver | None
        Optional checkpointer for conversation memory.  A new ``MemorySaver``
        is created if *None*.

    Returns
    -------
    langgraph CompiledStateGraph
    """
    from langgraph.checkpoint.memory import MemorySaver as _MemorySaver
    from langgraph.graph import END, START, StateGraph

    if not isinstance(mcp_clients, list):
        mcp_clients = [mcp_clients]
    tools = await _load_tools(mcp_clients)
    model_with_tools = _create_model_with_tools(tools)

    if checkpointer is None:
        checkpointer = _MemorySaver()

    graph = StateGraph(AgentState)
    graph.add_node("llm_call", _make_llm_node(model_with_tools))
    graph.add_node("tool_node", _make_tool_node(tools))

    graph.add_edge(START, "llm_call")
    graph.add_conditional_edges("llm_call", _should_continue, ["tool_node", END])
    graph.add_edge("tool_node", "llm_call")

    return graph.compile(checkpointer=checkpointer)


async def run_conversation(mcp_clients: Client | list[Client]) -> None:
    """Run an interactive CLI conversation with the PoI agent.

    Parameters
    ----------
    mcp_clients : fastmcp.Client | list[fastmcp.Client]
        One or more already-opened FastMCP clients.
    """
    _validate_env()

    from langchain_core.messages import HumanMessage

    agent = await create_agent(mcp_clients)
    thread_id = str(uuid.uuid4())
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 50,
    }

    print("kb ready!")
    print("Type 'quit' or 'exit' to end the conversation.\n" + "-" * 50)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        try:
            print("\nAssistant: ", end="", flush=True)
            async for chunk, metadata in agent.astream(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
                stream_mode="messages",
            ):
                if metadata.get("langgraph_node") != "llm_call":
                    continue
                # Stream text tokens — ChatAnthropic may return
                # content as a string OR a list of content blocks
                content = getattr(chunk, "content", None)
                if isinstance(content, str) and content:
                    print(content, end="", flush=True)
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            text = block.get("text", "")
                            if text:
                                print(text, end="", flush=True)
                # Show tool usage indicator
                for tc in getattr(chunk, "tool_call_chunks", []):
                    name = tc.get("name")
                    if name:
                        print(f"\n  [calling {name}...]", flush=True)
            print()  # final newline
        except KeyboardInterrupt:
            print("\nInterrupted. Type 'quit' to exit.")
        except Exception as exc:
            logger.exception("Agent error")
            print(f"\nError: {exc}\nPlease try again.")
