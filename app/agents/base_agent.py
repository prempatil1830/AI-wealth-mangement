"""
base_agent.py
─────────────
Abstract base class shared by all LangGraph agents in this system.

What this provides:
  1. A standard AgentState TypedDict — the shared state dict that flows
     through every node in the LangGraph StateGraph
  2. A factory method to build the LLM with tool binding
  3. A standard invoke() method to run any agent and return results
  4. Shared error handling and logging

How LangGraph works (mental model):
  ┌──────────────────────────────────────────────────────────┐
  │                     StateGraph                           │
  │                                                          │
  │   START → [agent_node] → [tool_node] → [agent_node] →   │
  │                  ↑            │                          │
  │                  └────────────┘  (loop until done)       │
  │                                        ↓                 │
  │                                       END                │
  └──────────────────────────────────────────────────────────┘

  - StateGraph holds an AgentState dict that persists across all nodes
  - agent_node: LLM decides what to do (call a tool, or finish)
  - tool_node:  Executes the chosen tool and appends the result
  - The graph loops between agent_node and tool_node until the LLM
    issues no more tool calls → END

AgentState accumulates messages at each step via the add_messages reducer.
"""

import logging
from typing import TypedDict, Annotated
from abc import ABC, abstractmethod
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langgraph.graph.message import add_messages
from app.config.settings import settings

logger = logging.getLogger(__name__)


# ─── Shared state schema ──────────────────────────────────────────────────────

class AgentState(TypedDict):
    """
    The state dict that flows through every node in a LangGraph StateGraph.

    Fields:
        messages:     Full conversation + tool call history.
                      add_messages is a LangGraph reducer — it APPENDS
                      new messages rather than replacing the list. This
                      lets the graph accumulate history across loop iterations.

        portfolio_id: Optional portfolio context for DB-scoped queries.

        user_id:      The authenticated user making the request.

        session_id:   Chat session for conversation continuity.

        agent_used:   Which sub-agent handled the query (set on completion).

        sources:      Source references from RAG retrieval (document names, URLs).

        error:        Set if something went wrong; planner returns friendly error.
    """
    messages: Annotated[list[BaseMessage], add_messages]
    portfolio_id: str | None
    user_id: str | None
    session_id: str | None
    agent_used: str
    sources: list[str]
    error: str | None


# ─── LLM factory ─────────────────────────────────────────────────────────────

def build_llm(temperature: float | None = None) -> ChatGroq:
    """
    Construct the ChatGroq LLM instance used by all agents.

    Why ChatGroq?
    LangGraph's tool-calling loop depends on the LLM returning structured
    tool_call objects. Groq does this reliably via the langchain-groq integration.
    All agents call build_llm() — swapping model or provider here propagates
    the change everywhere automatically.

    temperature:
      Lower = more deterministic (risk/portfolio agents use 0.0–0.1).
      Higher = more flexible (planner uses 0.2 for intent routing).
    """
    return ChatGroq(
        model=settings.GROQ_MODEL,
        temperature=temperature if temperature is not None else settings.LLM_TEMPERATURE,
        api_key=settings.GROQ_API_KEY,
    )


# ─── Base agent class ─────────────────────────────────────────────────────────

class BaseAgent(ABC):
    """
    Abstract base for all LangGraph agents.

    Subclasses MUST implement:
      - system_prompt (property) → agent persona and capability description
      - tools (property)         → list of LangChain @tool functions
      - build_graph()            → assemble and compile the StateGraph

    Subclasses MAY override:
      - invoke() → add pre/post-processing around the graph run
    """

    name: str = "base_agent"
    temperature: float = 0.1

    def __init__(self, temperature: float | None = None, **kwargs):
        if temperature is not None:
            self.temperature = temperature
        for k, v in kwargs.items():
            setattr(self, k, v)
        self.llm = build_llm(self.temperature)
        self.graph = self.build_graph()
        logger.info(f"✅ {self.__class__.__name__} initialised")

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """Agent-specific system prompt defining its persona and scope."""
        ...

    @property
    @abstractmethod
    def tools(self) -> list:
        """LangChain tools this agent can call."""
        ...

    @abstractmethod
    def build_graph(self):
        """Assemble and compile the LangGraph StateGraph."""
        ...

    def _get_system_message(self) -> SystemMessage:
        return SystemMessage(content=self.system_prompt)

    async def invoke(
        self,
        message: str,
        history: list[dict] | None = None,
        portfolio_id: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> dict:
        """
        Run the agent graph on a user message and return the result.

        Steps:
        1. Convert history dicts (from MongoDB) → LangChain message objects
        2. Build the initial AgentState with the new user message appended
        3. ainvoke() the compiled LangGraph (runs the full agent loop)
        4. Extract the final AI message from state["messages"]
        5. Return structured output dict

        history format expected (from MongoDB chat_history):
          [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
        """
        # Step 1: Convert raw history to LangChain messages
        history_messages: list[BaseMessage] = []
        for msg in (history or []):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                history_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                history_messages.append(AIMessage(content=content))

        # Step 2: Build initial state
        initial_state: AgentState = {
            "messages": [self._get_system_message()] + history_messages + [HumanMessage(content=message)],
            "portfolio_id": portfolio_id,
            "user_id": user_id,
            "session_id": session_id,
            "agent_used": self.name,
            "sources": [],
            "error": None,
        }

        try:
            # Step 3: Run the full LangGraph agent loop
            final_state = await self.graph.ainvoke(initial_state)

            # Step 4: Extract last AI message (skip System + Human messages)
            ai_messages = [
                m for m in final_state["messages"]
                if isinstance(m, AIMessage) and m.content
            ]
            response = ai_messages[-1].content if ai_messages else "No response generated."

            return {
                "output": response,
                "agent_used": final_state.get("agent_used", self.name),
                "sources": final_state.get("sources", []),
                "error": final_state.get("error"),
            }

        except Exception as e:
            logger.error(f"{self.__class__.__name__} failed: {e}", exc_info=True)
            return {
                "output": "I encountered an error processing your request. Please try again.",
                "agent_used": self.name,
                "sources": [],
                "error": str(e),
            }