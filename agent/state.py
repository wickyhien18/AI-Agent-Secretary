from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """
    Shared state passed between every node in the graph.
    Each node reads part of this state and returns a partial update;
    LangGraph merges the update back into the full state automatically.
    """

    #Full converstation history, include AIMessage (with tool_calls)
    #and ToolMessage (tool_results). 'add_message' is a reducer:
    #instead of overwriting this list on every node return, it appends
    #new messages to the existing ones,
    messages: Annotated[list, add_messages]

    # Who is asking. Set by the app/CLI, never by the model. The role decides which
    # tools may run (see agent.tools.TOOLS_BY_ROLE); user_id goes into the audit log.
    role: str                # "staff" or "admin"
    user_id: str

    # Number of plan -> act -> observe cycles completed so far.
    # Used to hard-stop the loop if the agent keep looping
    # without reaching an answer (avoids infinite cost/latency)
    step_count: int

    plan: list[dict]        # ordered list of steps, written once by planner
    current_step: int      # index into plan, advanced by advance_step
    tool_rounds: int
