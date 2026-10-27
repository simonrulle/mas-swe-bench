from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    issue_description: str
    repo_path: str
    instance_id: str
    iteration_count: int
    max_iterations: int
    current_patch: str
    test_output: str
    test_exit_code: int | None
    tests_passed: bool
    is_resolved: bool  # Nur nach offizieller SWE-bench-Evaluation setzen
    prompt_tokens: int
    completion_tokens: int
    total_cost_usd: float
    supervisor_steps: int
