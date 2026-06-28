import os
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from app.core.state import ResearchState
from app.agents import ResearcherNode, CriticNode, DebateNode, FactCheckerNode, SynthesizerNode

def get_checkpointer():
    redis_url = os.getenv("REDIS_URL")
    if redis_url:
        try:
            from langgraph.checkpoint.redis import AsyncRedisSaver
            from redis.asyncio import Redis
            redis_client = Redis.from_url(redis_url)
            return AsyncRedisSaver(redis_client)
        except ImportError:
            print("Warning: langgraph-checkpoint-redis not installed, falling back to MemorySaver")
            return MemorySaver()
    return MemorySaver()


def route_after_critique(state: ResearchState) -> Literal["debate", "fact_check"]:
    """
    Routes after critique phase.
    If the critic found high-severity challenges, route to 'debate'.
    Otherwise, proceed to 'fact_check'.
    """
    if state.current_phase == "debate":
         return "debate"
    return "fact_check"

def route_after_debate(state: ResearchState) -> Literal["critique", "human_gate", "fact_check"]:
    """
    Routes after debate phase.
    If maximum debate rounds (3) are reached and there are still unresolved challenges,
    route to 'human_gate' for manual intervention.
    Otherwise, go back to 'critique' to evaluate the debater's response.
    """
    unresolved_turns = [t for t in state.debate_log if not t.resolved]
    if not unresolved_turns:
        return "fact_check"
    
    if state.debate_rounds >= 3:
        # Trigger reason tracked via a side effect in edge for now
        state.human_gate_trigger_reason = "debate_max_rounds_reached"
        return "human_gate"
        
    return "critique"

def route_before_synthesis(state: ResearchState) -> Literal["synthesize", "human_gate"]:
    """
    Routes before synthesis phase.
    If any artifact has a confidence score < 0.8, route to 'human_gate'.
    Otherwise, proceed to 'synthesize'.
    """
    for artifact in state.artifacts:
        if artifact.confidence_score < 0.8:
            state.human_gate_trigger_reason = "low_confidence_score"
            return "human_gate"
    return "synthesize"

def route_after_human_gate(state: ResearchState) -> Literal["research", "synthesize"]:
    """
    Routes after human gate phase.
    If the human rejected the artifacts (provided feedback), route back to 'research'.
    If approved, proceed to 'synthesize'.
    """
    if state.human_approval_status == "rejected":
        return "research"
    return "synthesize"

def build_research_graph() -> StateGraph:
    researcher = ResearcherNode()
    critic = CriticNode()
    debater = DebateNode()
    fact_checker = FactCheckerNode()
    synthesizer = SynthesizerNode()
    
    async def human_gate_node(state: ResearchState) -> ResearchState:
        new_state = state.model_dump()
        new_state["current_phase"] = "human_gate"
        return ResearchState(**new_state)

    workflow = StateGraph(ResearchState)
    
    workflow.add_node("research", researcher)
    workflow.add_node("critique", critic)
    workflow.add_node("debate", debater)
    workflow.add_node("fact_check", fact_checker)
    workflow.add_node("synthesize", synthesizer)
    workflow.add_node("human_gate", human_gate_node)
    
    workflow.add_edge(START, "research")
    workflow.add_edge("research", "critique")
    
    workflow.add_conditional_edges(
        "critique",
        route_after_critique,
        {
            "debate": "debate",
            "fact_check": "fact_check"
        }
    )
    
    workflow.add_conditional_edges(
        "debate",
        route_after_debate,
        {
            "critique": "critique",
            "human_gate": "human_gate",
            "fact_check": "fact_check"
        }
    )
    
    workflow.add_conditional_edges(
        "fact_check",
        route_before_synthesis,
        {
            "synthesize": "synthesize",
            "human_gate": "human_gate"
        }
    )
    
    workflow.add_conditional_edges(
        "human_gate",
        route_after_human_gate,
        {
            "research": "research",
            "synthesize": "synthesize"
        }
    )
    
    workflow.add_edge("synthesize", END)
    
    return workflow.compile(checkpointer=get_checkpointer())
