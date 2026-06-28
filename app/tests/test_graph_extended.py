import pytest
from unittest.mock import AsyncMock, patch
from app.core.state import ResearchState, ResearchArtifact
from app.core.graph import route_after_debate, route_before_synthesis
from app.agents.critic import DebateTurn, Challenge

def test_route_after_debate_max_rounds():
    challenge = Challenge(target_artifact_id="123", challenge_type="bias", reasoning="Biased", severity=0.8)
    turn = DebateTurn(challenge=challenge, response="My defense", resolved=False)
    
    state = ResearchState(
        query="test",
        artifacts=[],
        debate_log=[turn],
        debate_rounds=3
    )
    
    next_node = route_after_debate(state)
    assert next_node == "human_gate"

def test_route_before_synthesis_low_confidence():
    artifact = ResearchArtifact(
        artifact_id="123", content="Bad claim", source_url="url", 
        source_type="web", confidence_score=0.5, agent_name="researcher", timestamp="now"
    )
    
    state = ResearchState(
        query="test",
        artifacts=[artifact]
    )
    
    next_node = route_before_synthesis(state)
    assert next_node == "human_gate"
