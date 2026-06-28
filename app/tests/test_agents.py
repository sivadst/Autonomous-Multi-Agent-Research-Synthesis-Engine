import pytest
from unittest.mock import AsyncMock, patch
from app.core.state import ResearchState, ResearchArtifact
from app.agents import ResearcherNode, CriticNode
from app.agents.researcher import SubQueries, ExtractedClaimsList, ExtractedClaim

@pytest.mark.asyncio
async def test_researcher_agent():
    state = ResearchState(query="Fusion energy updates")
    
    with patch("app.core.llm.OpenAIProvider.astructured_generate", new_callable=AsyncMock) as mock_llm:
        # Mock sub-queries
        mock_llm.side_effect = [
            SubQueries(queries=["q1"]),
            ExtractedClaimsList(claims=[ExtractedClaim(content="Claim 1", quote="Quote 1", confidence=0.9)]),
            ExtractedClaimsList(claims=[ExtractedClaim(content="Claim 2", quote="Quote 2", confidence=0.9)])
        ]
        
        researcher = ResearcherNode()
        new_state = await researcher.execute(state)
        
        assert len(new_state.artifacts) > 0
        assert new_state.current_phase == "critique"

@pytest.mark.asyncio
async def test_critic_agent():
    artifact = ResearchArtifact(
        artifact_id="123", content="Bad claim", source_url="url", 
        source_type="web", confidence_score=0.9, agent_name="researcher", timestamp="now"
    )
    state = ResearchState(query="Test", artifacts=[artifact])
    
    with patch("app.core.llm.OpenAIProvider.astructured_generate", new_callable=AsyncMock) as mock_llm:
        from app.agents.critic import CriticEvaluation, Challenge
        mock_llm.return_value = CriticEvaluation(challenges=[
            Challenge(target_artifact_id="123", challenge_type="bias", reasoning="Biased", severity=0.8)
        ], satisfied=False)
        
        critic = CriticNode()
        new_state = await critic.execute(state)
        
        assert new_state.current_phase == "debate"
        assert len(new_state.debate_log) == 1
