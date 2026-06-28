import pytest
from app.core.graph import build_research_graph
from app.core.state import ResearchState
from unittest.mock import patch, AsyncMock
from app.agents.researcher import SubQueries, ExtractedClaimsList, ExtractedClaim

@pytest.mark.asyncio
async def test_graph_compilation_and_mock_run():
    # Only test that graph compiles and basic state setup works
    graph = build_research_graph()
    
    assert "research" in graph.nodes
    assert "human_gate" in graph.nodes
