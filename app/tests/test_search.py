import pytest
from app.tools.search import MockSearchTool

@pytest.mark.asyncio
async def test_mock_search_tool():
    tool = MockSearchTool()
    results = await tool.asearch("test query")
    assert len(results) == 1
    assert "Mocked Search Result" in results[0].title
