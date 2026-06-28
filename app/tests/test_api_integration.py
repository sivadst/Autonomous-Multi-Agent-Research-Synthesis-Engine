import pytest
from httpx import AsyncClient, ASGITransport
from app.api.main import app

@pytest.mark.asyncio
async def test_api_integration_mock_run():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.post("/research", json={"query": "test query", "depth": 1})
    
    assert response.status_code == 200
    data = response.json()
    assert "run_id" in data
    assert data["status"] == "started"
    
    run_id = data["run_id"]
    
    # Check status endpoint
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        status_response = await ac.get(f"/research/{run_id}/status")
        
    assert status_response.status_code == 200
    assert "status" in status_response.json()
