import uuid
import json
from typing import Optional, Literal
from fastapi import APIRouter, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from app.core.graph import build_research_graph
from app.core.state import ResearchState
from app.api.websocket import manager

router = APIRouter()

try:
    graph = build_research_graph()
except Exception as e:
    graph = None

class ResearchRequest(BaseModel):
    query: str
    depth: int = 2
    require_human_gate: bool = False

class ApprovalRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    feedback: Optional[str] = None


@router.post("/research")
async def start_research(req: ResearchRequest, background_tasks: BackgroundTasks):
    global graph
    if not graph:
        graph = build_research_graph()
    
    run_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": run_id}}
    
    state = ResearchState(
        query=req.query,
        depth=req.depth,
        require_human_gate=req.require_human_gate
    )
    
    # Run the graph in background
    async def run_graph():
        try:
            await manager.send_event(run_id, {"agent": "system", "action": "start", "timestamp": "now"})
            async for event in graph.astream(state, config, stream_mode="values"):
                if isinstance(event, ResearchState):
                    phase = event.current_phase
                    await manager.send_event(run_id, {"agent": phase, "action": "update", "timestamp": "now"})
                    if phase == "human_gate":
                        pass
            
            await manager.send_event(run_id, {"agent": "system", "action": "complete", "timestamp": "now"})
        except Exception as e:
            print(f"Graph execution failed: {e}")
            await manager.send_event(run_id, {"agent": "system", "action": "error", "message": str(e), "timestamp": "now"})
            
    background_tasks.add_task(run_graph)
    
    return {"run_id": run_id, "status": "started", "estimated_time": 60}

@router.get("/research/{run_id}/status")
async def get_status(run_id: str):
    global graph
    if not graph:
         graph = build_research_graph()
         
    config = {"configurable": {"thread_id": run_id}}
    try:
        state_snapshot = await graph.aget_state(config)
        if not state_snapshot or not state_snapshot.values:
            raise HTTPException(status_code=404, detail="Run not found")
            
        state = state_snapshot.values
        return {
            "status": "running" if state.get("current_phase") not in ["complete", "human_gate"] else state.get("current_phase"),
            "current_phase": state.get("current_phase"),
            "artifacts_count": len(state.get("artifacts", [])),
            "debate_rounds": state.get("debate_rounds", 0)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/research/{run_id}/report")
async def get_report(run_id: str):
    global graph
    if not graph:
         graph = build_research_graph()
         
    config = {"configurable": {"thread_id": run_id}}
    try:
        state_snapshot = await graph.aget_state(config)
        if not state_snapshot or not state_snapshot.values:
            raise HTTPException(status_code=404, detail="Run not found")
            
        state = state_snapshot.values
        if state.get("current_phase") != "complete":
             return {"message": "Report not complete yet."}
             
        return {
            "report": state.get("final_report"),
            "provenance_graph": state.get("provenance_graph"),
            "debate_log": state.get("debate_log"),
            "artifacts": state.get("artifacts")
        }
    except Exception as e:
         raise HTTPException(status_code=500, detail=str(e))

@router.post("/research/{run_id}/approve")
async def approve_research(run_id: str, req: ApprovalRequest, background_tasks: BackgroundTasks):
    global graph
    if not graph:
         graph = build_research_graph()
         
    config = {"configurable": {"thread_id": run_id}}
    try:
        state_snapshot = await graph.aget_state(config)
        if not state_snapshot or not state_snapshot.values:
            raise HTTPException(status_code=404, detail="Run not found")
            
        if state_snapshot.values.get("current_phase") != "human_gate":
            raise HTTPException(status_code=400, detail="Run is not waiting for human approval")

        current_state = state_snapshot.values
        current_state["human_approval_status"] = req.decision
        if req.feedback and req.decision == "rejected":
             current_state["human_feedback"] = req.feedback
             
        await graph.aupdate_state(config, current_state, as_node="human_gate")
        
        async def resume_graph():
             async for _ in graph.astream(None, config, stream_mode="values"):
                 pass
        background_tasks.add_task(resume_graph)
        
        return {"status": "resumed"}
    except Exception as e:
         raise HTTPException(status_code=500, detail=str(e))

@router.websocket("/ws/research/{run_id}")
async def websocket_endpoint(websocket: WebSocket, run_id: str):
    await manager.connect(run_id, websocket)
    try:
        while True:
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(run_id)
