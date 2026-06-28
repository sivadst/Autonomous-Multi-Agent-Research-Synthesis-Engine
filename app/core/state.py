from typing import Optional, Literal, List, Dict
from pydantic import BaseModel, Field

class ResearchArtifact(BaseModel):
    artifact_id: str
    content: str
    source_url: str
    source_type: str
    confidence_score: float
    agent_name: str
    timestamp: str

class Challenge(BaseModel):
    target_artifact_id: str
    challenge_type: str
    reasoning: str
    severity: float

class DebateTurn(BaseModel):
    challenge: Challenge
    response: str
    resolved: bool

class VerificationResult(BaseModel):
    artifact_id: str
    verified: bool
    status: Literal["verified", "false", "unverified"]
    notes: Optional[str] = None

class ResearchState(BaseModel):
    query: str
    depth: int = 2
    current_phase: Literal["research", "critique", "fact_check", "debate", "synthesize", "human_gate", "complete"] = "research"
    artifacts: List[ResearchArtifact] = Field(default_factory=list)
    debate_log: List[DebateTurn] = Field(default_factory=list)
    provenance_graph: Dict[str, List[str]] = Field(default_factory=dict)
    final_report: Optional[str] = None
    human_approval_status: Optional[Literal["approved", "rejected", "pending"]] = None
    human_feedback: Optional[str] = None
    human_gate_trigger_reason: Optional[str] = None
    debate_rounds: int = 0
    require_human_gate: bool = False
