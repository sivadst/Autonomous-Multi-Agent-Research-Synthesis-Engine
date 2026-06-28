import json
from typing import List, Optional
from pydantic import BaseModel, Field
from app.agents.base import BaseAgent
from app.core.state import ResearchState, Challenge, DebateTurn
from langchain_core.messages import SystemMessage, HumanMessage

class ChallengeList(BaseModel):
    challenges: List[Challenge]

class CriticEvaluation(BaseModel):
    challenges: List[Challenge] = Field(description="New or ongoing challenges. Empty if all satisfied.")
    satisfied: bool = Field(description="True if the critic is completely satisfied with all researcher responses")

class DebateResponse(BaseModel):
    response: str
    
class CriticNode(BaseAgent):
    async def execute(self, state: ResearchState) -> ResearchState:
        prompt = (
            "You are a skeptical peer reviewer. Given the researcher's artifacts and any ongoing debate, identify: "
            "logical fallacies, unsupported claims, missing counter-evidence, and source bias. "
            "If there is a debate log, evaluate the researcher's responses to your previous challenges. "
            "If you are satisfied with their defense, mark satisfied=True and return an empty list of challenges. "
            "Otherwise, return the list of unresolved or new challenges."
        )
        
        artifacts_json = json.dumps([a.model_dump() for a in state.artifacts], indent=2)
        debate_json = json.dumps([d.model_dump() for d in state.debate_log], indent=2)
        
        content = f"Query: {state.query}\n\nArtifacts:\n{artifacts_json}"
        if state.debate_log:
            content += f"\n\nDebate History:\n{debate_json}"
            
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content=content)
        ]
        
        evaluation = await self.llm.astructured_generate(messages, CriticEvaluation)
        
        new_state_dict = state.model_dump()
        
        if state.debate_log:
            # If critic is evaluating previous rounds, mark them resolved if critic is satisfied or didn't re-raise them
            active_targets = [c.target_artifact_id for c in evaluation.challenges]
            for turn in new_state_dict["debate_log"]:
                if not turn["resolved"] and turn["challenge"]["target_artifact_id"] not in active_targets:
                    turn["resolved"] = True
                    
        high_severity_challenges = [c for c in evaluation.challenges if c.severity > 0.7]
        
        if high_severity_challenges and not evaluation.satisfied:
            for challenge in high_severity_challenges:
                new_state_dict["debate_log"].append(
                    DebateTurn(challenge=challenge, response="", resolved=False).model_dump()
                )
            new_state_dict["current_phase"] = "debate"
            new_state_dict["debate_rounds"] = state.debate_rounds + 1
        else:
            new_state_dict["current_phase"] = "fact_check"
            
        return ResearchState(**new_state_dict)

class DebateNode(BaseAgent):
    async def execute(self, state: ResearchState) -> ResearchState:
        new_state_dict = state.model_dump()
        unresolved_turns = [t for t in state.debate_log if not t.resolved and t.response == ""]
        
        for turn in unresolved_turns:
            prompt = (
                "You are the original researcher. A critic has challenged your artifact. "
                "Defend your claim or acknowledge the flaw."
            )
            messages = [
                SystemMessage(content=prompt),
                HumanMessage(content=f"Challenge: {turn.challenge.reasoning}\nTarget Artifact ID: {turn.challenge.target_artifact_id}")
            ]
            
            response = await self.llm.astructured_generate(messages, DebateResponse)
            
            for t in new_state_dict["debate_log"]:
                if t["challenge"]["target_artifact_id"] == turn.challenge.target_artifact_id and t["response"] == "":
                    t["response"] = response.response
                    # Debater cannot resolve their own challenge, only critic can
        
        return ResearchState(**new_state_dict)
