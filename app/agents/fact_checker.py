import asyncio
from app.agents.base import BaseAgent
from app.core.state import ResearchState, VerificationResult
from app.tools.verifier import QuoteVerifier
import re

class FactCheckerNode(BaseAgent):
    def __init__(self):
        super().__init__()
        self.verifier = QuoteVerifier()

    async def execute(self, state: ResearchState) -> ResearchState:
        new_state_dict = state.model_dump()
        
        verification_tasks = []
        for artifact in state.artifacts:
            verification_tasks.append(self._verify_artifact(artifact))
            
        results = await asyncio.gather(*verification_tasks)
        
        # If any artifact is false, confidence is effectively dropped. 
        # For simplicity in state mutation, we update the confidence score of false artifacts.
        for artifact, result in zip(new_state_dict["artifacts"], results):
            if result.status == "false":
                artifact["confidence_score"] = 0.0 # Will trigger human gate
                
        new_state_dict["current_phase"] = "synthesize"
        return ResearchState(**new_state_dict)

    async def _verify_artifact(self, artifact) -> VerificationResult:
        # Extract quote from content. Format was: Claim... (Quote: "...")
        match = re.search(r'\(Quote:\s*"(.*?)"\)', artifact.content)
        quote = match.group(1) if match else artifact.content
        
        if not artifact.source_url.startswith("http"):
             return VerificationResult(
                artifact_id=artifact.artifact_id,
                verified=False,
                status="unverified",
                notes="Invalid URL"
            )

        try:
            is_verified = await self.verifier.averify_quote(quote, artifact.source_url)
            return VerificationResult(
                artifact_id=artifact.artifact_id,
                verified=is_verified,
                status="verified" if is_verified else "false",
                notes=None
            )
        except Exception as e:
            return VerificationResult(
                artifact_id=artifact.artifact_id,
                verified=False,
                status="unverified",
                notes=str(e)
            )
