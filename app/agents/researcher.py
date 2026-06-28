import uuid
import datetime
import asyncio
from pydantic import BaseModel, Field
from typing import List, Optional
from app.agents.base import BaseAgent
from app.core.state import ResearchState, ResearchArtifact
from app.tools.search import TavilySearchTool, ArxivSearchTool, MockSearchTool
from app.tools.vector_store import QdrantStore
from langchain_core.messages import SystemMessage, HumanMessage
import os

class SubQueries(BaseModel):
    queries: List[str] = Field(description="3 to 5 specific sub-questions to research")

class ExtractedClaim(BaseModel):
    content: str
    quote: str
    confidence: float

class ExtractedClaimsList(BaseModel):
    claims: List[ExtractedClaim]

class ResearcherNode(BaseAgent):
    def __init__(self):
        super().__init__()
        env = os.getenv("ENVIRONMENT", "production")
        if env == "test":
            self.tavily = MockSearchTool()
            self.arxiv = MockSearchTool()
        else:
            self.tavily = TavilySearchTool()
            self.arxiv = ArxivSearchTool()
        self.vector_store = QdrantStore()

    async def execute(self, state: ResearchState) -> ResearchState:
        await self.vector_store.initialize_collection()
        
        # 1. Generate Sub-queries
        prompt = (
            "You are a senior research analyst. Given a query, break it down into 3-5 sub-questions. "
            "If human_feedback is present, address the specific concerns raised before generating new sub-questions."
        )
        if state.human_feedback:
            prompt += f"\nHuman Feedback: {state.human_feedback}"
            
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content=f"Query: {state.query}")
        ]
        
        sub_queries = await self.llm.astructured_generate(messages, SubQueries)
        
        # 2. Search for each sub-query concurrently
        search_tasks = []
        for q in sub_queries.queries:
            search_tasks.append(self.tavily.asearch(q, num_results=2))
            search_tasks.append(self.arxiv.asearch(q, num_results=2))
            
        search_results = await asyncio.gather(*search_tasks)
        flat_results = [res for sublist in search_results for res in sublist]
        
        # 3. Extract claims from search results (Rate Limiting applied)
        new_artifacts = []
        semaphore = asyncio.Semaphore(5)
        
        async def extract_claims(result) -> None:
            async with semaphore:
                if not result.raw_content:
                    return
                ex_prompt = (
                    "Extract specific claims from the following text that help answer the query. "
                    "For each claim, provide the exact direct quote as it appears in the text, and a confidence score (0.0 to 1.0)."
                )
                ex_msg = [
                    SystemMessage(content=ex_prompt),
                    HumanMessage(content=f"Query: {state.query}\n\nText: {result.raw_content[:4000]}") # Truncate to avoid context limit
                ]
                try:
                    claims = await self.llm.astructured_generate(ex_msg, ExtractedClaimsList)
                    for claim in claims.claims:
                        artifact_id = str(uuid.uuid4())
                        new_artifacts.append(ResearchArtifact(
                            artifact_id=artifact_id,
                            content=claim.content + f" (Quote: \"{claim.quote}\")",
                            source_url=result.url,
                            source_type="web" if "tavily" in result.url or result.url.startswith("http") else "arxiv",
                            confidence_score=claim.confidence,
                            agent_name=self.name,
                            timestamp=datetime.datetime.utcnow().isoformat()
                        ))
                        # Embed into Qdrant
                        await self.vector_store.upsert(
                            id=artifact_id,
                            text=claim.content,
                            metadata={"source_url": result.url, "artifact_id": artifact_id}
                        )
                except Exception as e:
                    print(f"Extraction failed: {e}")
        
        await asyncio.gather(*(extract_claims(r) for r in flat_results[:5])) # Limit strictly to top 5 results for demo cost

        # We return a NEW state object
        new_state_dict = state.model_dump()
        new_state_dict["artifacts"].extend(new_artifacts)
        new_state_dict["current_phase"] = "critique"
        new_state_dict["human_feedback"] = None # Clear feedback after handling
        
        return ResearchState(**new_state_dict)
