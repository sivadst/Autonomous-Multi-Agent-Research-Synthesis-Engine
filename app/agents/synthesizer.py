from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from app.agents.base import BaseAgent
from app.core.state import ResearchState
from langchain_core.messages import SystemMessage, HumanMessage
import json
import jinja2
import os

class SynthesizedReport(BaseModel):
    executive_summary: str
    key_findings: List[str]
    detailed_analysis: str
    limitations: str
    references: List[str]
    provenance_graph: Dict[str, List[str]] = Field(description="Adjacency list mapping claims/paragraphs to artifact IDs")

class SynthesizerNode(BaseAgent):
    async def execute(self, state: ResearchState) -> ResearchState:
        prompt = (
            "You are a technical writer. Given verified artifacts and debate history, write a publication-grade report. "
            "Use academic tone. Every paragraph must cite sources using [artifact_id] format. "
            "Include a 'Limitations' section."
        )
        
        artifacts_json = json.dumps([a.model_dump() for a in state.artifacts if a.confidence_score >= 0.5], indent=2)
        debate_json = json.dumps([d.model_dump() for d in state.debate_log], indent=2)
        
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content=f"Query: {state.query}\n\nArtifacts:\n{artifacts_json}\n\nDebates:\n{debate_json}")
        ]
        
        report_data = await self.llm.astructured_generate(messages, SynthesizedReport)
        
        # Use Jinja2 for report generation
        template_dir = os.path.join(os.path.dirname(__file__), "..", "templates")
        env = jinja2.Environment(loader=jinja2.FileSystemLoader(template_dir))
        
        try:
            template = env.get_template("report.md.j2")
            report_markdown = template.render(
                query=state.query,
                executive_summary=report_data.executive_summary,
                key_findings=report_data.key_findings,
                detailed_analysis=report_data.detailed_analysis,
                limitations=report_data.limitations,
                references=report_data.references
            )
        except Exception as e:
            # Fallback if template doesn't exist
            print(f"Jinja template error: {e}")
            report_markdown = f"# Research Report: {state.query}\n\n## Executive Summary\n{report_data.executive_summary}"
        
        new_state_dict = state.model_dump()
        new_state_dict["final_report"] = report_markdown
        new_state_dict["provenance_graph"] = report_data.provenance_graph
        new_state_dict["current_phase"] = "complete"
        
        return ResearchState(**new_state_dict)
