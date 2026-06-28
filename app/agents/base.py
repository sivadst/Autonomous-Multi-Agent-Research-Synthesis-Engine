import time
import json
import logging
import uuid
from typing import Any
from opentelemetry import trace
from app.core.llm import get_llm_provider
from app.core.state import ResearchState

tracer = trace.get_tracer(__name__)
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class BaseAgent:
    def __init__(self):
        self.llm = get_llm_provider()
        self.name = self.__class__.__name__

    def _log_telemetry(self, run_id: str, latency_ms: int, input_tokens: int, output_tokens: int):
        log_entry = {
            "run_id": run_id,
            "agent": self.name,
            "latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens
        }
        logger.info(json.dumps(log_entry))

    async def __call__(self, state: ResearchState) -> ResearchState:
        with tracer.start_as_current_span(self.name) as span:
            start_time = time.time()
            span.set_attribute("agent.name", self.name)
            
            try:
                new_state = await self.execute(state)
                # Attempt to get real token usage if accessible via the provider, otherwise default 0
                latency = int((time.time() - start_time) * 1000)
                # Just mock run_id generation for telemetry context per node execution for now
                exec_run_id = str(uuid.uuid4())
                self._log_telemetry(exec_run_id, latency, 0, 0) # Hard to get generic tokens from Langchain unified interface easily here without callbacks, so kept as 0
                return new_state
            except Exception as e:
                span.record_exception(e)
                span.set_status(trace.StatusCode.ERROR)
                raise e

    async def execute(self, state: ResearchState) -> ResearchState:
        raise NotImplementedError
