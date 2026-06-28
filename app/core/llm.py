import abc
from typing import Any, Dict, List, TypeVar, Type, Optional
from pydantic import BaseModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from app.core.config import get_llm_config

T = TypeVar("T", bound=BaseModel)

class LLMProvider(abc.ABC):
    @abc.abstractmethod
    async def agenerate(self, messages: List[BaseMessage]) -> BaseMessage:
        pass

    @abc.abstractmethod
    async def astructured_generate(self, messages: List[BaseMessage], schema: Type[T]) -> T:
        pass

class OpenAIProvider(LLMProvider):
    def __init__(self):
        config = get_llm_config()
        self.llm = ChatOpenAI(
            model=config.model,
            api_key=config.api_key.get_secret_value(),
            temperature=0,
            max_retries=3
        )

    async def agenerate(self, messages: List[BaseMessage]) -> BaseMessage:
        return await self.llm.ainvoke(messages)

    async def astructured_generate(self, messages: List[BaseMessage], schema: Type[T]) -> T:
        llm_with_tools = self.llm.with_structured_output(schema)
        return await llm_with_tools.ainvoke(messages)

class AnthropicProvider(LLMProvider):
    def __init__(self):
        config = get_llm_config()
        self.llm = ChatAnthropic(
            model_name=config.model,
            anthropic_api_key=config.api_key.get_secret_value(),
            temperature=0,
            max_retries=3
        )

    async def agenerate(self, messages: List[BaseMessage]) -> BaseMessage:
        return await self.llm.ainvoke(messages)

    async def astructured_generate(self, messages: List[BaseMessage], schema: Type[T]) -> T:
        llm_with_tools = self.llm.with_structured_output(schema)
        return await llm_with_tools.ainvoke(messages)

def get_llm_provider() -> LLMProvider:
    config = get_llm_config()
    if config.provider == "openai":
        return OpenAIProvider()
    elif config.provider == "anthropic":
        return AnthropicProvider()
    else:
        raise ValueError(f"Unknown provider: {config.provider}")
