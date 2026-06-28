import os
from typing import Literal, Optional
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    qdrant_location: str = Field(default="localhost:6333", alias="QDRANT_LOCATION")
    qdrant_in_memory: bool = Field(default=False, alias="QDRANT_IN_MEMORY")
    redis_url: Optional[str] = Field(default=None, alias="REDIS_URL")

    @property
    def qdrant_client_kwargs(self) -> dict:
        if self.qdrant_in_memory or os.getenv("PYTEST_CURRENT_TEST"):
            return {"location": ":memory:"}  # In-memory mode
        return {"url": f"http://{self.qdrant_location}"}

class LLMConfig(BaseSettings):
    provider: Literal["openai", "anthropic"] = Field(..., alias="LLM_PROVIDER")
    model: str = Field(..., alias="LLM_MODEL")  # e.g., gpt-4o or claude-3-5-sonnet-20241022
    api_key: SecretStr = Field(..., alias="LLM_API_KEY")

    @model_validator(mode="after")
    def validate_provider_model(self):
        valid_models = {
            "openai": ["gpt-4o", "gpt-4o-mini"],
            "anthropic": ["claude-3-5-sonnet-20241022", "claude-3-opus-20240229"]
        }
        if self.model not in valid_models.get(self.provider, []):
            raise ValueError(f"Model {self.model} not valid for provider {self.provider}")
        return self

class SearchConfig(BaseSettings):
    tavily_api_key: Optional[SecretStr] = Field(default=None, alias="TAVILY_API_KEY")
    serper_api_key: Optional[SecretStr] = Field(default=None, alias="SERPER_API_KEY")

    @model_validator(mode="after")
    def validate_search_provider(self):
        env = os.getenv("ENVIRONMENT", "production")
        if env == "test":
            return self  # Tests will inject MockSearchTool
        if not self.tavily_api_key and not self.serper_api_key:
            raise ValueError("At least one search API key (TAVILY_API_KEY or SERPER_API_KEY) must be set")
        return self

def get_settings() -> Settings:
    return Settings()

def get_llm_config() -> LLMConfig:
    return LLMConfig()

def get_search_config() -> SearchConfig:
    return SearchConfig()
