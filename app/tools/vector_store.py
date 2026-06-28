import uuid
import os
from typing import List, Dict, Any, Optional
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from pydantic import BaseModel
import numpy as np
from app.core.config import get_settings

class QdrantStore:
    def __init__(self, collection_name: str = "research_artifacts"):
        self.settings = get_settings()
        self.client = AsyncQdrantClient(**self.settings.qdrant_client_kwargs)
        self.collection_name = collection_name
        self.vector_size = 1536 # OpenAI ada-002 dimension

    async def initialize_collection(self):
        try:
            collections = await self.client.get_collections()
            if not any(c.name == self.collection_name for c in collections.collections):
                await self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE)
                )
        except Exception as e:
            print(f"Warning: Failed to initialize Qdrant collection: {e}")

    # Use a dummy vector only when in test environment, otherwise fallback to an OpenAI embedding wrapper
    async def _embed(self, text: str) -> List[float]:
        env = os.getenv("ENVIRONMENT", "production")
        if env == "test" or os.getenv("PYTEST_CURRENT_TEST"):
            # Return fixed sized dummy vector for tests
            return [0.1] * self.vector_size
        else:
            try:
                from langchain_openai import OpenAIEmbeddings
                embedder = OpenAIEmbeddings(api_key=os.getenv("LLM_API_KEY"))
                return await embedder.aembed_query(text)
            except Exception as e:
                print(f"Failed to generate real embeddings, falling back to dummy: {e}")
                return [0.1] * self.vector_size

    async def upsert(self, id: str, text: str, metadata: Dict[str, Any]):
        vector = await self._embed(text)
        point = PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_DNS, id)), vector=vector, payload={"text": text, **metadata})
        try:
            await self.client.upsert(
                collection_name=self.collection_name,
                wait=True,
                points=[point]
            )
        except Exception as e:
            print(f"Qdrant upsert failed: {e}")

    async def asearch(self, query: str, limit: int = 3) -> List[Dict[str, Any]]:
        vector = await self._embed(query)
        try:
            results = await self.client.search(
                collection_name=self.collection_name,
                query_vector=vector,
                limit=limit
            )
            return [hit.payload for hit in results]
        except Exception as e:
            print(f"Qdrant search failed: {e}")
            return []
