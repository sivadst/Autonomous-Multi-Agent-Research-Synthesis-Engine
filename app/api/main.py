from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.api.routes import router
from app.tools.vector_store import QdrantStore

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Setup Qdrant on startup
    print("Starting up, initializing Qdrant collection if needed...")
    try:
        store = QdrantStore()
        await store.initialize_collection()
    except Exception as e:
        print(f"Failed to initialize Qdrant during startup: {e}")
    yield
    print("Shutting down...")

app = FastAPI(
    title="Autonomous Multi-Agent Research & Synthesis Engine",
    lifespan=lifespan
)

app.include_router(router)

@app.get("/health")
async def health_check():
    return {"status": "ok"}
