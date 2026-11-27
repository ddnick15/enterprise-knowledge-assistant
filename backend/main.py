import logging
from fastapi import FastAPI
from backend.api.chat import router as chat_router
from backend.api.docs import router as document_router

# from fastapi import FastAPI
# app = FastAPI()

# @app.get("/")
# def read_root():
#     return {"Hello": "World"}

# @app.get("/items/{item_id}")
# def read_item(item_id: int, q: str | None = None):
#     return {"item_id": item_id, "q": q}


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

app = FastAPI(
    title="Enterprise Knowledge Assistant",
    description="RAG-Based AI Application",
    version="1.0.0"
)

app.include_router(chat_router)
app.include_router(document_router)


@app.get("/")
def home():
    return {
        "message": "Enterprise Knowledge Assistant API",
        "status": "running"
    }




