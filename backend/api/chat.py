import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from backend.services.retriever import Retriever
from backend.services.llm_service import LLMServiceError
from rag_chatbot import answer_question


router = APIRouter()
logger = logging.getLogger(__name__)

# Reuse our existing retrieval engine.
retriever = Retriever()


# Incoming request structure
class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    session_id: str | None = None


# Outgoing response structure
class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    status: str


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        result = answer_question(
            question=request.question,
            retriever=retriever
        )

        logger.info("Chat question processed")

        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "status": "success"
        }

    except LLMServiceError:
        logger.exception("Local LLM failed")

        raise HTTPException(
            status_code=503,
            detail="The language model is unavailable."
        )

    except Exception:
        logger.exception("Chat processing failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process the question."
        )
