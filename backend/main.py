
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import database
from rag_engine import build_legal_rag_from_env

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
LOCAL_EMBEDDING_MODEL = os.getenv(
    "LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting NyayaRakshak backend...")
    app.state.rag_engine = build_legal_rag_from_env(
        base_dir=os.path.dirname(os.path.abspath(__file__))
    )
    logger.info("NyayaRakshak RAG engine is ready.")
    yield
    logger.info("Shutting down NyayaRakshak backend.")
    app.state.rag_engine = None


app = FastAPI(
    title="NyayaRakshak Legal RAG API",
    description=(
        "Legal AI Assistant powered by LlamaIndex, ChromaDB, "
        "BNS 2023 and Supreme Court judgments."
    ),
    version="2.4.0",
    lifespan=lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ALLOW_ORIGINS", "http://localhost:3000,http://localhost:5173"
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_rag_engine(request: Request):
    engine = getattr(request.app.state, "rag_engine", None)
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Legal AI engine is not ready. Please try again shortly.",
        )
    return engine


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    session_id: str
    message: str
    history: List[ChatMessage] = Field(default_factory=list)


class CitationItem(BaseModel):
    source: str
    page: Optional[int] = None
    section_number: Optional[str] = None
    law_type: str
    snippet: str
    legal_era: Optional[str] = None
    corpus_year: Optional[str] = None


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    citations: List[CitationItem] = Field(default_factory=list)
    indexed_count: int = 0


class ReindexRequest(BaseModel):
    cases_count: Optional[int] = None


class TitleUpdateRequest(BaseModel):
    title: str


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


@app.post("/auth/register")
def register(req: RegisterRequest) -> Dict[str, Any]:
    if not req.name.strip() or not req.email.strip() or not req.password:
        raise HTTPException(status_code=400, detail="All fields are required.")

    if len(req.password) < 6:
        raise HTTPException(
            status_code=400,
            detail="Password must be at least 6 characters.",
        )

    try:
        user = database.register_user(req.name, req.email, req.password)
        return {"success": True, "user": user}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/auth/login")
def login(req: LoginRequest) -> Dict[str, Any]:
    if not req.email.strip() or not req.password:
        raise HTTPException(
            status_code=400,
            detail="Email and password are required.",
        )

    user = database.login_user(req.email, req.password)

    if not user:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password.",
        )

    return {"success": True, "user": user}


@app.get("/health")
def health(request: Request) -> Dict[str, Any]:
    engine = get_rag_engine(request)

    return {
        "status": "healthy",
        "service": "NyayaRakshak Legal RAG Backend",
        "llm_model": OPENROUTER_MODEL,
        "embedding_model": LOCAL_EMBEDDING_MODEL,
        "chroma_stats": engine.get_stats(),
    }


@app.get("/indexing-status")
def indexing_status(request: Request) -> Dict[str, Any]:
    return get_rag_engine(request).get_stats()


@app.post("/reindex")
def reindex(
    request: Request,
    req: Optional[ReindexRequest] = None,
) -> Dict[str, Any]:
    if not OPENROUTER_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Missing OPENROUTER_API_KEY in backend/.env",
        )

    engine = get_rag_engine(request)
    cases_to_index = req.cases_count if req else None

    if cases_to_index is not None and cases_to_index < 0:
        raise HTTPException(
            status_code=400,
            detail="cases_count cannot be negative.",
        )

    try:
        count = engine.rebuild(cases_count=cases_to_index)

        return {
            "status": "reindexed",
            "indexed_chunks": count,
            "message": f"Successfully indexed {count} chunks.",
        }

    except Exception:
        logger.exception("Reindexing failed.")

        raise HTTPException(
            status_code=500,
            detail="Reindexing failed. Check the backend logs.",
        )


@app.get("/sessions")
def get_sessions() -> List[Dict[str, Any]]:
    return database.get_all_sessions()


@app.get("/sessions/{session_id}/messages")
def get_session_messages(session_id: str) -> List[Dict[str, Any]]:
    return database.get_session_messages(session_id)


@app.post("/new-chat")
def new_chat() -> Dict[str, Any]:
    session = database.create_session()

    return {
        "session_id": session["id"],
        "title": session["title"],
        "created_at": session["created_at"],
    }


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> Dict[str, Any]:
    deleted = database.delete_session(session_id)

    return {
        "deleted": deleted,
        "session_id": session_id,
    }


@app.put("/sessions/{session_id}")
def rename_session(
    session_id: str,
    body: TitleUpdateRequest,
) -> Dict[str, Any]:
    title = body.title.strip()

    if not title:
        raise HTTPException(
            status_code=400,
            detail="Title cannot be empty.",
        )

    updated = database.update_session_title(session_id, title)

    return {
        "updated": updated,
        "session_id": session_id,
        "title": title,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    if not OPENROUTER_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Missing OPENROUTER_API_KEY in backend/.env.",
        )

    user_query = req.message.strip()

    if not user_query:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty.",
        )

    engine = get_rag_engine(request)

    try:
        database.save_message(
            session_id=req.session_id,
            role="user",
            content=user_query,
        )

    except Exception:
        logger.exception("Could not save user message.")

        raise HTTPException(
            status_code=400,
            detail="Could not save message to this chat session.",
        )

    if req.history:
        history = [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in req.history[-8:]
        ]

    else:
        db_messages = database.get_session_messages(req.session_id)

        history = [
            {
                "role": message["role"],
                "content": message["content"],
            }
            for message in db_messages[:-1][-8:]
        ]

    try:
        result = await engine.ask(
            user_query,
            history=history,
        )

    except Exception as exc:
        error_text = str(exc).casefold()
        provider_status = getattr(exc, "status_code", None)

        logger.exception("Legal RAG query failed.")

        if (
            provider_status == 402
            or "insufficient" in error_text
            or "more credits" in error_text
            or "openrouter_credits" in error_text
        ):
            raise HTTPException(
                status_code=402,
                detail=(
                    "Your OpenRouter account does not have enough credits "
                    "to generate this response. Add credits or select a "
                    "lower-cost model."
                ),
            )

        raise HTTPException(
            status_code=503,
            detail=(
                "The legal AI service is temporarily unavailable. "
                "Please try again."
            ),
        )

    reply = result.get(
        "reply",
        "I could not generate a response. Please try again.",
    )

    citations = [
        CitationItem(
            source=item.get("source", "Legal Corpus"),
            page=(
                int(item["page"])
                if item.get("page") is not None
                else None
            ),
            section_number=item.get("section_number"),
            law_type=item.get("law_type", "Legal Provision"),
            snippet=item.get("snippet", ""),
            legal_era=item.get("legal_era"),
            corpus_year=item.get("corpus_year"),
        )
        for item in result.get("citations", [])
    ]

    try:
        database.save_message(
            session_id=req.session_id,
            role="assistant",
            content=reply,
            citations=[
                citation.model_dump()
                for citation in citations
            ],
        )

    except Exception:
        logger.exception("Could not persist assistant response.")

    return ChatResponse(
        session_id=req.session_id,
        reply=reply,
        citations=citations,
        indexed_count=result.get("indexed_count", 0),
    )
