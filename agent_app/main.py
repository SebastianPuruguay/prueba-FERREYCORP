from __future__ import annotations

from pathlib import Path

from openai import OpenAIError
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from agent_app.config import settings
from agent_app.database import get_db
from agent_app.loader import load_agent_data
from agent_app.repository import DataRepository
from agent_app.schemas import (
    AuthTokenPayload,
    ChatQueryRequest,
    ChatQueryResponse,
    DemoLoginRequest,
    DemoLoginResponse,
    PublicSuggestion,
)
from agent_app.security import get_current_user, issue_demo_token, require_admin
from agent_app.services.chat_service import ChatService


APP_VERSION = "1.0.0"
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title=settings.app_name, version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "https://ferreyiapuruguay.netlify.app",
        "null",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

chat_service = ChatService()

SUGGESTIONS = [
    PublicSuggestion(label="Top 30%", prompt="¿Qué porcentaje de compras captura el top 30%?"),
    PublicSuggestion(label="Alta + Promo 5", prompt="Muéstrame clientes con alta propensión y promo de marca 5."),
    PublicSuggestion(label="Score y Edad", prompt="Filtra visitas con probabilidad mayor a 0.7 y edad entre 30 y 45."),
    PublicSuggestion(label="Mejor Segmento", prompt="¿Qué segmento tiene mayor conversión?"),
    PublicSuggestion(label="Top Clientes", prompt="Dame los 20 clientes con mayor probabilidad media de compra."),
    PublicSuggestion(label="Exportar", prompt="Exporta los clientes Media-Alta con promo marca 5 activa."),
]


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "app": settings.app_name, "env": settings.app_env}


@app.get("/api/version")
def version() -> dict[str, str]:
    provider = "openai" if settings.openai_api_key else "rule-based"
    return {
        "app_name": settings.app_name,
        "app_version": APP_VERSION,
        "model_version": settings.model_version,
        "llm_provider": provider,
        "openai_model": settings.openai_model,
        "budget_guardrails_enabled": str(settings.budget_guardrails_enabled).lower(),
        "session_query_limit": str(settings.session_query_limit),
        "max_user_message_chars": str(settings.max_user_message_chars),
        "budget_notice": settings.budget_notice,
        "demo_access_enabled": str(settings.demo_access_enabled).lower(),
        "export_storage_mode": settings.export_storage_mode,
        "scored_data_uri": settings.scored_data_uri or "local",
    }


@app.post("/api/demo/login", response_model=DemoLoginResponse)
def demo_login(request: DemoLoginRequest):
    token, user_id = issue_demo_token(request.access_code, request.user_name)
    return DemoLoginResponse(
        token=token,
        role=settings.demo_access_role,  # type: ignore[arg-type]
        user_id=user_id,
        auth_mode=settings.auth_mode,
    )


@app.get("/api/chat/suggestions", response_model=list[PublicSuggestion])
def get_suggestions(current_user: AuthTokenPayload = Depends(get_current_user)):
    return SUGGESTIONS


@app.get("/api/metrics/summary")
def metrics_summary(
    current_user: AuthTokenPayload = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    repository = DataRepository(db)
    metrics = repository.get_model_metrics()
    if not metrics.get("found"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No hay metricas cargadas.")
    return metrics


@app.post("/api/chat/query", response_model=ChatQueryResponse)
def chat_query(
    request: ChatQueryRequest,
    current_user: AuthTokenPayload = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if current_user.role != "admin":
        if request.role != current_user.role or request.user_id != current_user.sub:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="El usuario autenticado no coincide con el request.",
            )

    try:
        result = chat_service.query(db=db, session_id=request.session_id, message=request.message)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except OpenAIError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Error al consultar OpenAI: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error interno del agente: {exc}",
        ) from exc

    return ChatQueryResponse(**result)


@app.post("/api/admin/reload-data")
def reload_data(current_user: AuthTokenPayload = Depends(require_admin)):
    counts = load_agent_data()
    return {"status": "reloaded", "counts": counts}


@app.get("/api/exports/{token}")
def download_export(
    token: str,
    current_user: AuthTokenPayload = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    repository = DataRepository(db)
    try:
        export_payload = repository.resolve_export(token)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Export no encontrado.") from exc
    if not export_payload:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Export no encontrado.")
    payload, filename, content_type = export_payload
    return Response(
        content=payload,
        media_type=content_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
