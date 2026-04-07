from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from sqlalchemy.orm import Session

from agent_app.config import settings
from agent_app.guardrails import out_of_scope_response
from agent_app.llm.rule_provider import RuleBasedProvider
from agent_app.repository import DataRepository
from agent_app.toolkit import build_tool_executor


class ChatService:
    def __init__(self) -> None:
        self.memory: dict[str, deque[dict[str, str]]] = defaultdict(
            lambda: deque(maxlen=settings.session_memory_turns * 2)
        )
        self.session_query_counts: dict[str, int] = defaultdict(int)

    def _get_provider(self):
        if settings.openai_api_key:
            from agent_app.llm.openai_provider import OpenAIResponsesProvider

            return OpenAIResponsesProvider()
        if settings.allow_rule_based_fallback:
            return RuleBasedProvider()
        raise RuntimeError("No hay proveedor LLM disponible. Configura OPENAI_API_KEY.")

    def query(self, db: Session, session_id: str, message: str) -> dict[str, Any]:
        if settings.budget_guardrails_enabled:
            if len(message.strip()) > settings.max_user_message_chars:
                return {
                    "answer": (
                        f"{settings.budget_notice} "
                        f"Reduce tu consulta a menos de {settings.max_user_message_chars} caracteres y enfócala en una sola pregunta."
                    ),
                    "filters_applied": [],
                    "tool_calls": [],
                    "summary_metrics": {},
                    "table_preview": [],
                    "export_token": None,
                }

            self.session_query_counts[session_id] += 1
            if self.session_query_counts[session_id] > settings.session_query_limit:
                return {
                    "answer": (
                        f"{settings.budget_notice} "
                        f"Esta sesion alcanzo el limite de {settings.session_query_limit} consultas. "
                        "Abre una nueva session_id o reinicia la demo para seguir probando."
                    ),
                    "filters_applied": [],
                    "tool_calls": [],
                    "summary_metrics": {
                        "session_query_limit": settings.session_query_limit,
                        "session_queries_used": self.session_query_counts[session_id],
                    },
                    "table_preview": [],
                    "export_token": None,
                }

        blocked_response = out_of_scope_response(message)
        if blocked_response is not None:
            self.memory[session_id].append({"role": "user", "content": message})
            self.memory[session_id].append({"role": "assistant", "content": str(blocked_response["answer"])})
            return blocked_response

        provider = self._get_provider()
        repository = DataRepository(db)
        execute_tool = build_tool_executor(repository)
        history = list(self.memory[session_id])
        result = provider.run(message=message, history=history, execute_tool=execute_tool)
        self.memory[session_id].append({"role": "user", "content": message})
        self.memory[session_id].append({"role": "assistant", "content": result["answer"]})
        return result
