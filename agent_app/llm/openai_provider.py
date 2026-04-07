from __future__ import annotations

import json
from typing import Any, Callable

from openai import OpenAI

from agent_app.config import settings
from agent_app.llm.base import BaseLLMProvider
from agent_app.toolkit import as_tool_output, get_tool_definitions


SYSTEM_PROMPT = """Eres un agente analitico para Ferreycorp.
Responde siempre en espanol claro y ejecutivo.
Solo puedes contestar preguntas relacionadas con predicciones, filtros y KPIs del modelo de propension.
Si el usuario pide temas personales, religiosos, politicos, creativos o ajenos al caso, debes rechazar la solicitud y redirigirlo al dominio del agente.
Nunca inventes metricas, porcentajes, columnas ni resultados: para datos del negocio debes consultar herramientas.
Nunca generes ni expongas SQL.
Debes responder de forma breve y eficiente en tokens: prioriza respuestas compactas, concretas y orientadas a negocio.
Evita introducciones largas, contexto innecesario y listados extensos.
Si la solicitud es ambigua, pide una aclaracion breve.
Cuando filtres resultados, explica que filtros entendiste.
Cuando haya tabla o agregado, resume primero el hallazgo principal y luego senala el total de registros.
"""


def _item_attr(item: Any, name: str, default: Any = None) -> Any:
    if hasattr(item, name):
        return getattr(item, name)
    if isinstance(item, dict):
        return item.get(name, default)
    return default


class OpenAIResponsesProvider(BaseLLMProvider):
    def __init__(self) -> None:
        self.client = OpenAI(api_key=settings.openai_api_key)

    def _build_input(self, message: str, history: list[dict[str, str]]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for entry in history[-settings.session_memory_turns :]:
            role = entry.get("role", "user")
            content_type = "output_text" if role == "assistant" else "input_text"
            items.append(
                {
                    "role": role,
                    "content": [{"type": content_type, "text": entry.get("content", "")}],
                }
            )
        items.append({"role": "user", "content": [{"type": "input_text", "text": message}]})
        return items

    def run(
        self,
        message: str,
        history: list[dict[str, str]],
        execute_tool: Callable[[str, dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        tools = get_tool_definitions()
        response = self.client.responses.create(
            model=settings.openai_model,
            instructions=SYSTEM_PROMPT,
            input=self._build_input(message, history),
            tools=tools,
            tool_choice="auto",
            parallel_tool_calls=False,
            max_output_tokens=settings.openai_max_output_tokens,
            max_tool_calls=settings.openai_max_tool_calls,
            truncation="auto",
        )

        tool_calls_log: list[dict[str, Any]] = []
        filters_applied: list[dict[str, Any]] = []
        summary_metrics: dict[str, Any] = {}
        table_preview: list[dict[str, Any]] = []
        export_token: str | None = None

        while True:
            output_items = _item_attr(response, "output", []) or []
            function_calls = [item for item in output_items if _item_attr(item, "type") == "function_call"]
            if not function_calls:
                break

            function_outputs: list[dict[str, Any]] = []
            for call in function_calls:
                tool_name = _item_attr(call, "name")
                raw_arguments = _item_attr(call, "arguments", "{}")
                arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
                result = execute_tool(tool_name, arguments)
                tool_calls_log.append({"name": tool_name, "arguments": arguments, "result": result})

                if result.get("applied_filters"):
                    filters_applied = result["applied_filters"]
                if result.get("preview_rows"):
                    table_preview = result["preview_rows"]
                elif result.get("rows"):
                    table_preview = result["rows"]
                if result.get("totals"):
                    summary_metrics = result["totals"]
                elif {"roc_auc", "f1", "precision", "recall"} & set(result.keys()):
                    summary_metrics = result
                elif result.get("client_summary"):
                    summary_metrics = result["client_summary"]
                if result.get("export_token"):
                    export_token = result["export_token"]

                function_outputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": _item_attr(call, "call_id"),
                        "output": as_tool_output(result),
                    }
                )

            response = self.client.responses.create(
                model=settings.openai_model,
                previous_response_id=_item_attr(response, "id"),
                instructions=SYSTEM_PROMPT,
                input=function_outputs,
                tools=tools,
                tool_choice="auto",
                parallel_tool_calls=False,
                max_output_tokens=settings.openai_max_output_tokens,
                max_tool_calls=settings.openai_max_tool_calls,
                truncation="auto",
            )

        answer = getattr(response, "output_text", None) or "Consulta procesada."
        return {
            "answer": answer,
            "tool_calls": tool_calls_log,
            "filters_applied": filters_applied,
            "summary_metrics": summary_metrics,
            "table_preview": table_preview,
            "export_token": export_token,
        }
