from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable


class BaseLLMProvider(ABC):
    @abstractmethod
    def run(
        self,
        message: str,
        history: list[dict[str, str]],
        execute_tool: Callable[[str, dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        raise NotImplementedError
