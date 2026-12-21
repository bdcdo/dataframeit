"""Auxiliares dos testes de busca: configurações, agente falso, avisos e execução."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pandas as pd

from dataframeit import dataframeit
from dataframeit.core import _warn_search_rate_limit
from dataframeit.llm import LLMConfig, SearchConfig, SearchGroupConfig

if TYPE_CHECKING:
    from pydantic import BaseModel


def config_de_teste(
    *,
    model: str = "m",
    provider: str = "p",
    api_key: str | None = None,
    max_retries: int = 1,
    search_config: SearchConfig | None = None,
    **kwargs: Any,
) -> LLMConfig:
    """Monta um `LLMConfig` sem esperas para testes com modelo ou agente falsos."""
    return LLMConfig(
        model=model,
        provider=provider,
        api_key=api_key,
        max_retries=max_retries,
        base_delay=0.0,
        max_delay=0.0,
        rate_limit_delay=0.0,
        search_config=search_config,
        **kwargs,
    )


def config_de_busca(
    *,
    model: str = "m",
    provider: str = "p",
    search_provider: str = "tavily",
    groups: dict[str, SearchGroupConfig] | dict[str, list[str]] | None = None,
    **busca: Any,
) -> LLMConfig:
    """Monta um `LLMConfig` com `SearchConfig(enabled=True, ...)` sem esperas.

    Em `groups`, valores `list[str]` viram `SearchGroupConfig(fields=...)`.
    """
    grupos_normalizados: dict[str, SearchGroupConfig] | None = None
    if groups is not None:
        grupos_normalizados = {
            nome: SearchGroupConfig(fields=valor) if isinstance(valor, list) else valor
            for nome, valor in groups.items()
        }
    return config_de_teste(
        model=model,
        provider=provider,
        search_config=SearchConfig(
            enabled=True,
            provider=search_provider,
            groups=grupos_normalizados,
            **busca,
        ),
    )


def resposta_do_agente(
    dados: dict[str, Any],
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    search_credits: int = 0,
    search_count: int = 0,
    **extra: int,
) -> dict[str, Any]:
    """Resposta padrão de um `call_agent` falso, com o dicionário de `usage`."""
    uso = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "search_credits": search_credits,
        "search_count": search_count,
        **extra,
    }
    return {"data": dados, "usage": uso}


def aviso_de_busca(**kwargs: Any) -> str | None:
    """Mensagem do aviso de rate limit da busca, ou None quando ele não sai."""
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        _warn_search_rate_limit(**kwargs)
    return str(avisos[0].message) if avisos else None


def executar_com_busca(
    questions: type[BaseModel],
    *,
    sem_chamadas: bool = False,
    **opcoes: Any,
) -> MagicMock:
    """Roda `dataframeit` com `call_agent` e `call_langchain` mockados e devolve o mock de `call_agent`.

    Com `sem_chamadas=True`, `use_search` segue o padrão da API (`False`), e no
    `finally` o auxiliar confere que nenhum dos dois foi chamado. Sem ele,
    `use_search` entra como `True` por padrão.
    """
    opcoes.setdefault("use_search", not sem_chamadas)
    with (
        patch("dataframeit.agent.call_agent") as call_agent,
        patch("dataframeit.core.call_langchain") as call_langchain,
    ):
        call_agent.return_value = {"data": dict.fromkeys(questions.model_fields, "x"), "usage": {}}
        try:
            dataframeit(
                pd.DataFrame({"texto": ["a"]}),
                questions=questions,
                prompt="{texto}",
                track_tokens=False,
                **opcoes,
            )
        finally:
            if sem_chamadas:
                call_agent.assert_not_called()
                call_langchain.assert_not_called()
    return call_agent
