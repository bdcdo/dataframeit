"""Auxiliares comuns dos testes de execução, retomada e erros."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pandas as pd
from typing_extensions import override

from dataframeit import dataframeit

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pydantic import BaseModel


class ErroIlegivel(Exception):
    """Erro cujo texto não pode ser montado, como o de um SDK com __str__ quebrado."""

    @override
    def __str__(self) -> str:
        msg = "sem texto"
        raise RuntimeError(msg)


class CaminhoProprio:
    """`os.PathLike` que não é `pathlib.Path`."""

    def __init__(self, caminho: object) -> None:
        self.caminho = str(caminho)

    def __fspath__(self) -> str:
        return self.caminho


def falha_sempre(erro: BaseException) -> tuple[list[int], Callable[[], Any]]:
    """Devolve o contador de chamadas e uma função que sempre levanta `erro`."""
    chamadas: list[int] = []

    def func() -> Any:
        chamadas.append(1)
        raise erro

    return chamadas, func


def llm_que_esgota(
    limite: int,
    erro: BaseException | None = None,
    prefixo: str = "v",
) -> tuple[list[int], Callable[..., dict[str, Any]]]:
    """LLM falso que responde `prefixo` numerado e levanta `erro` (ou SystemExit) após `limite`."""
    chamadas: list[int] = []

    def llm(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        chamadas.append(1)
        if len(chamadas) > limite:
            raise (SystemExit() if erro is None else erro)
        return {
            "data": {"campo1": f"{prefixo}{len(chamadas)}"},
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }

    return chamadas, llm


def roda_com_llm(
    df: Any,
    llm: Callable[..., Any],
    modelo: type[BaseModel],
    *,
    prompt: str = "{texto}",
    copiar: bool = False,
    **kwargs: Any,
) -> Any:
    """Executa `dataframeit` com `call_langchain` substituído por `llm`."""
    entrada = (df.clone() if hasattr(df, "clone") else df.copy()) if copiar else df
    with patch("dataframeit.core.call_langchain", side_effect=llm):
        return dataframeit(entrada, questions=modelo, prompt=prompt, **kwargs)


def executa_com_chat(
    modelo: type[BaseModel],
    resposta: Any,
    chat_cls: type[Any],
    textos: Sequence[str] = ("a",),
) -> tuple[Any, Any]:
    """Executa `dataframeit` com `chat_model` substituído por `chat_cls(modelo, resposta)`."""
    chat = chat_cls(modelo, resposta)
    with patch("dataframeit.llm.chat_model", return_value=chat):
        saida = dataframeit(
            pd.DataFrame({"texto": list(textos)}),
            questions=modelo,
            prompt="{texto}",
            provider="openai",
            track_tokens=False,
        )
    return chat, saida
