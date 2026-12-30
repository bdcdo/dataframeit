"""Auxiliares comuns dos testes de execução, retomada e erros."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from pydantic import create_model
from typing_extensions import override

from dataframeit import dataframeit

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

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


def responde_com(**campos: Any) -> Callable[..., dict[str, Any]]:
    """LLM falso que responde sempre `campos`; o valor que é função recebe o texto da linha."""

    def llm(texto: str, *_args: object, **_kwargs: object) -> dict[str, Any]:
        return {
            "data": {k: (v(texto) if callable(v) else v) for k, v in campos.items()},
            "usage": None,
        }

    return llm


def executa_com_checkpoint(  # noqa: PLR0913 (as opções que os testes variam)
    entrada: pd.DataFrame,
    ckpt: Path,
    responde: Callable[..., dict[str, Any]],
    *,
    modelo: type[BaseModel],
    workers: int = 1,
    coluna: str = "texto",
    lote: int = 5,
) -> tuple[pd.DataFrame, int]:
    """A saída e o número de chamadas ao LLM simulado."""
    llm = Mock(side_effect=responde)
    # A execução preenche o DataFrame do pandas no lugar, e a retomada parte do original.
    saida = roda_com_llm(
        entrada,
        llm,
        modelo,
        prompt="Extraia",
        copiar=True,
        text_column=coluna,
        batch_size=lote,
        checkpoint_path=ckpt,
        parallel_requests=workers,
        max_retries=1,
    )
    return saida, llm.call_count


def executa_e_retoma(
    ckpt: Path, tipo: Any, *valores: object, linhas: int = 12, lote: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A saída de uma execução direta e a da retomada de outra que caiu na última linha.

    As linhas recebem os `valores` em rodízio, e a retomada só pode chamar o
    LLM pela linha que faltou.
    """
    modelo = create_model("Modelo", c=(tipo, ...))
    entrada = pd.DataFrame({"texto": [f"linha {i}" for i in range(linhas)]})
    caiu = False

    def responde(texto: str, *_args: object, **_kwargs: object) -> dict[str, Any]:
        nonlocal caiu
        numero = int(texto.removeprefix("linha "))
        if numero == linhas - 1 and not caiu:
            caiu = True
            raise KeyboardInterrupt
        return {"data": {"c": valores[numero % len(valores)]}, "usage": None}

    with pytest.raises(KeyboardInterrupt):
        executa_com_checkpoint(entrada, ckpt, responde, modelo=modelo, lote=lote)
    retomada, chamadas = executa_com_checkpoint(entrada, ckpt, responde, modelo=modelo, lote=lote)
    assert chamadas == 1
    outro = ckpt.with_name(f"outro{ckpt.suffix}")
    direta, _ = executa_com_checkpoint(entrada, outro, responde, modelo=modelo, lote=lote)
    return direta, retomada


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
