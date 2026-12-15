"""Nenhum texto de exceção gravado ou exibido traz o input_value do ValidationError.

O ValidationError do Pydantic repete em `input_value` os parâmetros recebidos, e
no que vem de um modelo LangChain eles incluem o `api_key`. O texto gravado na
linha (`_error_details`, que vai à saída e ao checkpoint), o aviso e o
`on_row_done` passam por `shown_error_text`, que dá o caminho e a regra de cada
erro.
"""

import ast
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from pydantic import BaseModel, ValidationError, model_validator

import dataframeit as pacote
from dataframeit import dataframeit
from dataframeit.errors import is_rate_limit_error, is_recoverable_error

SEGREDO = "sk-segredo"


class _ClienteSemEndpoint(BaseModel):
    """Como o modelo LangChain que recusa a configuração e repete o api_key."""

    api_key: str

    @model_validator(mode="after")
    def _exige_o_endpoint(self):
        msg = "Must provide the `endpoint` argument"
        raise ValueError(msg)


class Resposta(BaseModel):
    campo: str


def _levanta_com_a_chave(*_args, **_kwargs):
    _ClienteSemEndpoint(api_key=SEGREDO)


def test_o_validation_error_do_teste_repete_a_chave():
    with pytest.raises(ValidationError) as falha:
        _levanta_com_a_chave()
    assert SEGREDO in str(falha.value)


@pytest.mark.parametrize("parallel_requests", [1, 2])
def test_validation_error_na_chamada_nao_grava_nem_mostra_a_chave(parallel_requests):
    llm = MagicMock()
    llm.with_structured_output.return_value.invoke.side_effect = _levanta_com_a_chave
    linhas = []

    with (
        patch("dataframeit.llm._create_langchain_llm", return_value=llm),
        patch("dataframeit.core.validate_provider_dependencies"),
        warnings.catch_warnings(record=True) as avisos,
    ):
        warnings.simplefilter("always")
        resultado = dataframeit(
            pd.DataFrame({"texto": ["a", "b"]}),
            Resposta,
            "Responda {texto}",
            max_retries=1,
            parallel_requests=parallel_requests,
            on_row_done=linhas.append,
        )

    detalhes = resultado["_error_details"].tolist()
    esperado = (
        "[Falhou após 1 tentativa(s)] ValidationError: 1 erro(s): "
        "_ClienteSemEndpoint: Value error, Must provide the `endpoint` argument"
    )
    assert detalhes == [esperado, esperado]
    textos = [*detalhes, *(str(aviso.message) for aviso in avisos)]
    textos += [linha.error for linha in linhas]
    assert len(avisos) >= 2
    assert len(linhas) == 2
    for texto in textos:
        assert SEGREDO not in texto
        assert "input_value" not in texto


@pytest.mark.parametrize("chave", ["sk-403-x", "sk-429-x"])
def test_chave_nos_parametros_nao_decide_repetir_nem_reduzir_workers(chave):
    """Um '403' ou '429' no api_key repetido em input_value não é status do provider."""
    with pytest.raises(ValidationError) as falha:
        _ClienteSemEndpoint(api_key=chave)
    assert chave in str(falha.value)

    assert is_recoverable_error(falha.value) is True
    assert is_rate_limit_error(falha.value) is False


# Nomes que o código dá à exceção que vira texto.
_NOMES_DE_EXCECAO = {"e", "err", "error", "erro", "exc", "exception", "cause", "failure"}

# Onde o texto da exceção sai sem shown_error_text: os montadores dele, e os
# lugares em que a exceção nunca é ValidationError.
_PERMITIDOS = {
    ("errors.py", "shown_error_text"),  # o montador
    ("errors.py", "error_text"),  # o repr, quando o __str__ levanta
    ("errors.py", "_is_unhashable"),  # procura um trecho no texto, que não é mostrado
    ("utils.py", "parse_json"),  # só JSONDecodeError
    ("utils.py", "_alias_value"),  # só NameError
}


def _e_excecao(no):
    return (isinstance(no, ast.Name) and no.id in _NOMES_DE_EXCECAO) or (
        isinstance(no, ast.Attribute) and no.attr in _NOMES_DE_EXCECAO
    )


def _texto_da_excecao(no):
    """O nó põe a exceção num f-string, num str() ou repr(), ou num registro do logging."""
    if isinstance(no, ast.FormattedValue):
        return _e_excecao(no.value)
    if not isinstance(no, ast.Call):
        return False
    if isinstance(no.func, ast.Name) and no.func.id in {"str", "repr"}:
        return bool(no.args) and _e_excecao(no.args[0])
    registro = {"debug", "info", "warning", "error", "exception", "critical", "log"}
    return (
        isinstance(no.func, ast.Attribute)
        and no.func.attr in registro
        and any(map(_e_excecao, no.args[1:]))
    )


def test_texto_de_excecao_em_src_passa_por_shown_error_text():
    """Quem põe uma exceção em texto usa shown_error_text ou error_text."""
    raiz = Path(pacote.__file__).parent
    achados = []
    for arquivo in sorted(raiz.rglob("*.py")):
        relativo = arquivo.relative_to(raiz).as_posix()
        for funcao in ast.walk(ast.parse(arquivo.read_text(encoding="utf-8"))):
            if not isinstance(funcao, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if (relativo, funcao.name) in _PERMITIDOS:
                continue
            achados += [
                f"{relativo}:{no.lineno} ({funcao.name})"
                for no in ast.walk(funcao)
                if isinstance(no, ast.expr) and _texto_da_excecao(no)
            ]

    assert achados == []
