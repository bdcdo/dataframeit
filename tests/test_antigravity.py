"""Testes do provider antigravity, com o CLI `agy` simulado."""

import json
import subprocess
import warnings
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import BaseModel, field_validator

from dataframeit import antigravity as agy
from dataframeit import dataframeit
from dataframeit.errors import (
    ProviderConfigurationError,
    ProviderError,
    ProviderOverloadedError,
    ProviderRejectedOutputError,
    ProviderTransientError,
    ProviderUsageLimitError,
    get_friendly_error_message,
    validate_provider_dependencies,
)
from dataframeit.llm import LLMConfig


class Sentimento(BaseModel):
    sentimento: str
    confianca: float


_RESPOSTA = {"sentimento": "positivo", "confianca": 0.9}
_USO = {
    "input_tokens": 1000,
    "output_tokens": 50,
    "thinking_tokens": 20,
    "cache_read_tokens": 800,
    "total_tokens": 1050,
}


def _saida(result: dict[str, Any] | None, *, ruido: bool = True) -> str:
    """A saída stream-json do CLI: eventos de progresso e, no fim, o `result`."""
    linhas = []
    if ruido:
        linhas += [json.dumps({"event": "init", "tools": []}), "texto que não é JSON", "[1, 2]"]
    if result is not None:
        linhas.append(json.dumps({"event": "result", "result": result}))
    return "\n".join(linhas) + "\n"


def _sucesso(structured: Any = _RESPOSTA, usage: Any = _USO) -> str:
    return _saida({"status": "SUCCESS", "structured_output": structured, "usage": usage})


def _agy_error(**campos: Any) -> str:
    return "aviso qualquer\nAGY_ERROR: " + json.dumps(campos) + "\n"


class _CLIFalso:
    """Substitui o subprocess.run do módulo e devolve as respostas em ordem."""

    def __init__(self, *respostas: tuple[str, str, int] | BaseException) -> None:
        self.respostas = list(respostas)
        self.chamadas: list[dict[str, Any]] = []
        self.logins: list[str] = []
        self.login_returncode = 0

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if command[1:] == ["login", "--status"]:
            self.logins.append(command[0])
            return subprocess.CompletedProcess(command, self.login_returncode, "Signed in", "")
        self.chamadas.append(
            {"command": command, **kwargs, "cwd_existia": Path(kwargs["cwd"]).is_dir()}
        )
        resposta = self.respostas.pop(0)
        if isinstance(resposta, BaseException):
            raise resposta
        stdout, stderr, returncode = resposta
        return subprocess.CompletedProcess(command, returncode, stdout, stderr)


@pytest.fixture
def cli(monkeypatch):
    """Aponta o CLI para um caminho fixo e devolve a fábrica do subprocess falso."""
    monkeypatch.setenv(agy.CLI_ENV_VAR, "/opt/agy")
    monkeypatch.setattr(agy.shutil, "which", lambda nome: nome if nome == "/opt/agy" else None)

    def instalar(*respostas):
        falso = _CLIFalso(*respostas)
        monkeypatch.setattr(agy.subprocess, "run", falso)
        return falso

    return instalar


def _config(**campos: Any) -> LLMConfig:
    base: dict[str, Any] = {
        "model": None,
        "provider": "antigravity",
        "api_key": None,
        "max_retries": 1,
    }
    base.update(campos)
    return LLMConfig(**base, base_delay=0, max_delay=0, rate_limit_delay=0)


def _invocar(config: LLMConfig | None = None, texto: str = "Ótimo produto") -> dict[str, Any]:
    backend = agy.antigravity_backend(config or _config(), Sentimento, "Classifique: {texto}")
    return backend(texto)


def _valor(comando: list[str], flag: str) -> str:
    return comando[comando.index(flag) + 1]


# --- Comando e entrada -------------------------------------------------------


def test_comando_isola_o_agente_e_manda_o_prompt_pelo_stdin(cli):
    falso = cli((_sucesso(), "", 0))

    resultado = _invocar(texto="Ótimo produto, recomendo")

    chamada = falso.chamadas[0]
    comando = chamada["command"]
    assert comando[0] == "/opt/agy"
    assert _valor(comando, "--input-format") == "stream-json"
    assert _valor(comando, "--output-format") == "stream-json"
    assert json.loads(_valor(comando, "--json-schema")) == Sentimento.model_json_schema()
    assert _valor(comando, "--mode") == "plan"
    assert json.loads(_valor(comando, "--settings")) == {"permissions": {"allow": []}}
    assert "--disable-slash-commands" not in comando
    assert "--model" not in comando
    assert "--effort" not in comando
    mensagem = json.loads(chamada["input"])
    assert mensagem["event"] == "user"
    assert mensagem["message"]["role"] == "user"
    assert "Ótimo produto, recomendo" in mensagem["message"]["content"]
    assert chamada["timeout"] == agy._DEFAULT_TIMEOUT
    assert chamada["cwd_existia"]
    assert not Path(chamada["cwd"]).exists()
    assert resultado["data"] == _RESPOSTA


def test_modelo_e_effort_entram_no_comando(cli):
    falso = cli((_sucesso(), "", 0))

    _invocar(_config(model="claude-sonnet-5-5", model_kwargs={"effort": "low", "timeout": None}))

    comando = falso.chamadas[0]["command"]
    assert _valor(comando, "--model") == "claude-sonnet-5-5"
    assert _valor(comando, "--effort") == "low"
    assert falso.chamadas[0]["timeout"] is None


# --- Configuração ------------------------------------------------------------


@pytest.mark.parametrize(
    ("campos", "trecho"),
    [
        ({"api_key": "sk-x"}, "não passe api_key"),
        ({"model_kwargs": {"temperature": 0, "effort": "low"}}, "não suportados.*temperature"),
        ({"model_kwargs": {"effort": "altissimo"}}, "effort inválido"),
        ({"model_kwargs": {"timeout": True}}, "timeout inválido"),
        ({"model_kwargs": {"timeout": "60"}}, "timeout inválido"),
        ({"model_kwargs": {"timeout": 0}}, "timeout inválido"),
        ({"model_kwargs": {"timeout": float("nan")}}, "timeout inválido"),
        ({"model_kwargs": {"timeout": float("inf")}}, "timeout inválido"),
    ],
)
def test_configuracao_invalida_falha_antes_de_chamar_o_cli(cli, campos, trecho):
    falso = cli()

    with pytest.raises(ProviderConfigurationError, match=trecho):
        agy.antigravity_backend(_config(**campos), Sentimento, "{texto}")

    assert falso.chamadas == []


@pytest.mark.parametrize(
    ("variavel", "procurado"),
    [(None, "agy"), ("", "agy"), ("/opt/t3/antigravity", "/opt/t3/antigravity")],
)
def test_cli_vem_da_variavel_ou_do_agy_no_path(monkeypatch, variavel, procurado):
    if variavel is None:
        monkeypatch.delenv(agy.CLI_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(agy.CLI_ENV_VAR, variavel)
    procurados = []

    def which(nome):
        procurados.append(nome)
        return f"/resolvido{nome}"

    monkeypatch.setattr(agy.shutil, "which", which)

    assert agy.find_antigravity_cli() == f"/resolvido{procurado}"
    assert procurados == [procurado]


@pytest.mark.parametrize("variavel", [None, "/nao/existe/agy"])
def test_sem_cli_executavel_a_mensagem_ensina_a_instalar(monkeypatch, variavel):
    if variavel is None:
        monkeypatch.delenv(agy.CLI_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(agy.CLI_ENV_VAR, variavel)
    monkeypatch.setattr(agy.shutil, "which", lambda nome: None)

    with pytest.raises(ProviderConfigurationError, match="agy install"):
        agy.antigravity_backend(_config(), Sentimento, "{texto}")


def test_cli_sem_login_falha_antes_da_primeira_linha(cli):
    falso = cli()
    falso.login_returncode = 1

    with pytest.raises(ProviderConfigurationError, match="agy login"):
        agy.antigravity_backend(_config(), Sentimento, "{texto}")

    assert falso.logins == ["/opt/agy"]
    assert falso.chamadas == []


def test_login_que_nao_responde_falha_antes_da_primeira_linha(cli, monkeypatch):
    cli()

    def travado(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(agy.subprocess, "run", travado)

    with pytest.raises(ProviderConfigurationError, match="não respondeu"):
        agy.antigravity_backend(_config(), Sentimento, "{texto}")


def test_validacao_de_dependencias_nao_importa_pacote(monkeypatch):
    importados = []
    monkeypatch.setattr("importlib.import_module", importados.append)

    validate_provider_dependencies("antigravity")

    assert importados == []


# --- Resposta e uso ----------------------------------------------------------


def test_uso_do_cli_vira_o_uso_do_core(cli):
    cli((_sucesso(), "", 0))

    uso = _invocar()["usage"]

    assert uso["input_tokens"] == 1000
    assert uso["cached_input_tokens"] == 800
    assert uso["output_tokens"] == 50
    assert uso["reasoning_tokens"] == 20
    assert uso["total_tokens"] == 1050


def test_total_ausente_soma_entrada_e_saida(cli):
    cli((_sucesso(usage={"input_tokens": 10, "output_tokens": 5}), "", 0))

    uso = _invocar()["usage"]

    assert uso["total_tokens"] == 15
    assert uso["cached_input_tokens"] == 0


@pytest.mark.parametrize("usage", [None, "nada", {}, {"input_tokens": 0}])
def test_sem_uso_informado_o_usage_e_none(cli, usage):
    cli((_sucesso(usage=usage), "", 0))

    assert _invocar()["usage"] is None


def test_ultimo_result_da_saida_e_o_que_vale(cli):
    primeiro = json.dumps({"event": "result", "result": {"status": "ERROR"}})
    sem_payload = json.dumps({"event": "result", "result": "texto"})
    cli((primeiro + "\n" + sem_payload + "\n" + _sucesso(), "", 0))

    assert _invocar()["data"] == _RESPOSTA


@pytest.mark.parametrize(
    ("stderr", "trecho"),
    [
        ("", "sem resposta estruturada$"),
        ("permission was auto-denied", "modo plan nega"),
    ],
)
def test_sucesso_sem_saida_estruturada_e_recusa(cli, stderr, trecho):
    cli((_sucesso(structured=None), stderr, 0))

    with pytest.raises(ProviderRejectedOutputError, match=trecho):
        _invocar()


def test_resposta_fora_do_schema_e_recusa_e_e_repetida(cli):
    falso = cli((_sucesso(structured={"sentimento": "x"}), "", 0), (_sucesso(), "", 0))

    with pytest.warns(UserWarning, match="Tentativa 1/2 falhou"):
        resultado = _invocar(_config(max_retries=2))

    assert resultado["data"] == _RESPOSTA
    assert len(falso.chamadas) == 2
    # As duas tentativas foram cobradas.
    assert resultado["usage"]["input_tokens"] == 2000


def _prompt(chamada: dict[str, Any]) -> str:
    return json.loads(chamada["input"])["message"]["content"]


@pytest.mark.parametrize(
    ("recusada", "trechos"),
    [
        (
            {"sentimento": "ótimo", "confianca": "alta"},
            [
                '{"sentimento": "ótimo", "confianca": "alta"}',
                "- confianca: Input should be a valid number",
                'Valor recusado: "alta"',
            ],
        ),
        (None, ["A resposta não veio no formato estruturado pedido."]),
    ],
    ids=["validacao", "sem-resposta"],
)
def test_tentativa_depois_da_recusa_leva_o_pedido_de_correcao(cli, recusada, trechos):
    falso = cli((_sucesso(structured=recusada), "", 0), (_sucesso(), "", 0))

    with pytest.warns(UserWarning, match="Tentativa 1/2 falhou"):
        _invocar(_config(max_retries=2))

    primeiro, segundo = (_prompt(chamada) for chamada in falso.chamadas)
    assert primeiro == "Classifique: Ótimo produto"
    assert segundo.startswith(primeiro + "\n\n")
    for trecho in [*trechos, "Responda de novo ao pedido original"]:
        assert trecho in segundo
    # A correção é só texto do pedido: as travas das ferramentas são as mesmas.
    assert falso.chamadas[0]["command"] == falso.chamadas[1]["command"]


class _Cor(Enum):
    AZUL = "azul"


class _Item(BaseModel):
    valor: int


class _ComChaveQueNaoETexto(BaseModel):
    item: _Item

    @field_validator("item", mode="before")
    @classmethod
    def _chave_em_enum(cls, valor):
        return {_Cor(chave): numero for chave, numero in valor.items()}


def test_valor_recusado_que_nao_cabe_em_json_vai_ao_pedido_como_texto(cli):
    """O validador `before` pode trocar o valor por um dict que o json.dumps recusa."""
    falso = cli(*[(_sucesso(structured={"item": {"azul": 1}}), "", 0)] * 2)
    backend = agy.antigravity_backend(_config(max_retries=2), _ComChaveQueNaoETexto, "{texto}")

    with (
        pytest.warns(UserWarning, match="Tentativa 1/2 falhou"),
        pytest.raises(ProviderRejectedOutputError, match=r"item\.valor: Field required"),
    ):
        backend("a")

    assert "- item.valor: Field required Valor recusado: {<_Cor.AZUL" in _prompt(falso.chamadas[1])


def test_tentativa_depois_de_erro_transitorio_repete_o_pedido(cli):
    falso = cli(
        ("", _agy_error(error_code=503, short_error="indisponível"), 1),
        (_sucesso(structured=None), "", 0),
        ("", _agy_error(error_code=429, short_error="devagar"), 1),
        (_sucesso(), "", 0),
    )

    with pytest.warns(UserWarning, match=r"Tentativa [123]/4 falhou"):
        _invocar(_config(max_retries=4))

    primeiro, segundo, terceiro, quarto = (_prompt(chamada) for chamada in falso.chamadas)
    assert segundo == primeiro
    assert terceiro != primeiro
    # O 429 depois da recusa repete o pedido com a correção.
    assert quarto == terceiro


def test_correcao_de_uma_linha_nao_passa_para_a_seguinte(cli):
    falso = cli(
        (_sucesso(structured=None), "", 0),
        (_sucesso(), "", 0),
        (_sucesso(), "", 0),
    )
    backend = agy.antigravity_backend(_config(max_retries=2), Sentimento, "Classifique: {texto}")

    with pytest.warns(UserWarning, match="Tentativa 1/2 falhou"):
        backend("a")
    backend("b")

    assert _prompt(falso.chamadas[2]) == "Classifique: b"


def test_falha_de_validacao_diz_o_campo(cli):
    cli((_sucesso(structured={"sentimento": "x"}), "", 0))

    with pytest.raises(ProviderRejectedOutputError, match="confianca"):
        _invocar()


def test_linha_que_falha_leva_o_uso_no_registro_da_falha(cli, registro_da_falha):
    cli((_sucesso(structured=None), "", 0))

    with pytest.raises(ProviderRejectedOutputError) as info:
        _invocar()

    assert registro_da_falha(info.value).usage["input_tokens"] == 1000


# --- Erros do CLI ------------------------------------------------------------


@pytest.mark.parametrize(
    ("stderr", "classe", "status"),
    [
        (
            _agy_error(
                short_error="RESOURCE_EXHAUSTED (code 429): Individual quota reached.",
                error_code=429,
            ),
            ProviderUsageLimitError,
            429,
        ),
        (_agy_error(short_error="Too many requests", error_code=429), ProviderOverloadedError, 429),
        (
            _agy_error(
                short_error="Resource has been exhausted (e.g. check quota).", error_code=429
            ),
            ProviderOverloadedError,
            429,
        ),
        (_agy_error(short_error="overloaded", error_code=529), ProviderOverloadedError, 529),
        (_agy_error(short_error="unavailable", error_code=503), ProviderTransientError, 503),
        (_agy_error(short_error="internal", error_code=500), ProviderTransientError, 500),
        (_agy_error(short_error="sem código"), ProviderTransientError, None),
        ("AGY_ERROR: {quebrado\n", ProviderTransientError, None),
        ("AGY_ERROR: [1]\n", ProviderTransientError, None),
        ("travou sem explicar", ProviderTransientError, None),
    ],
)
def test_erro_do_cli_vira_a_classe_pelo_status(cli, stderr, classe, status):
    cli((_saida({"status": "ERROR", "error": "falhou"}), stderr, 1))

    with pytest.raises(classe) as info:
        _invocar()

    assert type(info.value) is classe
    assert info.value.status_code == status


def test_erro_definitivo_do_cli_nao_e_repetido(cli):
    falso = cli((_saida({"status": "ERROR"}), _agy_error(short_error="denied", error_code=403), 1))

    with (
        pytest.warns(UserWarning, match="não-recuperável"),
        pytest.raises(ProviderError, match="denied") as info,
    ):
        _invocar(_config(max_retries=3))

    assert type(info.value) is ProviderError
    assert info.value.status_code == 403
    assert len(falso.chamadas) == 1


def test_erro_sem_result_usa_o_fim_do_stderr(cli):
    cli(("", "x" * 1000 + "fim do stderr", 2))

    with pytest.raises(ProviderTransientError, match="fim do stderr") as info:
        _invocar()

    assert "saída 2" in str(info.value)


def test_erro_sem_detalhe_no_stderr_usa_o_erro_do_result(cli):
    cli((_saida({"status": "ERROR", "error": "motivo do result"}), "", 1))

    with pytest.raises(ProviderTransientError, match="motivo do result"):
        _invocar()


def test_prazo_estourado_e_transitorio(cli):
    cli(subprocess.TimeoutExpired(["agy"], 5))

    with pytest.raises(ProviderTransientError, match="não terminou em 5 s"):
        _invocar(_config(model_kwargs={"timeout": 5}))


def test_cota_esgotada_da_caixa_de_cota():
    erro = ProviderUsageLimitError("cota do Antigravity esgotada", status_code=429)

    assert "Antigravity" in get_friendly_error_message(erro, "antigravity")


# --- Pela função dataframeit -------------------------------------------------


def test_dataframeit_com_antigravity_processa_as_linhas(cli):
    falso = cli((_sucesso(), "", 0), (_sucesso(), "", 0))
    df = pd.DataFrame({"texto": ["bom", "ótimo"]})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        saida = dataframeit(df, Sentimento, "Classifique: {texto}", provider="antigravity")

    assert list(saida["sentimento"]) == ["positivo", "positivo"]
    assert list(saida["_cached_input_tokens"]) == [800, 800]
    assert len(falso.chamadas) == 2


def test_dataframeit_grava_as_tentativas_feitas_pelo_antigravity(cli):
    falha = (_saida({"status": "ERROR"}), _agy_error(short_error="internal", error_code=500), 1)
    falso = cli(falha, falha)
    df = pd.DataFrame({"texto": ["bom"]})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        saida = dataframeit(
            df, Sentimento, "{texto}", provider="antigravity", max_retries=2, base_delay=0.0
        )

    assert len(falso.chamadas) == 2
    assert (
        saida["_error_details"]
        .iloc[0]
        .startswith("[Falhou após 2 tentativa(s)] ProviderTransientError: ")
    )


def test_dataframeit_recusa_busca_com_antigravity(cli):
    df = pd.DataFrame({"texto": ["bom"]})

    with pytest.raises(ValueError, match=r"use_search=True.*antigravity"):
        dataframeit(df, Sentimento, "{texto}", provider="antigravity", use_search=True)


def test_dataframeit_confere_a_configuracao_antes_de_mexer_no_dataframe(cli):
    df = pd.DataFrame({"texto": ["bom"]})

    with pytest.raises(ProviderConfigurationError, match="api_key"):
        dataframeit(df, Sentimento, "{texto}", provider="antigravity", api_key="sk-x")

    assert list(df.columns) == ["texto"]
