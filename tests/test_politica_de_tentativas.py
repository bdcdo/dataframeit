"""Política de tentativas: o max_retries do dataframeit é a única camada.

Os modelos são montados como o dataframeit os monta (``chat_model``), e o 429
é devolvido na camada de transporte do SDK (o ``HTTPTransport`` do httpx e do
httpx2, que os SDKs da OpenAI e da Anthropic usam), abaixo do laço de
tentativas dele, sem rede: o número de pedidos que chegam ao transporte é o
número de chamadas que o SDK faz. Os providers do Bedrock e do Vertex AI, que
precisam do grupo ``claude-cloud``, têm os mesmos testes em
``tests/test_claude_em_outros_providers.py``.
"""

import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain.agents.structured_output import StructuredOutputValidationError
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from dataframeit.agent import (
    _model_call_retries,
    _model_call_retry,
    _ModelCallRetries,
    call_agent,
)
from dataframeit.core import DEFAULT_MODELS
from dataframeit.errors import (
    _PROVIDER_OVERRIDES,
    ProviderTransientError,
    ProviderUsageLimitError,
    _infer_provider_info,
    is_rate_limit_error,
)
from dataframeit.llm import _SDK_SINGLE_ATTEMPT, LLMConfig, SearchConfig, chat_model

httpx = pytest.importorskip("httpx")

DOCS = Path(__file__).resolve().parent.parent / "docs"

# Testados em tests/test_claude_em_outros_providers.py, no job claude-cloud.
TESTADOS_NO_CLAUDE_CLOUD = frozenset(
    {
        "bedrock",
        "bedrock_converse",
        "anthropic_bedrock",
        "bedrock_mantle_anthropic",
        "google_anthropic_vertex",
    }
)

# Providers do LangChain sem como deixar o SDK em uma chamada, com o motivo.
SEM_CONTROLE = {
    "cohere": "o ChatCohere não expõe as tentativas do SDK (request_options)",
}


def _config(provider, model, model_kwargs=None, api_key="chave-falsa"):
    return LLMConfig(
        model=model,
        provider=provider,
        api_key=api_key,
        max_retries=1,
        base_delay=0.0,
        max_delay=0.0,
        rate_limit_delay=0.0,
        model_kwargs=model_kwargs or {},
    )


def _sem_conexao(http, request):
    msg = "sem conexão"
    raise http.ConnectError(msg, request=request)


# provider, modelo, model_kwargs e o max_retries do usuário que dá 3 chamadas.
# No google-genai e no Mistral, o valor é o total de chamadas. O google_vertexai
# ganha as credenciais anônimas em _invocar, depois do importorskip.
CASOS = {
    "openai": ("gpt-6-luna", {}, {"max_retries": 2}),
    "azure_openai": (
        "gpt-6-luna",
        {"azure_endpoint": "https://recurso.openai.azure.com", "api_version": "2026-01-01"},
        {"max_retries": 2},
    ),
    "azure_ai": (
        "deployment",
        {"endpoint": "https://recurso.services.ai.azure.com/openai/v1", "credential": "chave"},
        {"max_retries": 2},
    ),
    "anthropic": ("claude-sonnet-5", {}, {"max_retries": 2}),
    "groq": ("openai/gpt-oss-120b", {}, {"max_retries": 2}),
    "google_genai": ("gemini-3.8-flash", {}, {"retries": 3}),
    "google_vertexai": ("gemini-3.8-flash", {"project": "projeto"}, {"retries": 3}),
    "mistralai": ("mistral-large-latest", {}, {"max_retries": 3}),
}


def _credenciais():
    """Credenciais do Google Cloud com token, que o google-genai usa sem renovar."""
    from google.oauth2.credentials import Credentials  # noqa: PLC0415

    return Credentials(token="token-falso")  # noqa: S106 (sem rede)


def _invocar(pedidos, provider, do_usuario):
    modelo, model_kwargs, _ = CASOS[provider]
    pytest.importorskip(_infer_provider_info(provider)["package"])
    api_key = "chave-falsa"
    if provider == "google_vertexai":
        model_kwargs = {**model_kwargs, "credentials": _credenciais()}
        api_key = None
    # O laço do ChatMistralAI repete só a falha de conexão.
    if provider == "mistralai":
        pedidos.falha = _sem_conexao
    llm = chat_model(_config(provider, modelo, {**model_kwargs, **do_usuario}, api_key=api_key))
    with pytest.raises(Exception):  # noqa: B017, PT011 (a exceção muda de um SDK para outro)
        llm.invoke([HumanMessage("oi")])


@pytest.mark.parametrize("provider", sorted(CASOS))
def test_sdk_faz_uma_chamada_por_tentativa(provider, pedidos_http):
    _invocar(pedidos_http, provider, {})

    assert len(pedidos_http.feitos) == 1


@pytest.mark.parametrize("provider", sorted(CASOS))
def test_tentativas_do_sdk_em_model_kwargs_prevalecem(provider, pedidos_http):
    _invocar(pedidos_http, provider, CASOS[provider][2])

    assert len(pedidos_http.feitos) == 3


def _providers_suportados_da_documentacao():
    """Os identificadores da tabela "Provedores Suportados" do guia de providers."""
    texto = (DOCS / "guides" / "providers.md").read_text(encoding="utf-8")
    tabela = texto.split("## Provedores Suportados", 1)[1].split("\n\n", 2)[1]
    return set(re.findall(r"^\|[^|]+\| `([a-z_]+)` \|", tabela, flags=re.MULTILINE))


def test_todo_provider_do_langchain_tem_politica_de_tentativas():
    """Guarda: provider novo do LangChain entra na tabela ou em SEM_CONTROLE, com o motivo."""
    documentados = _providers_suportados_da_documentacao()
    assert {"openai", "cohere", "mistralai"} <= documentados
    sem_langchain = {
        nome for nome, dados in _PROVIDER_OVERRIDES.items() if dados.get("uses_langchain") is False
    }
    do_langchain = (set(_PROVIDER_OVERRIDES) | set(DEFAULT_MODELS) | documentados) - sem_langchain

    assert do_langchain - set(_SDK_SINGLE_ATTEMPT) - set(SEM_CONTROLE) == set()
    assert set(_SDK_SINGLE_ATTEMPT).isdisjoint(SEM_CONTROLE)


def test_todo_provider_da_tabela_tem_teste_da_camada_do_sdk():
    """O módulo do claude-cloud não se importa aqui, e a lista dele vem à mão."""
    assert set(CASOS) | TESTADOS_NO_CLAUDE_CLOUD == set(_SDK_SINGLE_ATTEMPT)


# =============================================================================
# google_vertexai: o ChatGoogleGenerativeAI no Vertex AI, pelas credenciais do Google Cloud
# =============================================================================


@pytest.fixture
def ambiente_do_google(monkeypatch):
    """Sem as variáveis do google-genai no ambiente, com o ADC devolvendo o projeto."""
    pytest.importorskip("langchain_google_genai")
    for nome in (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "GOOGLE_GENAI_USE_VERTEXAI",
    ):
        monkeypatch.delenv(nome, raising=False)
    monkeypatch.setattr("google.auth.default", lambda **_: (_credenciais(), "projeto-do-adc"))
    return monkeypatch


def _cliente_do_vertex_ai(model_kwargs=None, api_key=None):
    llm: Any = chat_model(
        _config("google_vertexai", "gemini-3.8-flash", model_kwargs, api_key=api_key)
    )
    assert llm.vertexai is True
    return llm.client._api_client


def test_vertex_ai_usa_o_adc_mesmo_com_a_chave_do_gemini_no_ambiente(ambiente_do_google):
    """Sem região explícita, o google-genai usaria a GOOGLE_API_KEY (modo express)."""
    ambiente_do_google.setenv("GOOGLE_API_KEY", "chave-do-gemini")

    cliente = _cliente_do_vertex_ai()

    assert (cliente.api_key, cliente.project, cliente.location) == (
        None,
        "projeto-do-adc",
        "global",
    )


@pytest.mark.parametrize(
    ("model_kwargs", "ambiente", "regiao"),
    [
        ({"location": "southamerica-east1"}, {}, "southamerica-east1"),
        ({}, {"GOOGLE_CLOUD_LOCATION": "europe-west4"}, "europe-west4"),
    ],
)
def test_regiao_do_usuario_prevalece_no_vertex_ai(
    model_kwargs, ambiente, regiao, ambiente_do_google
):
    for nome, valor in ambiente.items():
        ambiente_do_google.setenv(nome, valor)

    cliente = _cliente_do_vertex_ai(model_kwargs)

    assert (cliente.api_key, cliente.location) == (None, regiao)


@pytest.mark.parametrize(
    ("model_kwargs", "api_key"),
    [
        ({}, "chave-do-vertex"),
        ({"api_key": "chave-do-vertex"}, None),
        ({"google_api_key": "chave-do-vertex"}, None),
    ],
)
def test_vertex_ai_com_chave_de_api_usa_o_modo_express(model_kwargs, api_key, ambiente_do_google):
    cliente = _cliente_do_vertex_ai(model_kwargs, api_key=api_key)

    assert (cliente.api_key, cliente.location) == ("chave-do-vertex", None)


# =============================================================================
# A espera respeita o retry-after da resposta
# =============================================================================


def _falha_com(cabecalhos):
    erro = ProviderTransientError("429")
    erro.__cause__ = _ComResposta(httpx.Response(429, headers=cabecalhos))
    return erro


class _ComResposta(Exception):
    def __init__(self, response):
        super().__init__("429")
        self.response = response


def _data_http(segundos, *, com_fuso=True):
    instante = datetime.now(UTC) + timedelta(seconds=segundos)
    return format_datetime(instante if com_fuso else instante.replace(tzinfo=None), usegmt=com_fuso)


@pytest.mark.parametrize(
    ("cabecalhos", "espera"),
    [
        ({"retry-after-ms": "2500"}, 2.5),
        ({"Retry-After": "7"}, 7.0),
        ({"retry-after-ms": "nan", "retry-after": "3"}, 3.0),
        # Menor que o backoff: vale o backoff.
        ({"retry-after": "0.2"}, 1.0),
        # Acima de max_delay: vale o teto.
        ({"retry-after": "120"}, 20.0),
        ({"retry-after": "inf"}, 1.0),
        ({"retry-after": "depois"}, 1.0),
        # Data sem fuso ('-0000') é ignorada.
        ({"retry-after": _data_http(10, com_fuso=False)}, 1.0),
        ({}, 1.0),
    ],
)
def test_espera_usa_o_retry_after_da_resposta(cabecalhos, espera, primeira_espera):
    assert primeira_espera(_falha_com(cabecalhos)) == espera


def test_espera_usa_a_data_http_do_retry_after(primeira_espera):
    # A data HTTP tem resolução de segundos.
    assert 10.0 <= primeira_espera(_falha_com({"retry-after": _data_http(12)})) <= 12.0


# =============================================================================
# A espera respeita o retryDelay do RetryInfo do Gemini
# =============================================================================


def _erro_do_gemini(pedidos_http, resposta, provider="google_genai"):
    """A exceção que o ChatGoogleGenerativeAI levanta quando a API responde ``resposta``."""
    pytest.importorskip("langchain_google_genai")
    pedidos_http.falha = resposta
    if provider == "google_vertexai":
        config = _config(
            provider,
            "gemini-3.8-flash",
            {"project": "projeto", "credentials": _credenciais()},
            api_key=None,
        )
    else:
        config = _config(provider, "gemini-3.8-flash")
    llm = chat_model(config)
    with pytest.raises(Exception) as falha:  # noqa: PT011 (a classe muda com a versão da integração)
        llm.invoke([HumanMessage("oi")])
    return falha.value


def _429_do_google(corpo):
    def resposta(http, request):
        return http.Response(429, json=corpo, request=request)

    return resposta


@pytest.mark.parametrize(
    ("atraso", "espera"),
    [
        ("12.5s", 12.5),
        # Menor que o backoff: vale o backoff.
        ("0.2s", 1.0),
        # Acima de max_delay: vale o teto.
        ("120s", 20.0),
        # Fora do formato da Duration em JSON: vale o backoff.
        ("12", 1.0),
        ("infs", 1.0),
        (12, 1.0),
    ],
)
def test_espera_usa_o_retry_delay_do_gemini(
    atraso, espera, pedidos_http, primeira_espera, corpo_429_do_google
):
    cota = {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": []}
    corpo = corpo_429_do_google(cota, retry_info=atraso)

    assert primeira_espera(_erro_do_gemini(pedidos_http, _429_do_google(corpo))) == espera


def test_espera_usa_o_retry_delay_do_vertex_ai(pedidos_http, primeira_espera, corpo_429_do_google):
    corpo = corpo_429_do_google(retry_info="8s")
    erro = _erro_do_gemini(pedidos_http, _429_do_google(corpo), provider="google_vertexai")

    assert primeira_espera(erro) == 8.0
    assert pedidos_http.feitos[0].host == "aiplatform.googleapis.com"


def test_429_do_gemini_sem_retry_info_usa_o_backoff(
    pedidos_http, primeira_espera, corpo_429_do_google
):
    erro = _erro_do_gemini(pedidos_http, _429_do_google(corpo_429_do_google()))

    assert primeira_espera(erro) == 1.0


def test_429_do_gemini_sem_corpo_json_usa_o_backoff(pedidos_http, primeira_espera):
    erro = _erro_do_gemini(
        pedidos_http, lambda http, request: http.Response(429, text="slow down", request=request)
    )

    assert primeira_espera(erro) == 1.0


def test_retry_after_prevalece_sobre_o_retry_info(
    pedidos_http, primeira_espera, corpo_429_do_google
):
    def resposta(http, request):
        corpo = corpo_429_do_google(retry_info="12s")
        return http.Response(429, headers={"retry-after": "3"}, json=corpo, request=request)

    assert primeira_espera(_erro_do_gemini(pedidos_http, resposta)) == 3.0


def test_retry_info_no_corpo_do_erro_do_sdk_da_anthropic(primeira_espera, corpo_429_do_google):
    """O Claude no Vertex AI: o SDK da Anthropic guarda o corpo JSON do erro em ``body``."""
    anthropic = pytest.importorskip("anthropic")
    resposta = httpx.Response(429, request=httpx.Request("POST", "https://vertex.local"))
    erro = anthropic.RateLimitError(
        "429", response=resposta, body=corpo_429_do_google(retry_info="6s")
    )

    assert primeira_espera(erro) == 6.0


def test_retry_after_da_causa_prevalece_sobre_o_retry_info_do_embrulho(
    primeira_espera, corpo_429_do_google
):
    erro = _falha_com({"retry-after": "3"})
    erro.details = corpo_429_do_google(retry_info="12s")

    assert primeira_espera(erro) == 3.0


def test_detalhe_que_nao_e_dict_e_ignorado(primeira_espera, corpo_429_do_google):
    erro = ProviderTransientError("429")
    erro.details = corpo_429_do_google("texto", retry_info="4s")  # ty: ignore[unresolved-attribute]

    assert primeira_espera(erro) == 4.0


# Agente de busca: a nova tentativa repete só a chamada ao modelo que falhou.


class _Resposta(BaseModel):
    campo: str


def _resposta_da_anthropic(http, request, conteudo, parada):
    return http.Response(
        200,
        json={
            "id": "msg",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": conteudo,
            "stop_reason": parada,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
        request=request,
    )


def _agente_com_429_depois_da_busca(monkeypatch, pedidos, falhas, antes=0):
    """O modelo pede uma busca e, na chamada seguinte, recebe ``falhas`` 429 antes de responder.

    Com ``antes``, a primeira chamada recebe esse número de 429 antes de pedir a busca.

    Devolve a lista das buscas feitas.
    """
    pytest.importorskip("langchain_anthropic")
    buscas = []

    @tool
    def busca_web(query: str) -> str:
        """Busca na web."""
        buscas.append(query)
        return "resultado"

    provider = MagicMock()
    provider.name = "tavily"
    provider.create_tool = lambda **_kwargs: busca_web
    provider.calculate_credits.return_value = 0
    monkeypatch.setattr("dataframeit.agent.get_provider", lambda _nome: provider)

    restantes = [falhas]
    restantes_antes = [antes]

    def responder(http, request):
        # Sem o resultado da busca no pedido, o agente começou de novo: busca.
        if b"tool_result" not in request.read():
            if restantes_antes[0]:
                restantes_antes[0] -= 1
                return resposta_429(http, request)
            uso = {"type": "tool_use", "id": "tu1", "name": "busca_web", "input": {"query": "q"}}
            return _resposta_da_anthropic(http, request, [uso], "tool_use")
        if restantes[0]:
            restantes[0] -= 1
            return resposta_429(http, request)
        texto = {"type": "text", "text": '{"campo": "ok"}'}
        return _resposta_da_anthropic(http, request, [texto], "end_turn")

    resposta_429 = pedidos.falha
    pedidos.falha = responder
    return buscas


def _config_de_busca():
    config = _config("anthropic", "claude-sonnet-5")
    return replace(config, max_retries=3, search_config=SearchConfig(enabled=True))


def test_429_no_agente_repete_so_a_chamada_ao_modelo(monkeypatch, pedidos_http):
    buscas = _agente_com_429_depois_da_busca(monkeypatch, pedidos_http, falhas=1)

    with pytest.warns(UserWarning, match="Tentativa 1/3 falhou"):
        resultado = call_agent("texto", _Resposta, "Analise {texto}", _config_de_busca())

    assert resultado["data"] == {"campo": "ok"}
    assert len(buscas) == 1
    # A busca, o 429 e a chamada repetida.
    assert len(pedidos_http.feitos) == 3
    assert resultado["_retry_info"]["retries"] == 1


def test_429_que_esgota_as_tentativas_no_agente_nao_repete_as_buscas(
    monkeypatch, pedidos_http, registro_da_falha
):
    buscas = _agente_com_429_depois_da_busca(monkeypatch, pedidos_http, falhas=3)

    with (
        pytest.warns(UserWarning, match=r"Tentativa [12]/3 falhou"),
        pytest.raises(Exception) as falha,  # noqa: PT011 (a classe é a do langchain-anthropic)
    ):
        call_agent("texto", _Resposta, "Analise {texto}", _config_de_busca())

    # Sai o erro da chamada, e não o embrulho que atravessa o laço de call_agent.
    assert is_rate_limit_error(falha.value)
    assert len(buscas) == 1
    # A busca e as 3 tentativas da chamada seguinte.
    assert len(pedidos_http.feitos) == 4
    assert registro_da_falha(falha.value).attempts == 3


def test_falha_no_agente_registra_as_tentativas_de_todas_as_chamadas(
    monkeypatch, pedidos_http, registro_da_falha
):
    _agente_com_429_depois_da_busca(monkeypatch, pedidos_http, falhas=3, antes=1)

    with (
        pytest.warns(UserWarning, match=r"Tentativa [12]/3 falhou"),
        pytest.raises(Exception) as falha,  # noqa: PT011 (a classe é a do langchain-anthropic)
    ):
        call_agent("texto", _Resposta, "Analise {texto}", _config_de_busca())

    # A primeira chamada e a nova tentativa dela, e as 3 tentativas da seguinte.
    assert len(pedidos_http.feitos) == 5
    assert registro_da_falha(falha.value).attempts == 4


def _tentar(handler, *, na_linha=True):
    """Uma chamada pelo middleware das tentativas, na linha de call_agent ou fora dela."""
    middleware = _model_call_retry(_config("anthropic", "claude-sonnet-5"))
    token = _model_call_retries.set(_ModelCallRetries() if na_linha else None)
    try:
        return middleware.wrap_model_call(MagicMock(), handler)
    finally:
        _model_call_retries.reset(token)


def test_middleware_repassa_a_resposta_fora_do_schema_sem_nova_tentativa():
    chamadas = []

    def handler(_request):
        chamadas.append(1)
        ferramenta = "Resposta"
        raise StructuredOutputValidationError(ferramenta, ValueError("x"), AIMessage("{}"))

    with pytest.raises(StructuredOutputValidationError):
        _tentar(handler)
    assert len(chamadas) == 1


def test_middleware_repassa_a_parada_da_execucao():
    def handler(_request):
        msg = "cota"
        raise ProviderUsageLimitError(msg)

    with pytest.raises(ProviderUsageLimitError):
        _tentar(handler)


def test_middleware_fora_de_call_agent_chama_o_modelo_direto():
    def handler(_request):
        msg = "sem conexão"
        raise ConnectionError(msg)

    # Sem nova tentativa e sem o embrulho que só call_agent desfaz.
    with pytest.raises(ConnectionError):
        _tentar(handler, na_linha=False)
