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
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from importlib.metadata import version
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage

from dataframeit.core import DEFAULT_MODELS
from dataframeit.errors import (
    _PROVIDER_OVERRIDES,
    ProviderTransientError,
    _infer_provider_info,
    retry_with_backoff,
)
from dataframeit.llm import _SDK_SINGLE_ATTEMPT, LLMConfig, chat_model

httpx = pytest.importorskip("httpx")

DOCS = Path(__file__).resolve().parent.parent / "docs"

# Testados em tests/test_claude_em_outros_providers.py, no job claude-cloud.
TESTADOS_NO_CLAUDE_CLOUD = frozenset(
    {
        "bedrock",
        "bedrock_converse",
        "anthropic_bedrock",
        "bedrock_mantle_anthropic",
        "google_vertexai",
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
# No google-genai e no Mistral, o valor é o total de chamadas.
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
    "mistralai": ("mistral-large-latest", {}, {"max_retries": 3}),
}


def _versao(pacote):
    return tuple(int(parte) for parte in re.findall(r"\d+", version(pacote))[:3])


def _invocar(pedidos, provider, do_usuario):
    modelo, model_kwargs, _ = CASOS[provider]
    pytest.importorskip(_infer_provider_info(provider)["package"])
    # Antes do 4.0, o langchain-google-genai chama a API pelo gRPC, fora do
    # transporte httpx que o teste observa.
    if provider == "google_genai" and _versao("langchain-google-genai") < (4,):
        pytest.skip("langchain-google-genai anterior ao 4.0 não passa pelo httpx")
    # O laço do ChatMistralAI repete só a falha de conexão.
    if provider == "mistralai":
        pedidos.falha = _sem_conexao
    llm = chat_model(_config(provider, modelo, {**model_kwargs, **do_usuario}))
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


def _primeira_espera(cabecalhos, monkeypatch):
    """A espera antes da segunda tentativa, com backoff de 1 s e teto de 20 s."""
    esperas = []
    monkeypatch.setattr("dataframeit.errors.time.sleep", esperas.append)
    monkeypatch.setattr("dataframeit.errors.random.uniform", lambda *_: 0)
    erro = _falha_com(cabecalhos)

    def falha():
        raise erro

    with pytest.warns(UserWarning, match="Tentativa 1/2"), pytest.raises(ProviderTransientError):
        retry_with_backoff(falha, max_retries=2, base_delay=1.0, max_delay=20.0)
    (espera,) = esperas
    return espera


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
def test_espera_usa_o_retry_after_da_resposta(cabecalhos, espera, monkeypatch):
    assert _primeira_espera(cabecalhos, monkeypatch) == espera


def test_espera_usa_a_data_http_do_retry_after(monkeypatch):
    # A data HTTP tem resolução de segundos.
    assert 10.0 <= _primeira_espera({"retry-after": _data_http(12)}, monkeypatch) <= 12.0
