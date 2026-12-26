"""Azure (exceto Claude): Azure OpenAI, endpoint v1 e outros modelos do Foundry.

Os testes montam os pedidos reais do SDK da OpenAI, sem rede: o cliente HTTP
de ``model_kwargs`` responde por um transporte interceptado e guarda a URL, os
cabeçalhos e o corpo de cada pedido. O Claude no Foundry está em
``test_saida_estruturada_anthropic.py``.
"""

import importlib
import json
from typing import Any

import pytest
from pydantic import BaseModel

from dataframeit.agent import call_agent
from dataframeit.llm import LLMConfig, SearchConfig, call_langchain, with_shared_chat_model

pytest.importorskip("langchain_openai")

# Nada do ambiente decide o endpoint, a versão ou a chave.
pytestmark = pytest.mark.usefixtures("sem_ambiente_do_azure")

# A biblioteca HTTP do SDK: httpx2 nas versões novas, httpx nas antigas.
_sdk = importlib.import_module("openai._base_client")
http = getattr(_sdk, "httpx2", None) or importlib.import_module("httpx")

TEMPLATE = "Instruções fixas.\n\nTexto a analisar:\n{texto}"
RECURSO = "https://meu-recurso.openai.azure.com/"
V1 = RECURSO + "openai/v1/"
V1_FOUNDRY = "https://meu-recurso.services.ai.azure.com/openai/v1/"
VERSAO = "2025-03-01-preview"
DADOS = {"campo": "x"}


class Resposta(BaseModel):
    campo: str


def _ferramenta(nomes, buscou):
    """O modelo busca uma vez, se a busca está entre as ferramentas, e depois responde."""
    if "tavily_search" in nomes and not buscou:
        return "tavily_search", {"query": "q"}
    return "Resposta", DADOS


class _Servidor:
    """Responde como a Chat Completions e a Responses API, e guarda os pedidos.

    Com a busca entre as ferramentas e sem resultado de busca na conversa, o
    modelo busca; senão, responde pelo formato pedido: o esquema da saída
    estruturada (``response_format`` ou ``text.format``) ou a ferramenta dele.
    O tier da resposta é o do pedido.
    """

    def __init__(self) -> None:
        self.pedidos: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def cliente(self):
        return http.Client(transport=http.MockTransport(self._responde))

    def _responde(self, request):
        corpo = json.loads(request.content)
        self.pedidos.append((str(request.url), dict(request.headers), corpo))
        numero = len(self.pedidos)
        if request.url.path.endswith("/responses"):
            return http.Response(200, json=self._responses(corpo, numero))
        return http.Response(200, json=self._chat(corpo, numero))

    @staticmethod
    def _responses(corpo, numero):
        buscou = any(
            isinstance(item, dict) and item.get("type") == "function_call_output"
            for item in corpo["input"]
        )
        nomes = [tool.get("name") for tool in corpo.get("tools", [])]
        if "text" in corpo:
            saida = {
                "type": "message",
                "id": f"msg_{numero}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": json.dumps(DADOS), "annotations": []}],
            }
        else:
            nome, argumentos = _ferramenta(nomes, buscou)
            saida = {
                "type": "function_call",
                "id": f"fc_{numero}",
                "call_id": f"call_{numero}",
                "name": nome,
                "arguments": json.dumps(argumentos),
                "status": "completed",
            }
        return {
            "id": f"resp_{numero}",
            "object": "response",
            "created_at": 1,
            "model": corpo["model"],
            "status": "completed",
            "output": [saida],
            "parallel_tool_calls": True,
            "tool_choice": corpo.get("tool_choice", "auto"),
            "tools": [],
            "service_tier": corpo.get("service_tier", "default"),
            "usage": {
                "input_tokens": 5,
                "output_tokens": 2,
                "total_tokens": 7,
                "input_tokens_details": {"cached_tokens": 3},
                "output_tokens_details": {"reasoning_tokens": 1},
            },
        }

    @staticmethod
    def _chat(corpo, numero):
        buscou = any(mensagem["role"] == "tool" for mensagem in corpo["messages"])
        nomes = [tool["function"]["name"] for tool in corpo.get("tools", [])]
        if "response_format" in corpo:
            mensagem = {"role": "assistant", "content": json.dumps(DADOS)}
        else:
            nome, argumentos = _ferramenta(nomes, buscou)
            mensagem = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{numero}",
                        "type": "function",
                        "function": {"name": nome, "arguments": json.dumps(argumentos)},
                    }
                ],
            }
        return {
            "id": f"chat_{numero}",
            "object": "chat.completion",
            "created": 1,
            "model": corpo["model"],
            "service_tier": corpo.get("service_tier", "default"),
            "choices": [{"index": 0, "message": mensagem, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "total_tokens": 7,
                "prompt_tokens_details": {"cached_tokens": 3},
                "completion_tokens_details": {"reasoning_tokens": 1},
            },
        }


@pytest.fixture
def servidor():
    return _Servidor()


def _tavily_sem_rede(monkeypatch):
    """Tavily sem rede, com um resultado."""
    tavily = pytest.importorskip("langchain_tavily")
    monkeypatch.setenv("TAVILY_API_KEY", "chave-falsa")
    monkeypatch.setattr(
        tavily.TavilySearch,
        "_run",
        lambda self, *a, **k: {"results": [{"title": "t", "url": "u", "content": "c"}]},
    )


@pytest.fixture
def busca(monkeypatch):
    _tavily_sem_rede(monkeypatch)


@pytest.fixture(params=[False, True], ids=["direta", "busca"])
def com_busca(request, monkeypatch):
    """A chamada direta, ou o agente com a Tavily sem rede."""
    if request.param:
        _tavily_sem_rede(monkeypatch)
    return request.param


def _config(provider, model, model_kwargs, *, busca=False, api_key=None):
    config = LLMConfig(
        model=model,
        provider=provider,
        api_key=api_key,
        max_retries=1,
        base_delay=0.0,
        max_delay=0.0,
        rate_limit_delay=0.0,
        model_kwargs=model_kwargs,
        search_config=SearchConfig(enabled=True) if busca else None,
        # A chave que o core calcula para toda execução.
        prompt_cache_key="dataframeit-chave",
    )
    return with_shared_chat_model(config)


def _extrai(config):
    """A extração da linha: pelo agente de busca, ou pela chamada direta."""
    if config.search_config is not None:
        return call_agent("o texto", Resposta, TEMPLATE, config)
    return call_langchain("o texto", Resposta, TEMPLATE, config)


def _azure(servidor, credencial, **extra):
    return {
        "azure_endpoint": RECURSO,
        "azure_deployment": "meu-deployment",
        "api_version": VERSAO,
        "http_client": servidor.cliente(),
        **credencial,
        **extra,
    }


CHAVE = {"api_key": "chave-azure"}
ENTRA = {"azure_ad_token_provider": lambda: "token-do-entra"}
CREDENCIAIS = pytest.mark.parametrize(
    ("credencial", "cabecalho"),
    [(CHAVE, ("api-key", "chave-azure")), (ENTRA, ("authorization", "Bearer token-do-entra"))],
    ids=["chave", "entra"],
)


# =============================================================================
# Azure OpenAI (provider="azure_openai")
# =============================================================================


@CREDENCIAIS
def test_chamada_direta_vai_ao_deployment_com_json_schema(servidor, credencial, cabecalho):
    config = _config("azure_openai", "gpt-6-luna", _azure(servidor, credencial))

    resultado = _extrai(config)

    assert resultado["data"] == DADOS
    assert resultado["usage"] == {
        "input_tokens": 5,
        "cached_input_tokens": 3,
        "output_tokens": 2,
        "total_tokens": 7,
        "reasoning_tokens": 1,
    }
    ((url, cabecalhos, corpo),) = servidor.pedidos
    assert url == (
        f"{RECURSO}openai/deployments/meu-deployment/chat/completions?api-version={VERSAO}"
    )
    nome, valor = cabecalho
    assert cabecalhos[nome] == valor
    assert corpo["response_format"]["type"] == "json_schema"
    # O Azure fica sem parâmetros de cache (ver CONTRIBUTING).
    assert "prompt_cache" not in str(corpo)


@CREDENCIAIS
def test_agente_vai_pela_responses_api_com_o_deployment_no_model(
    servidor, busca, credencial, cabecalho
):
    """O langchain-openai 1.8 manda o GPT-6 com ferramentas à Responses API.

    Nela o ``model`` do corpo escolhe o deployment, e o nome do modelo não o
    acharia. ``use_responses_api`` fixa a API em todas as versões da integração.
    """
    model_kwargs = _azure(servidor, credencial, use_responses_api=True)
    config = _config("azure_openai", "gpt-6-luna", model_kwargs, busca=True)

    resultado = _extrai(config)

    assert resultado["data"] == DADOS
    assert resultado["usage"]["input_tokens"] == 10
    assert resultado["usage"]["cached_input_tokens"] == 6
    assert resultado["usage"]["search_count"] == 1
    assert len(servidor.pedidos) == 2
    nome, valor = cabecalho
    for url, cabecalhos, corpo in servidor.pedidos:
        assert url == f"{RECURSO}openai/responses?api-version={VERSAO}"
        assert cabecalhos[nome] == valor
        assert corpo["model"] == "meu-deployment"
        assert corpo["tool_choice"] == "required"
        assert "prompt_cache" not in str(corpo)
    assert [tool["name"] for tool in servidor.pedidos[0][2]["tools"]] == [
        "tavily_search",
        "Resposta",
    ]


def test_responses_api_pedida_na_chamada_direta_leva_o_deployment_e_o_extra_body(servidor):
    model_kwargs = _azure(servidor, CHAVE, use_responses_api=True, extra_body={"store": False})
    config = _config("azure_openai", "gpt-6-luna", model_kwargs)

    assert _extrai(config)["data"] == DADOS

    ((url, _, corpo),) = servidor.pedidos
    assert url == f"{RECURSO}openai/responses?api-version={VERSAO}"
    assert corpo["model"] == "meu-deployment"
    assert corpo["text"]["format"]["type"] == "json_schema"
    assert corpo["store"] is False
    assert model_kwargs["extra_body"] == {"store": False}


@pytest.mark.parametrize("responses", [False, True], ids=["chat", "responses"])
@pytest.mark.parametrize("caminho", ["azure_openai", "v1"])
def test_opcoes_de_cache_do_usuario_marcam_a_parte_fixa(servidor, com_busca, caminho, responses):
    """O nome do deployment não diz o modelo: o breakpoint depende das opções do usuário."""
    opcoes = {"mode": "implicit" if com_busca else "explicit"}
    extra = {"use_responses_api": responses, "prompt_cache_options": opcoes}
    if caminho == "azure_openai":
        config = _config(
            "azure_openai", "gpt-6-luna", _azure(servidor, CHAVE, **extra), busca=com_busca
        )
    else:
        model_kwargs = {"base_url": V1, "http_client": servidor.cliente(), **extra}
        config = _config("openai", "meu-deployment", model_kwargs, busca=com_busca, api_key="k")

    assert _extrai(config)["data"] == DADOS

    assert len(servidor.pedidos) == (2 if com_busca else 1)
    for _, _, corpo in servidor.pedidos:
        assert corpo["prompt_cache_options"] == opcoes
        mensagem = corpo["input" if responses else "messages"][0]
        fixo, texto = mensagem["content"]
        assert fixo["prompt_cache_breakpoint"] == {"mode": "explicit"}
        assert fixo["text"] + texto["text"] == TEMPLATE.replace("{texto}", "o texto")
        assert "prompt_cache_breakpoint" not in texto


def test_deployment_no_corpo_nao_muda_o_que_o_langchain_tira_pelo_modelo(servidor):
    # O langchain-openai tira temperature do GPT-5 na Responses API olhando o
    # model do corpo; com o deployment no lugar do ID, ela iria ao Azure.
    config = _config(
        "azure_openai", "gpt-5.5", _azure(servidor, CHAVE, use_responses_api=True, temperature=1)
    )

    assert _extrai(config)["data"] == DADOS

    ((_, _, corpo),) = servidor.pedidos
    assert corpo["model"] == "meu-deployment"
    assert "temperature" not in corpo


def test_sem_azure_deployment_o_model_e_o_deployment(servidor):
    """Sem ``azure_deployment``, o SDK usa o ``model`` como deployment, e nada muda."""
    model_kwargs = _azure(servidor, CHAVE, use_responses_api=True)
    del model_kwargs["azure_deployment"]
    config = _config("azure_openai", "meu-deployment", model_kwargs)

    _extrai(config)

    ((_, _, corpo),) = servidor.pedidos
    assert corpo["model"] == "meu-deployment"


# =============================================================================
# Endpoint v1 (provider="openai" com base_url do Azure)
# =============================================================================


@pytest.mark.parametrize("responses", [False, True])
def test_endpoint_v1_com_chave_vai_sem_versao_e_com_bearer(servidor, com_busca, responses):
    model_kwargs = {
        "base_url": V1,
        "use_responses_api": responses,
        "http_client": servidor.cliente(),
    }
    config = _config("openai", "gpt-6-luna", model_kwargs, busca=com_busca, api_key="chave-azure")

    resultado = _extrai(config)

    assert resultado["data"] == DADOS
    caminho = "responses" if responses else "chat/completions"
    for url, cabecalhos, corpo in servidor.pedidos:
        assert url == V1 + caminho
        assert cabecalhos["authorization"] == "Bearer chave-azure"
        assert corpo["model"] == "gpt-6-luna"
        # A chave e o breakpoint do cache só vão sozinhos a api.openai.com.
        assert "prompt_cache" not in str(corpo)


def test_endpoint_v1_com_token_do_entra_id_em_api_key(servidor):
    """O SDK da OpenAI aceita em ``api_key`` a função que devolve o token."""
    model_kwargs = {
        "base_url": V1,
        "api_key": lambda: "token-do-entra",
        "http_client": servidor.cliente(),
    }
    config = _config("openai", "gpt-6-luna", model_kwargs)

    assert _extrai(config)["data"] == DADOS

    ((_, cabecalhos, _),) = servidor.pedidos
    assert cabecalhos["authorization"] == "Bearer token-do-entra"


def test_outro_modelo_do_foundry_vai_pela_chat_completions_com_o_deployment(servidor, com_busca):
    """DeepSeek, Grok, Llama e Mistral do Foundry: o ``model`` é o nome do deployment."""
    model_kwargs = {"base_url": V1_FOUNDRY, "http_client": servidor.cliente()}
    config = _config("openai", "DeepSeek-V4", model_kwargs, busca=com_busca, api_key="chave")

    resultado = _extrai(config)

    assert resultado["data"] == DADOS
    for url, _, corpo in servidor.pedidos:
        assert url == V1_FOUNDRY + "chat/completions"
        assert corpo["model"] == "DeepSeek-V4"
    if com_busca:
        assert resultado["usage"]["search_count"] == 1
        assert all(corpo["tool_choice"] == "required" for _, _, corpo in servidor.pedidos)
    else:
        assert servidor.pedidos[0][2]["response_format"]["type"] == "json_schema"


# =============================================================================
# Tier de processamento (Flex e Priority)
# =============================================================================


@pytest.mark.parametrize("tier", ["flex", "priority"])
@pytest.mark.parametrize("responses", [False, True], ids=["chat", "responses"])
@pytest.mark.parametrize("caminho", ["azure_openai", "v1"])
def test_service_tier_vai_no_corpo_e_o_uso_conta_cache_e_raciocinio(
    servidor, com_busca, caminho, responses, tier
):
    """O langchain-openai renomeia os detalhes do uso com o tier (``flex_cache_read``)."""
    extra = {"service_tier": tier, "use_responses_api": responses}
    if caminho == "azure_openai":
        config = _config(
            "azure_openai", "gpt-6-luna", _azure(servidor, CHAVE, **extra), busca=com_busca
        )
    else:
        model_kwargs = {"base_url": V1, "http_client": servidor.cliente(), **extra}
        config = _config(
            "openai", "meu-deployment", model_kwargs, busca=com_busca, api_key="chave-azure"
        )

    resultado = _extrai(config)

    chamadas = 2 if com_busca else 1
    assert [corpo["service_tier"] for _, _, corpo in servidor.pedidos] == [tier] * chamadas
    assert resultado["usage"]["input_tokens"] == 5 * chamadas
    assert resultado["usage"]["cached_input_tokens"] == 3 * chamadas
    assert resultado["usage"]["reasoning_tokens"] == chamadas


# =============================================================================
# Outros modelos do Foundry pelo langchain-azure-ai (provider="azure_ai")
# =============================================================================


def test_azure_ai_vai_ao_endpoint_v1_com_a_credencial(servidor, com_busca):
    """O ``AzureAIOpenAIApiChatModel`` é um ``ChatOpenAI`` no endpoint v1 do Foundry.

    O langchain-azure-ai não está nos extras: o teste roda onde ele está instalado.
    """
    pytest.importorskip("langchain_azure_ai")
    model_kwargs = {
        "endpoint": V1_FOUNDRY.rstrip("/"),
        "credential": "chave-azure",
        "http_client": servidor.cliente(),
    }
    config = _config("azure_ai", "DeepSeek-V4", model_kwargs, busca=com_busca)

    resultado = _extrai(config)

    assert resultado["data"] == DADOS
    for url, cabecalhos, corpo in servidor.pedidos:
        assert url == V1_FOUNDRY + "chat/completions"
        assert cabecalhos["authorization"] == "Bearer chave-azure"
        assert corpo["model"] == "DeepSeek-V4"
        assert "prompt_cache_key" not in corpo
