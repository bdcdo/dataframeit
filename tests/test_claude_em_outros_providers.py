"""O Claude pelo Bedrock e pelo Vertex AI segue a regra da saída estruturada da Anthropic.

Os testes montam o corpo real do langchain-aws e do langchain-google-vertexai,
sem rede: o cliente do boto3 e o do SDK da Anthropic são interceptados antes do
envio. As integrações vêm do grupo de dependências ``claude-cloud``.
"""

import json
import sys
from typing import Any

import pytest
from pydantic import BaseModel

from dataframeit.agent import build_search_agent
from dataframeit.llm import (
    LLMConfig,
    SearchConfig,
    build_structured_llm,
    call_langchain,
    chat_model,
    forces_tool_choice,
    marks_prompt_cache,
    prompt_content,
)

pytest.importorskip("langchain_aws")
pytest.importorskip("langchain_google_vertexai")
botocore_client = pytest.importorskip("botocore.client")
ChatAnthropic = pytest.importorskip("langchain_anthropic").ChatAnthropic
from anthropic.resources.messages import Messages  # noqa: E402

TEMPLATE = "Instruções fixas.\n\nTexto a analisar:\n{texto}"
MARCA = {"type": "ephemeral"}
VERTEX = {"project": "projeto", "location": "us-east5"}


class Resposta(BaseModel):
    campo: str


class ComDict(BaseModel):
    """Fora da saída nativa: a resposta vem pela ferramenta."""

    contagem: dict[str, int]


@pytest.fixture(autouse=True)
def _credenciais(monkeypatch):
    for nome, valor in {
        "AWS_ACCESS_KEY_ID": "chave-falsa",
        "AWS_SECRET_ACCESS_KEY": "segredo-falso",
        "AWS_DEFAULT_REGION": "us-east-1",
        "TAVILY_API_KEY": "chave-falsa",
    }.items():
        monkeypatch.setenv(nome, valor)


def _config(provider, model, model_kwargs=None, search=False):
    return LLMConfig(
        model=model,
        provider=provider,
        api_key=None,
        max_retries=1,
        base_delay=0.0,
        max_delay=0.0,
        rate_limit_delay=0.0,
        model_kwargs=model_kwargs or {},
        search_config=SearchConfig(enabled=True) if search else None,
    )


class _Enviado(Exception):
    """Interrompe a chamada depois de montado o corpo, antes da rede."""


def _interceptar(monkeypatch, resposta=None):
    """Guarda o corpo de cada chamada; sem ``resposta``, interrompe antes da rede.

    O ChatBedrockConverse e o ChatBedrock chamam o boto3; os derivados do
    ChatAnthropic passam por ``_create``; o ChatAnthropicVertex, pelo SDK.
    """
    corpos: list[dict[str, Any]] = []

    def boto(self, operacao, params):
        if "body" in params:
            params = {**params, "body": json.loads(params["body"])}
        corpos.append(params.get("body", params))
        if resposta is None:
            raise _Enviado
        return resposta

    def guardar(payload):
        corpos.append(payload)
        raise _Enviado

    monkeypatch.setattr(botocore_client.BaseClient, "_make_api_call", boto)
    monkeypatch.setattr(ChatAnthropic, "_create", lambda self, payload: guardar(payload))
    monkeypatch.setattr(Messages, "create", lambda self, **payload: guardar(payload))
    return corpos


def _corpo(monkeypatch, runnable, entrada):
    corpos = _interceptar(monkeypatch)
    with pytest.raises(_Enviado):
        runnable.invoke(entrada)
    return corpos[0]


def _escolha(corpo):
    """A escolha de ferramenta do corpo, na Messages API ou no Converse; None se livre."""
    if "toolConfig" in corpo:
        return corpo["toolConfig"].get("toolChoice")
    return corpo.get("tool_choice")


def _ferramentas(corpo):
    if "toolConfig" in corpo:
        return [tool["toolSpec"]["name"] for tool in corpo["toolConfig"]["tools"]]
    return [tool["name"] for tool in corpo.get("tools", ())]


# Providers, IDs e configurações. Cada caso diz se a ferramenta da resposta é
# forçada; os derivados do ChatAnthropic usam a saída nativa quando o esquema
# cabe nela.
FORCA = [
    ("anthropic_bedrock", "global.anthropic.claude-sonnet-5", {}),
    ("anthropic_bedrock", "us.anthropic.claude-opus-4-5-20251101-v1:0", {}),
    ("bedrock_mantle_anthropic", "anthropic.claude-sonnet-5", {}),
    ("bedrock_converse", "global.anthropic.claude-sonnet-5", {}),
    ("bedrock", "global.anthropic.claude-sonnet-5", {}),
    ("google_anthropic_vertex", "claude-sonnet-5", VERTEX),
    ("google_anthropic_vertex", "claude-opus-4-5@20251101", VERTEX),
]
NAO_FORCA = [
    # Recusam a ferramenta forçada com 400, inclusive o Mythos 5.1, que a
    # lista do langchain-aws não tem.
    ("anthropic_bedrock", "us.anthropic.claude-opus-5-5", {}),
    ("bedrock_mantle_anthropic", "anthropic.claude-mythos-5-1", {}),
    ("bedrock_converse", "global.anthropic.claude-mythos-5-1", {}),
    ("bedrock_converse", "us.anthropic.claude-opus-5-5", {}),
    ("bedrock", "global.anthropic.claude-fable-5-2", {}),
    ("google_anthropic_vertex", "claude-opus-5-5", VERTEX),
    ("google_anthropic_vertex", "claude-mythos-5-1", VERTEX),
    # Thinking ligado, explícito ou a partir do esforço.
    ("anthropic_bedrock", "global.anthropic.claude-sonnet-5", {"reasoning_effort": "high"}),
    ("bedrock_converse", "global.anthropic.claude-sonnet-5", {"reasoning_effort": "high"}),
    (
        "bedrock_converse",
        "global.anthropic.claude-sonnet-5",
        {"additional_model_request_fields": {"thinking": {"type": "adaptive"}}},
    ),
    (
        "bedrock",
        "global.anthropic.claude-sonnet-5",
        {"model_kwargs": {"thinking": {"type": "adaptive"}}},
    ),
    (
        "google_anthropic_vertex",
        "claude-sonnet-5",
        {**VERTEX, "model_kwargs": {"thinking": {"type": "adaptive"}}},
    ),
    # Perfil de inferência de aplicação: o modelo vem do base_model_id.
    (
        "bedrock_converse",
        "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc",
        {"base_model_id": "anthropic.claude-opus-5-5", "provider": "anthropic"},
    ),
    # Nome sem perfil em nenhuma integração.
    ("anthropic_bedrock", "arn:aws:bedrock:us-east-1:123456789012:inference-profile/xyz", {}),
]
CASOS = [pytest.param(*caso, True, id=f"forca-{caso[0]}-{caso[1]}") for caso in FORCA] + [
    pytest.param(*caso, False, id=f"livre-{caso[0]}-{caso[1]}-{sorted(caso[2])}")
    for caso in NAO_FORCA
]
DERIVADOS_DO_CHAT_ANTHROPIC = {"anthropic_bedrock", "bedrock_mantle_anthropic"}


@pytest.mark.parametrize(("provider", "model", "model_kwargs", "forca"), CASOS)
def test_regra_da_ferramenta_forcada(provider, model, model_kwargs, forca):
    assert forces_tool_choice(_config(provider, model, model_kwargs)) is forca


@pytest.mark.parametrize(("provider", "model", "model_kwargs", "forca"), CASOS)
def test_chamada_direta_fora_da_saida_nativa(monkeypatch, provider, model, model_kwargs, forca):
    config = _config(provider, model, model_kwargs)
    corpo = _corpo(monkeypatch, build_structured_llm(ComDict, config), "oi")

    assert _ferramentas(corpo) == ["ComDict"]
    assert (_escolha(corpo) is not None) is forca
    # O output_config pode levar o esforço, mas não o formato da resposta.
    assert "format" not in corpo.get("output_config", {})
    assert "outputConfig" not in corpo


@pytest.mark.parametrize(("provider", "model", "model_kwargs", "forca"), CASOS)
def test_agente_fora_da_saida_nativa(monkeypatch, provider, model, model_kwargs, forca):
    """Sem forçar, o agente só busca: a resposta sai da chamada final, sem ferramenta forçada."""
    pytest.importorskip("langchain_tavily")
    config = _config(provider, model, model_kwargs, search=True)
    built = build_search_agent(ComDict, config)
    corpo = _corpo(monkeypatch, built.agent, {"messages": [("human", "oi")]})

    if forca:
        assert _ferramentas(corpo) == ["tavily_search", "ComDict"]
        assert _escolha(corpo) in ({"type": "any"}, {"any": {}})
        assert built.final_answer is None
    else:
        assert _ferramentas(corpo) == ["tavily_search"]
        assert _escolha(corpo) is None
        final = _corpo(monkeypatch, built.final_answer, "oi")
        assert _ferramentas(final) == ["ComDict"]
        assert _escolha(final) is None


@pytest.mark.parametrize(("provider", "model", "model_kwargs", "forca"), CASOS)
def test_saida_nativa_so_nos_derivados_do_chat_anthropic(
    monkeypatch, provider, model, model_kwargs, forca
):
    config = _config(provider, model, model_kwargs)
    corpo = _corpo(monkeypatch, build_structured_llm(Resposta, config), "oi")

    if provider in DERIVADOS_DO_CHAT_ANTHROPIC:
        assert corpo["output_config"]["format"]["type"] == "json_schema"
        assert "tools" not in corpo
        assert "tool_choice" not in corpo
    else:
        # O Converse e o Vertex respondem pela ferramenta, forçada ou não.
        assert _ferramentas(corpo) == ["Resposta"]
        assert (_escolha(corpo) is not None) is forca


@pytest.mark.parametrize("provider", sorted(DERIVADOS_DO_CHAT_ANTHROPIC))
def test_agente_dos_derivados_usa_a_saida_nativa(monkeypatch, provider):
    pytest.importorskip("langchain_tavily")
    config = _config(provider, "anthropic.claude-opus-5-5", search=True)
    corpo = _corpo(monkeypatch, build_search_agent(Resposta, config).agent, {"messages": []})

    assert _ferramentas(corpo) == ["tavily_search"]
    assert "tool_choice" not in corpo
    assert corpo["output_config"]["format"]["type"] == "json_schema"


def test_sem_o_langchain_anthropic_vale_o_perfil_da_integracao(monkeypatch):
    """Quem usa só o Converse pode não ter o langchain-anthropic instalado."""
    monkeypatch.setitem(sys.modules, "langchain_anthropic", None)

    assert forces_tool_choice(_config("bedrock_converse", "global.anthropic.claude-sonnet-5"))
    # Sem perfil no langchain-aws nem o langchain-anthropic para conferir, o
    # Mythos 5.1 fica sem a ferramenta forçada.
    assert not forces_tool_choice(_config("bedrock_converse", "global.anthropic.claude-mythos-5-1"))


def test_modelo_que_nao_e_o_claude_segue_o_padrao_da_integracao(monkeypatch):
    """No Bedrock, o Nova não passa pela regra do Claude."""
    config = _config("bedrock_converse", "us.amazon.nova-pro-v1:0")
    corpo = _corpo(monkeypatch, build_structured_llm(ComDict, config), "oi")

    assert forces_tool_choice(config) is True
    assert _escolha(corpo) == {"tool": {"name": "ComDict"}}


# =============================================================================
# Cache de prompt
# =============================================================================


@pytest.mark.parametrize(
    ("provider", "model", "model_kwargs", "marca"),
    [
        ("anthropic_bedrock", "global.anthropic.claude-sonnet-5", {}, True),
        ("bedrock_mantle_anthropic", "anthropic.claude-sonnet-5", {}, True),
        ("google_anthropic_vertex", "claude-sonnet-5", VERTEX, True),
        # O Converse descarta o cache_control; ele marca o cache com cachePoint.
        ("bedrock_converse", "global.anthropic.claude-sonnet-5", {}, False),
        ("bedrock", "global.anthropic.claude-sonnet-5", {}, False),
    ],
)
def test_parte_fixa_marcada_para_o_cache(monkeypatch, provider, model, model_kwargs, marca):
    llm = chat_model(_config(provider, model, model_kwargs))
    blocos = prompt_content(TEMPLATE, "o texto", marks_cache=marks_prompt_cache(llm))
    corpo = _corpo(monkeypatch, llm, [("human", blocos)])

    assert marks_prompt_cache(llm) is marca
    assert ("cache_control" in json.dumps(corpo["messages"][0]["content"])) is marca


# =============================================================================
# Resposta pela ferramenta sem forçar
# =============================================================================


def _resposta_do_converse(conteudo):
    return {
        "output": {"message": {"role": "assistant", "content": conteudo}},
        "stopReason": "tool_use",
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
        "metrics": {"latencyMs": 1},
    }


def test_converse_le_a_resposta_da_ferramenta_sem_forcar(monkeypatch):
    resposta = _resposta_do_converse(
        [{"toolUse": {"toolUseId": "t1", "name": "ComDict", "input": {"contagem": {"a": 1}}}}]
    )
    corpos = _interceptar(monkeypatch, resposta)
    config = _config("bedrock_converse", "us.anthropic.claude-opus-5-5")

    resultado = call_langchain("o texto", ComDict, TEMPLATE, config)

    assert resultado["data"] == {"contagem": {"a": 1}}
    assert resultado["usage"]["input_tokens"] == 10
    assert _escolha(corpos[0]) is None


def test_converse_sem_a_ferramenta_volta_ao_modelo_com_o_pedido_de_correcao(monkeypatch):
    respostas = iter(
        [
            _resposta_do_converse([{"text": "Não sei."}]),
            _resposta_do_converse(
                [{"toolUse": {"toolUseId": "t1", "name": "ComDict", "input": {"contagem": {}}}}]
            ),
        ]
    )
    corpos: list[dict[str, Any]] = []

    def boto(self, operacao, params):
        corpos.append(params)
        return next(respostas)

    monkeypatch.setattr(botocore_client.BaseClient, "_make_api_call", boto)
    config = _config("bedrock_converse", "us.anthropic.claude-opus-5-5")
    config.max_retries = 2

    with pytest.warns(UserWarning, match="Tentativa 1/2"):
        resultado = call_langchain("o texto", ComDict, TEMPLATE, config)

    assert resultado["data"] == {"contagem": {}}
    textos = [bloco.get("text", "") for bloco in corpos[1]["messages"][-1]["content"]]
    assert "não passou na validação do esquema" in "".join(textos)
    assert corpos[1]["messages"][1]["content"] == [{"text": "Não sei."}]
