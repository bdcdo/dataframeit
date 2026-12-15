"""O Claude pelo Bedrock e pelo Vertex AI segue a regra da saída estruturada da Anthropic.

Os testes montam o corpo real do langchain-aws e do langchain-google-vertexai,
sem rede: o cliente do boto3 e o do SDK da Anthropic são interceptados antes do
envio. As integrações vêm do grupo de dependências ``claude-cloud``.
"""

import json
import sys
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel

from dataframeit import dataframeit
from dataframeit.agent import build_search_agent
from dataframeit.errors import get_friendly_error_message, validate_provider_dependencies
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


def _interceptar(monkeypatch, *respostas):
    """Guarda o corpo de cada chamada; sem ``respostas``, interrompe antes da rede.

    O ChatBedrockConverse e o ChatBedrock chamam o boto3, que devolve as
    ``respostas`` em ordem; os derivados do ChatAnthropic passam por
    ``_create``; o ChatAnthropicVertex, pelo SDK.
    """
    corpos: list[dict[str, Any]] = []
    fila = iter(respostas)

    def boto(self, operacao, params):
        if "body" in params:
            params = {**params, "body": json.loads(params["body"])}
        corpos.append(params.get("body", params))
        return next(fila) if respostas else _interromper()

    def guardar(payload):
        corpos.append(payload)
        _interromper()

    monkeypatch.setattr(botocore_client.BaseClient, "_make_api_call", boto)
    monkeypatch.setattr(ChatAnthropic, "_create", lambda self, payload: guardar(payload))
    monkeypatch.setattr(Messages, "create", lambda self, **payload: guardar(payload))
    return corpos


def _interromper():
    raise _Enviado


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


def _sistema(corpo):
    """A mensagem de sistema do corpo, na Messages API ou no Converse, como texto."""
    return json.dumps(corpo.get("system"), ensure_ascii=False)


ARN = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc"
# O Claude por cada provider e classe, com e sem raciocínio na configuração.
CLAUDE = [
    ("anthropic_bedrock", "global.anthropic.claude-sonnet-5", {}),
    ("anthropic_bedrock", "us.anthropic.claude-opus-4-5-20251101-v1:0", {}),
    ("anthropic_bedrock", "us.anthropic.claude-opus-5-5", {}),
    ("anthropic_bedrock", "global.anthropic.claude-sonnet-5", {"reasoning_effort": "high"}),
    ("anthropic_bedrock", ARN, {}),
    ("bedrock_mantle_anthropic", "anthropic.claude-sonnet-5", {}),
    ("bedrock_mantle_anthropic", "anthropic.claude-mythos-5-1", {}),
    ("bedrock_converse", "global.anthropic.claude-sonnet-5", {}),
    ("bedrock_converse", "global.anthropic.claude-mythos-5-1", {}),
    ("bedrock_converse", "us.anthropic.claude-opus-5-5", {}),
    (
        "bedrock_converse",
        "global.anthropic.claude-sonnet-5",
        {"additional_model_request_fields": {"thinking": {"type": "adaptive"}}},
    ),
    # Perfil de inferência de aplicação: o langchain-aws exige o fornecedor, e
    # o base_model_id evita a consulta do perfil na criação do modelo.
    (
        "bedrock_converse",
        ARN,
        {"provider": "anthropic", "base_model_id": "anthropic.claude-opus-5-5"},
    ),
    ("bedrock", "global.anthropic.claude-sonnet-5", {}),
    ("bedrock", "global.anthropic.claude-fable-5-2", {}),
    ("google_anthropic_vertex", "claude-sonnet-5", VERTEX),
    ("google_anthropic_vertex", "claude-opus-4-5@20251101", VERTEX),
    ("google_anthropic_vertex", "claude-opus-5-5", VERTEX),
    (
        "google_anthropic_vertex",
        "claude-sonnet-5",
        {**VERTEX, "model_kwargs": {"thinking": {"type": "adaptive"}}},
    ),
]
CASOS = [pytest.param(*caso, id=f"{caso[0]}-{caso[1]}-{sorted(caso[2])}") for caso in CLAUDE]
DERIVADOS_DO_CHAT_ANTHROPIC = {"anthropic_bedrock", "bedrock_mantle_anthropic"}
# Nos derivados do ChatAnthropic, a saída nativa depende do perfil do
# langchain-aws, que não tem o Mythos 5.1 nem o ARN.
SEM_PERFIL_NO_LANGCHAIN_AWS = {"anthropic.claude-mythos-5-1", ARN}


@pytest.mark.parametrize(("provider", "model", "model_kwargs"), CASOS)
def test_claude_nunca_forca_a_ferramenta(provider, model, model_kwargs):
    assert forces_tool_choice(chat_model(_config(provider, model, model_kwargs))) is False


@pytest.mark.parametrize(("provider", "model", "model_kwargs"), CASOS)
def test_chamada_direta_fora_da_saida_nativa(monkeypatch, provider, model, model_kwargs):
    config = _config(provider, model, model_kwargs)
    corpo = _corpo(monkeypatch, build_structured_llm(ComDict, config), "oi")

    assert _ferramentas(corpo) == ["ComDict"]
    assert _escolha(corpo) is None
    assert _sistema(corpo).count("`ComDict`") == 1
    # O output_config pode levar o esforço, mas não o formato da resposta.
    assert "format" not in corpo.get("output_config", {})
    assert "outputConfig" not in corpo


@pytest.mark.parametrize(("provider", "model", "model_kwargs"), CASOS)
def test_agente_fora_da_saida_nativa(monkeypatch, provider, model, model_kwargs):
    """O agente só busca, e a resposta sai da chamada final, sem ferramenta forçada."""
    pytest.importorskip("langchain_tavily")
    config = _config(provider, model, model_kwargs, search=True)
    built = build_search_agent(ComDict, config)
    corpo = _corpo(monkeypatch, built.agent, {"messages": [("human", "oi")]})

    assert _ferramentas(corpo) == ["tavily_search"]
    assert _escolha(corpo) is None
    final = _corpo(monkeypatch, built.final_answer, "oi")
    assert _ferramentas(final) == ["ComDict"]
    assert _escolha(final) is None
    assert _sistema(final).count("`ComDict`") == 1


@pytest.mark.parametrize(("provider", "model", "model_kwargs"), CASOS)
def test_saida_nativa_so_nos_derivados_do_chat_anthropic(
    monkeypatch, provider, model, model_kwargs
):
    config = _config(provider, model, model_kwargs)
    corpo = _corpo(monkeypatch, build_structured_llm(Resposta, config), "oi")

    if provider in DERIVADOS_DO_CHAT_ANTHROPIC and model not in SEM_PERFIL_NO_LANGCHAIN_AWS:
        assert corpo["output_config"]["format"]["type"] == "json_schema"
        assert "tools" not in corpo
        assert "tool_choice" not in corpo
    else:
        # O Converse, o Vertex e o modelo do Bedrock sem a saída estruturada
        # no perfil respondem pela ferramenta, sem forçá-la.
        assert _ferramentas(corpo) == ["Resposta"]
        assert _escolha(corpo) is None


@pytest.mark.parametrize("provider", sorted(DERIVADOS_DO_CHAT_ANTHROPIC))
def test_agente_dos_derivados_usa_a_saida_nativa(monkeypatch, provider):
    pytest.importorskip("langchain_tavily")
    config = _config(provider, "anthropic.claude-opus-5-5", search=True)
    corpo = _corpo(monkeypatch, build_search_agent(Resposta, config).agent, {"messages": []})

    assert _ferramentas(corpo) == ["tavily_search"]
    assert "tool_choice" not in corpo
    assert corpo["output_config"]["format"]["type"] == "json_schema"


@pytest.mark.parametrize(
    "model", ["anthropic.claude-3-5-sonnet-20240620-v1:0", "us.anthropic.claude-sonnet-4-5-v1:0"]
)
def test_modelo_do_bedrock_sem_saida_estruturada_responde_pela_ferramenta(monkeypatch, model):
    """O Bedrock ainda serve modelos que recusariam o output_config.format."""
    corpo = _corpo(
        monkeypatch, build_structured_llm(Resposta, _config("anthropic_bedrock", model)), "oi"
    )

    assert "output_config" not in corpo
    assert _ferramentas(corpo) == ["Resposta"]


@pytest.mark.parametrize(
    "provider", ["anthropic_bedrock", "bedrock_mantle_anthropic", "google_anthropic_vertex"]
)
def test_dependencias_do_provider_sao_reconhecidas(provider):
    validate_provider_dependencies(provider)


@pytest.mark.parametrize(
    ("provider", "modulo"),
    [
        ("anthropic_bedrock", "langchain_anthropic"),
        ("bedrock_mantle_anthropic", "langchain_anthropic"),
        ("google_anthropic_vertex", "anthropic"),
    ],
)
def test_provider_sem_o_extra_anthropic_e_recusado_antes_da_primeira_linha(
    monkeypatch, provider, modulo
):
    """Com a integração instalada sem o extra anthropic, toda linha falharia."""
    monkeypatch.setitem(sys.modules, modulo, None)

    with pytest.raises(ImportError, match=r'pip install "[a-z-]+\[anthropic\]"'):
        validate_provider_dependencies(provider)


def test_dataframeit_com_o_claude_no_bedrock(monkeypatch):
    """A execução inteira, da validação do provider à resposta nativa."""
    corpos = []

    def generate(self, messages, *args, **kwargs):
        corpos.append(self._get_request_payload(messages, **kwargs))
        mensagem = AIMessage(content='{"campo": "x"}')
        return ChatResult(generations=[ChatGeneration(message=mensagem)])

    monkeypatch.setattr(ChatAnthropic, "_generate", generate)
    resultado = dataframeit(
        ["a", "b"],
        Resposta,
        TEMPLATE,
        provider="anthropic_bedrock",
        model="global.anthropic.claude-sonnet-5",
        model_kwargs={"region_name": "sa-east-1"},
    )

    assert list(resultado["campo"]) == ["x", "x"]
    assert corpos[0]["output_config"]["format"]["type"] == "json_schema"
    assert corpos[0]["messages"][0]["content"][0]["cache_control"] == MARCA


@pytest.mark.parametrize(
    ("provider", "model"),
    [("bedrock_converse", "us.amazon.nova-pro-v1:0"), ("bedrock", "meta.llama3-70b-instruct-v1:0")],
)
def test_modelo_que_nao_e_o_claude_segue_o_padrao_da_integracao(provider, model):
    """No Bedrock, o Nova e o Llama não passam pela regra do Claude."""
    assert forces_tool_choice(chat_model(_config(provider, model))) is True


def test_converse_forca_a_ferramenta_fora_do_claude(monkeypatch):
    config = _config("bedrock_converse", "us.amazon.nova-pro-v1:0")
    corpo = _corpo(monkeypatch, build_structured_llm(ComDict, config), "oi")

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
    corpos = _interceptar(
        monkeypatch,
        _resposta_do_converse([{"text": "Não sei."}]),
        _resposta_do_converse(
            [{"toolUse": {"toolUseId": "t1", "name": "ComDict", "input": {"contagem": {}}}}]
        ),
    )
    config = _config("bedrock_converse", "us.anthropic.claude-opus-5-5")
    config.max_retries = 2

    with pytest.warns(UserWarning, match="Tentativa 1/2"):
        resultado = call_langchain("o texto", ComDict, TEMPLATE, config)

    assert resultado["data"] == {"contagem": {}}
    textos = [bloco.get("text", "") for bloco in corpos[1]["messages"][-1]["content"]]
    assert "não passou na validação do esquema" in "".join(textos)
    assert corpos[1]["messages"][1]["content"] == [{"text": "Não sei."}]


def test_converse_tira_o_raciocinio_do_historico_da_chamada_final(monkeypatch):
    """O Converse guarda o raciocínio do Claude em blocos ``reasoning_content``, com assinatura."""
    from langchain_core.messages import HumanMessage, ToolMessage  # noqa: PLC0415

    from dataframeit.agent import _without_thinking  # noqa: PLC0415

    config = _config("bedrock_converse", "us.anthropic.claude-opus-5-5")
    _interceptar(
        monkeypatch,
        _resposta_do_converse(
            [
                {"reasoningContent": {"reasoningText": {"text": "penso", "signature": "sig"}}},
                {"toolUse": {"toolUseId": "t1", "name": "tavily_search", "input": {"query": "x"}}},
            ]
        ),
    )
    busca = chat_model(config).invoke("oi")
    historico = _without_thinking(
        [HumanMessage("oi"), busca, ToolMessage("resultado", tool_call_id="t1")]
    )
    corpo = _corpo(monkeypatch, build_structured_llm(ComDict, config), historico)

    assert "reasoningContent" not in json.dumps(corpo["messages"])
    assert corpo["messages"][1]["content"] == [
        {"toolUse": {"toolUseId": "t1", "name": "tavily_search", "input": {"query": "x"}}}
    ]


@pytest.mark.parametrize("provider", ["bedrock", "bedrock_converse"])
def test_403_do_boto_sai_na_caixa_da_iam_da_aws(provider):
    """O langchain-aws repassa o ClientError do botocore, que guarda o status num dict."""
    from botocore.exceptions import ClientError  # noqa: PLC0415

    erro = ClientError(
        {
            "Error": {
                "Code": "AccessDeniedException",
                "Message": "User: arn:aws:iam::1:user/x is not authorized to perform: "
                "bedrock:InvokeModel",
            },
            "ResponseMetadata": {"HTTPStatusCode": 403},
        },
        "Converse",
    )

    caixa = get_friendly_error_message(erro, provider)

    assert "A AWS recusou o acesso ao modelo" in caixa
    assert "bedrock:InvokeModel" in caixa
