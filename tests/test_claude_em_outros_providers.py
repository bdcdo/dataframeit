"""O Claude pelo Bedrock e pelo Vertex AI segue a regra da saída estruturada da Anthropic.

Os testes montam o corpo real do langchain-aws e do langchain-google-vertexai,
sem rede: o cliente do boto3 e o do SDK da Anthropic são interceptados antes do
envio. As integrações vêm do grupo de dependências ``claude-cloud``.
"""

import importlib
import json
import sys
from typing import Any

import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel, Field

from dataframeit import dataframeit
from dataframeit.agent import build_search_agent
from dataframeit.errors import (
    ProviderUsageLimitError,
    get_friendly_error_message,
    is_rate_limit_error,
    is_recoverable_error,
    retry_with_backoff,
    validate_provider_dependencies,
)
from dataframeit.llm import (
    LLMConfig,
    SearchConfig,
    build_structured_llm,
    call_langchain,
    chat_model,
    forces_tool_choice,
    native_structured_output,
    prompt_cache_marker,
    prompt_content,
)

pytest.importorskip("langchain_aws")
pytest.importorskip("langchain_google_vertexai")
botocore_client = pytest.importorskip("botocore.client")
ClientError = pytest.importorskip("botocore.exceptions").ClientError
ChatAnthropic = pytest.importorskip("langchain_anthropic").ChatAnthropic
import anthropic  # noqa: E402
from anthropic.resources.messages import Messages  # noqa: E402
from anthropic.types import Message  # noqa: E402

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
    ``respostas`` em ordem, e levanta a que for exceção; os derivados do
    ChatAnthropic passam por ``_create``; o ChatAnthropicVertex, pelo SDK.
    """
    corpos: list[dict[str, Any]] = []
    fila = iter(respostas)

    def boto(self, operacao, params):
        if "body" in params:
            params = {**params, "body": json.loads(params["body"])}
        corpos.append(params.get("body", params))
        resposta = next(fila) if respostas else _interromper()
        if isinstance(resposta, Exception):
            raise resposta
        return resposta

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
# Classes com a saída nativa: os derivados do ChatAnthropic e o Converse.
PROVIDERS_COM_SAIDA_NATIVA = {"anthropic_bedrock", "bedrock_mantle_anthropic", "bedrock_converse"}
# A saída nativa depende do perfil que o langchain-aws dá ao ID, que não tem o
# Mythos 5.1. O ARN só tem perfil no Converse, pelo base_model_id.
SEM_PERFIL_NO_LANGCHAIN_AWS = {"mythos-5-1", "arn:aws"}


def _tem_perfil(provider, model):
    if provider == "bedrock_converse" and model == ARN:
        return True
    return not any(trecho in model for trecho in SEM_PERFIL_NO_LANGCHAIN_AWS)


def _saida_nativa(corpo):
    """O esquema da saída nativa do corpo, na Messages API ou no Converse; None sem ela."""
    if "outputConfig" in corpo:
        formato = corpo["outputConfig"]["textFormat"]
        assert formato["type"] == "json_schema"
        return json.loads(formato["structure"]["jsonSchema"]["schema"])
    formato = corpo.get("output_config", {}).get("format")
    if formato is None:
        return None
    assert formato["type"] == "json_schema"
    return formato["schema"]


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
def test_saida_nativa_onde_a_classe_e_o_modelo_a_aceitam(
    monkeypatch, provider, model, model_kwargs
):
    config = _config(provider, model, model_kwargs)
    corpo = _corpo(monkeypatch, build_structured_llm(Resposta, config), "oi")

    if provider in PROVIDERS_COM_SAIDA_NATIVA and _tem_perfil(provider, model):
        assert _saida_nativa(corpo)["properties"]["campo"]["type"] == "string"
        assert "tools" not in corpo
        assert "toolConfig" not in corpo
        assert "tool_choice" not in corpo
    else:
        # O Vertex, o ChatBedrock e o modelo do Bedrock sem a saída estruturada
        # no perfil respondem pela ferramenta, sem forçá-la.
        assert _saida_nativa(corpo) is None
        assert _ferramentas(corpo) == ["Resposta"]
        assert _escolha(corpo) is None


class Restrito(BaseModel):
    """Restrições de valor que a saída nativa não aceita e o Pydantic valida."""

    nota: int = Field(ge=0, le=10)
    sigla: str = Field(max_length=3)


@pytest.mark.parametrize("provider", sorted(PROVIDERS_COM_SAIDA_NATIVA))
def test_agente_usa_a_saida_nativa(monkeypatch, provider):
    pytest.importorskip("langchain_tavily")
    config = _config(provider, "us.anthropic.claude-opus-5-5", search=True)
    built = build_search_agent(Restrito, config)
    corpo = _corpo(monkeypatch, built.agent, {"messages": []})

    assert built.final_answer is None
    assert _ferramentas(corpo) == ["tavily_search"]
    assert _escolha(corpo) is None
    # O Converse recebe o esquema saneado, como o ChatAnthropic o manda.
    esquema = _saida_nativa(corpo)
    assert esquema["properties"]["nota"]["type"] == "integer"
    assert _sem_restricoes_de_valor(esquema)


def _sem_restricoes_de_valor(esquema):
    return not {"minimum", "maximum", "maxLength"} & set(json.dumps(esquema).split('"'))


def test_converse_manda_o_esquema_sem_as_restricoes_de_valor(monkeypatch):
    """O with_structured_output do langchain-aws mandaria o minimum e o maxLength, que a API recusa."""
    config = _config("bedrock_converse", "us.anthropic.claude-opus-5-5")
    corpo = _corpo(monkeypatch, build_structured_llm(Restrito, config), "oi")

    esquema = _saida_nativa(corpo)
    assert esquema["additionalProperties"] is False
    assert set(esquema["properties"]) == {"nota", "sigla"}
    assert _sem_restricoes_de_valor(esquema)
    assert corpo["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["name"] == "Restrito"


def _resposta_em_texto(texto):
    return _resposta_do_converse([{"text": texto}], "end_turn")


def test_converse_valida_a_saida_nativa_e_pede_a_correcao(monkeypatch):
    """As restrições que saíram do esquema continuam no Pydantic, com o pedido de correção."""
    corpos = _interceptar(
        monkeypatch,
        _resposta_em_texto('{"nota": 11, "sigla": "ABC"}'),
        _resposta_em_texto('{"nota": 9, "sigla": "ABC"}'),
    )
    config = _config("bedrock_converse", "us.anthropic.claude-opus-5-5")
    config.max_retries = 2

    with pytest.warns(UserWarning, match="Tentativa 1/2"):
        resultado = call_langchain("o texto", Restrito, TEMPLATE, config)

    assert resultado["data"] == {"nota": 9, "sigla": "ABC"}
    assert resultado["usage"]["input_tokens"] == 20
    assert corpos[1]["messages"][1]["content"] == [{"text": '{"nota": 11, "sigla": "ABC"}'}]
    assert "nota" in json.dumps(corpos[1]["messages"][-1]["content"], ensure_ascii=False)


def test_agente_no_converse_le_a_saida_nativa(monkeypatch):
    pytest.importorskip("langchain_tavily")
    from dataframeit.agent import call_agent  # noqa: PLC0415

    corpos = _interceptar(monkeypatch, _resposta_em_texto('{"nota": 3, "sigla": "AB"}'))
    config = _config("bedrock_converse", "us.anthropic.claude-opus-5-5", search=True)

    resultado = call_agent("o texto", Restrito, TEMPLATE, config)

    assert resultado["data"] == {"nota": 3, "sigla": "AB"}
    assert len(corpos) == 1


@pytest.mark.parametrize(
    "sdk",
    [
        # O langchain-aws sem o extra anthropic não instala o SDK.
        pytest.param(None, id="sem_o_sdk"),
        # Um SDK antigo, instalado por outro pacote, não tem o transform_schema.
        pytest.param(type(sys)("anthropic"), id="sem_transform_schema"),
    ],
)
def test_converse_sem_o_esquema_saneado_responde_pela_ferramenta(monkeypatch, sdk):
    """O esquema saneado da saída nativa vem do transform_schema do SDK da Anthropic."""
    monkeypatch.setitem(sys.modules, "anthropic", sdk)
    llm = chat_model(_config("bedrock_converse", "us.anthropic.claude-opus-5-5"))

    assert native_structured_output(Resposta, llm) is False


def test_converse_fora_do_claude_nao_usa_a_saida_nativa_do_claude():
    """O Nova segue o padrão da integração, com a ferramenta forçada."""
    llm = chat_model(_config("bedrock_converse", "us.amazon.nova-pro-v1:0"))

    assert native_structured_output(Resposta, llm) is False


# O Bedrock aceita só 12 campos opcionais na saída estruturada; a API da Anthropic, 24.
def _opcionais(n):
    """Modelo com ``n`` campos opcionais, sem união."""
    campos = [f"c{i}" for i in range(n)]
    return type(
        "Opcionais",
        (BaseModel,),
        {"__annotations__": dict.fromkeys(campos, int)} | dict.fromkeys(campos, 0),
    )


@pytest.mark.parametrize("provider", sorted(PROVIDERS_COM_SAIDA_NATIVA))
def test_bedrock_aceita_ate_doze_campos_opcionais(provider):
    llm = chat_model(_config(provider, "us.anthropic.claude-opus-5-5"))

    assert native_structured_output(_opcionais(12), llm) is True
    assert native_structured_output(_opcionais(13), llm) is False


def test_api_da_anthropic_aceita_mais_de_doze_campos_opcionais():
    llm = ChatAnthropic(model="claude-opus-5-5", api_key="chave-falsa")

    assert native_structured_output(_opcionais(13), llm) is True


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
        ("anthropic_bedrock", "global.anthropic.claude-sonnet-5", {}, "cache_control"),
        ("bedrock_mantle_anthropic", "anthropic.claude-sonnet-5", {}, "cache_control"),
        ("google_anthropic_vertex", "claude-sonnet-5", VERTEX, "cache_control"),
        # O ChatBedrock manda o corpo do InvokeModel, que é o da Messages API.
        ("bedrock", "global.anthropic.claude-sonnet-5", {}, "cache_control"),
        # Com beta_use_converse_api, o ChatBedrock delega ao Converse.
        (
            "bedrock",
            "global.anthropic.claude-sonnet-5",
            {"beta_use_converse_api": True},
            "cachePoint",
        ),
        # O Converse descarta o cache_control e repassa o bloco cachePoint.
        ("bedrock_converse", "global.anthropic.claude-sonnet-5", {}, "cachePoint"),
        (
            "bedrock_converse",
            ARN,
            {"provider": "anthropic", "base_model_id": "anthropic.claude-opus-5-5"},
            "cachePoint",
        ),
    ],
)
def test_parte_fixa_marcada_para_o_cache(monkeypatch, provider, model, model_kwargs, marca):
    llm = chat_model(_config(provider, model, model_kwargs))
    blocos = prompt_content(TEMPLATE, "o texto", cache=prompt_cache_marker(llm))
    corpo = _corpo(monkeypatch, llm, [("human", blocos)])

    assert prompt_cache_marker(llm) == marca
    conteudo = corpo["messages"][0]["content"]
    if marca == "cachePoint":
        assert conteudo == [
            {"text": "Instruções fixas.\n\nTexto a analisar:\n"},
            {"cachePoint": {"type": "default"}},
            {"text": "o texto"},
        ]
    else:
        assert conteudo[0]["cache_control"] == MARCA
        assert "cache_control" not in conteudo[1]


@pytest.mark.parametrize(
    ("provider", "model"),
    [("bedrock_converse", "us.amazon.nova-pro-v1:0"), ("bedrock", "meta.llama3-70b-instruct-v1:0")],
)
def test_modelo_que_nao_e_o_claude_nao_recebe_o_marcador_do_claude(provider, model):
    assert prompt_cache_marker(chat_model(_config(provider, model))) is None


# =============================================================================
# Resposta pela ferramenta sem forçar
# =============================================================================


def _resposta_do_converse(conteudo, motivo="tool_use"):
    return {
        "output": {"message": {"role": "assistant", "content": conteudo}},
        "stopReason": motivo,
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


def _client_error(codigo, status, mensagem="x"):
    """O ClientError do botocore, que o langchain-aws repassa e que guarda o status num dict."""
    return ClientError(
        {
            "Error": {"Code": codigo, "Message": mensagem},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        "Converse",
    )


@pytest.mark.parametrize("provider", ["bedrock", "bedrock_converse"])
def test_403_do_boto_sai_na_caixa_da_iam_da_aws(provider):
    erro = _client_error(
        "AccessDeniedException",
        403,
        "User: arn:aws:iam::1:user/x is not authorized to perform: bedrock:InvokeModel",
    )

    caixa = get_friendly_error_message(erro, provider)

    assert "A AWS recusou o acesso ao modelo" in caixa
    assert "bedrock:InvokeModel" in caixa


@pytest.mark.parametrize(
    ("codigo", "mensagem"),
    [
        ("ExpiredTokenException", "The security token included in the request is expired"),
        ("UnrecognizedClientException", "The security token included in the request is invalid."),
        (
            "InvalidSignatureException",
            "The request signature we calculated does not match the signature you provided.",
        ),
    ],
)
def test_403_de_credencial_da_aws_sai_na_caixa_das_credenciais(codigo, mensagem):
    """O token vencido e a chave secreta errada também vêm como 403, mas não são da IAM."""
    caixa = get_friendly_error_message(_client_error(codigo, 403, mensagem), "bedrock_converse")

    assert "Credenciais não configuradas" in caixa
    assert "aws configure" in caixa
    assert "política IAM" not in caixa


@pytest.mark.parametrize(
    ("codigo", "status", "recuperavel", "limite"),
    [
        ("AccessDeniedException", 403, False, False),
        ("ValidationException", 400, False, False),
        ("ThrottlingException", 429, True, True),
        ("ModelTimeoutException", 408, True, False),
        ("ServiceUnavailableException", 503, True, False),
    ],
)
def test_status_do_client_error_decide_a_tentativa(codigo, status, recuperavel, limite):
    """O 403 e o 400 do Bedrock não se repetem, e o 429 reduz os workers."""
    erro = _client_error(codigo, status)

    assert is_recoverable_error(erro) is recuperavel
    assert is_rate_limit_error(erro) is limite


# =============================================================================
# Cota da conta esgotada na AWS
# =============================================================================

# Os textos do ThrottlingException vêm de relatos de usuários (o re:Post da AWS e
# runbooks de terceiros): a documentação da AWS descreve a cota diária de tokens
# ("Cross-Model Max Tokens Per Day"), mas não o erro que ela devolve.
POR_DIA = "Too many tokens per day, please wait before trying again."
POR_MINUTO = "Too many requests, please wait before trying again."
# O texto do ServiceQuotaExceededException no modelo de serviço do botocore.
COTA_DE_SERVICO = "Your request exceeds the service quota for your account."


def _erro_do_sdk_da_anthropic(codigo, status, mensagem):
    """O erro que o SDK da Anthropic monta da resposta do Bedrock.

    O Bedrock devolve o código no cabeçalho x-amzn-errortype e o corpo com
    `message` no topo, sem o objeto `error` da API da Anthropic.
    """
    # O httpx2 nas versões novas do SDK, o httpx nas antigas. O nome montado
    # deixa o módulo sem tipo para o ty, que acusaria o atributo da outra versão.
    modulo = importlib.import_module(f"{anthropic.__name__}._exceptions")
    http = getattr(modulo, "httpx2", None) or modulo.httpx
    url = "https://bedrock-runtime.us-east-1.amazonaws.com/model/x/invoke"
    resposta = http.Response(
        status,
        headers={
            "x-amzn-errortype": f"{codigo}:http://internal.amazon.com/coral/com.amazon.bedrock/"
        },
        json={"message": mensagem},
        request=http.Request("POST", url),
    )
    classe = {400: anthropic.BadRequestError, 429: anthropic.RateLimitError}[status]
    return classe(f"Error code: {status}", response=resposta, body={"message": mensagem})


def _falha_sempre(erro):
    chamadas = []

    def func():
        chamadas.append(1)
        raise erro

    return chamadas, func


@pytest.mark.parametrize("fabrica", [_client_error, _erro_do_sdk_da_anthropic])
@pytest.mark.parametrize(
    ("codigo", "status", "mensagem", "detalhe"),
    [
        ("ServiceQuotaExceededException", 400, COTA_DE_SERVICO, "cota de serviço da conta"),
        ("ThrottlingException", 429, POR_DIA, "cota diária de tokens"),
    ],
)
def test_cota_da_conta_na_aws_interrompe_sem_nova_tentativa(
    fabrica, codigo, status, mensagem, detalhe
):
    """O botocore (bedrock, bedrock_converse) e o SDK da Anthropic (anthropic_bedrock e Mantle)."""
    erro = fabrica(codigo, status, mensagem)
    chamadas, func = _falha_sempre(erro)

    with pytest.raises(ProviderUsageLimitError, match=detalhe) as levantado:
        retry_with_backoff(func, max_retries=3, base_delay=0.0)

    assert len(chamadas) == 1
    assert levantado.value.__cause__ is erro
    assert levantado.value.status_code == status
    caixa = get_friendly_error_message(erro, "bedrock_converse")
    assert "COTA DE USO ESGOTADA" in caixa
    assert "LIMITE DE REQUISIÇÕES" not in caixa


@pytest.mark.parametrize("fabrica", [_client_error, _erro_do_sdk_da_anthropic])
def test_limite_por_minuto_da_aws_segue_com_nova_tentativa(fabrica):
    """O ThrottlingException sem "per day" passa quando a janela de um minuto vira."""
    erro = fabrica("ThrottlingException", 429, POR_MINUTO)
    chamadas, func = _falha_sempre(erro)

    with (
        pytest.warns(UserWarning, match=r"Tentativa 1/2 falhou"),
        pytest.raises(type(erro)),
    ):
        retry_with_backoff(func, max_retries=2, base_delay=0.0)

    assert len(chamadas) == 2
    assert is_rate_limit_error(erro) is True


def _linhas():
    return pd.DataFrame({"texto": ["a", "b", "c", "d"]})


def _confere_interrupcao(resultado):
    """A linha 1 foi processada; a da cota e as seguintes ficam sem status, para o resume."""
    status = resultado["_dataframeit_status"]
    assert status[0] == "processed"
    assert status[1:].isna().all()


@pytest.mark.parametrize(
    ("codigo", "status", "mensagem", "detalhe"),
    [
        ("ServiceQuotaExceededException", 400, COTA_DE_SERVICO, "cota de serviço"),
        ("ThrottlingException", 429, POR_DIA, "cota diária"),
    ],
)
def test_execucao_no_converse_para_na_cota_e_deixa_as_linhas_para_o_resume(
    monkeypatch, codigo, status, mensagem, detalhe
):
    _interceptar(
        monkeypatch,
        _resposta_em_texto('{"campo": "x"}'),
        _client_error(codigo, status, mensagem),
    )

    with pytest.warns(UserWarning, match=rf"interrompida.*{detalhe}.*resume=True"):
        resultado = dataframeit(
            _linhas(),
            Resposta,
            TEMPLATE,
            provider="bedrock_converse",
            model="us.anthropic.claude-opus-5-5",
        )

    _confere_interrupcao(resultado)


@pytest.mark.parametrize(
    ("codigo", "status", "mensagem"),
    [
        ("ServiceQuotaExceededException", 400, COTA_DE_SERVICO),
        ("ThrottlingException", 429, POR_DIA),
    ],
)
def test_execucao_no_invoke_model_para_na_cota_da_primeira_linha(
    monkeypatch, codigo, status, mensagem
):
    """O `bedrock` chama o InvokeModel, que é quem declara o ServiceQuotaExceededException."""
    corpos = _interceptar(monkeypatch, _client_error(codigo, status, mensagem))

    with pytest.warns(UserWarning, match=r"interrompida.*resume=True"):
        resultado = dataframeit(
            _linhas(),
            Resposta,
            TEMPLATE,
            provider="bedrock",
            model="us.anthropic.claude-opus-5-5",
        )

    assert len(corpos) == 1
    assert resultado["_dataframeit_status"].isna().all()


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("anthropic_bedrock", "global.anthropic.claude-sonnet-5"),
        ("bedrock_mantle_anthropic", "anthropic.claude-sonnet-5"),
    ],
)
def test_execucao_no_sdk_da_anthropic_para_na_cota_diaria(monkeypatch, provider, model):
    """A resposta da linha 1 passa pelo langchain-anthropic; a da linha 2 é a cota."""
    chamadas = []
    cota = _erro_do_sdk_da_anthropic("ThrottlingException", 429, POR_DIA)

    class _Bruta:
        def parse(self):
            return Message(
                id="m",
                type="message",
                role="assistant",
                model=model,
                content=[{"type": "text", "text": '{"campo": "x"}'}],
                stop_reason="end_turn",
                usage={"input_tokens": 1, "output_tokens": 1},
            )

    def criar(self, payload):
        chamadas.append(payload)
        if len(chamadas) == 1:
            return _Bruta()
        raise cota

    monkeypatch.setattr(ChatAnthropic, "_create", criar)

    with pytest.warns(UserWarning, match=r"interrompida.*cota diária.*resume=True"):
        resultado = dataframeit(
            _linhas(),
            Resposta,
            TEMPLATE,
            provider=provider,
            model=model,
            model_kwargs={"region_name": "us-east-1"},
        )

    _confere_interrupcao(resultado)
    assert len(chamadas) == 2


# =============================================================================
# Política de tentativas: o SDK faz uma chamada por tentativa do dataframeit
# =============================================================================
#
# Os mesmos testes de tests/test_politica_de_tentativas.py, para os providers
# deste grupo. O 429 é devolvido abaixo do laço de tentativas de cada SDK: no
# envio do botocore (`Endpoint._send`), no transporte do httpx e do httpx2 (SDK
# da Anthropic) e no método do cliente GAPIC, dentro do tenacity do
# ChatVertexAI.


class _Bytes:
    def __init__(self, conteudo):
        self._conteudo = conteudo

    def stream(self, **_):
        yield self._conteudo


@pytest.fixture
def pedidos(monkeypatch, pedidos_http):
    """As chamadas do transporte HTTP (``pedidos_http``), do botocore e do cliente GAPIC."""
    # Pelo importlib: o botocore e o cliente GAPIC só existem no grupo claude-cloud.
    aws_response = importlib.import_module("botocore.awsrequest").AWSResponse
    endpoint = importlib.import_module("botocore.endpoint").Endpoint
    muitos_pedidos = importlib.import_module("google.api_core.exceptions").TooManyRequests
    cliente_gapic = importlib.import_module(
        "google.cloud.aiplatform_v1beta1.services.prediction_service"
    ).PredictionServiceClient

    feitos = pedidos_http.feitos

    def boto(self, request):
        feitos.append(request.url)
        corpo = json.dumps({"message": "Too many requests, please wait"}).encode()
        cabecalhos = {"x-amzn-errortype": "ThrottlingException", "content-type": "application/json"}
        return aws_response(request.url, 429, cabecalhos, _Bytes(corpo))

    def gapic(self, request=None, **kwargs):
        feitos.append(kwargs.get("retry", "sem retry"))
        msg = "slow down"
        raise muitos_pedidos(msg)

    monkeypatch.setattr(endpoint, "_send", boto)
    monkeypatch.setattr(cliente_gapic, "generate_content", gapic)
    return feitos


def _anonimas():
    from google.auth.credentials import AnonymousCredentials  # noqa: PLC0415

    return AnonymousCredentials()


# provider, modelo, model_kwargs e o max_retries do usuário que dá 3 chamadas.
# No Vertex AI, o tenacity conta o total de chamadas.
TENTATIVAS = {
    "bedrock": ("global.anthropic.claude-sonnet-5", {}, 2),
    "bedrock_converse": ("us.amazon.nova-pro-v1:0", {}, 2),
    "anthropic_bedrock": ("global.anthropic.claude-sonnet-5", {"region_name": "us-east-1"}, 2),
    "bedrock_mantle_anthropic": ("anthropic.claude-sonnet-5", {"region_name": "us-east-1"}, 2),
    "google_vertexai": ("gemini-3.8-flash", VERTEX, 3),
    "google_anthropic_vertex": ("claude-sonnet-5", {**VERTEX, "access_token": "token"}, 3),
}


def _modelo(provider, model_kwargs):
    modelo, base, _ = TENTATIVAS[provider]
    if provider != "google_vertexai":
        return chat_model(_config(provider, modelo, {**base, **model_kwargs}))
    # O langchain-google-vertexai marca o ChatVertexAI como obsoleto.
    config = _config(provider, modelo, {**base, "credentials": _anonimas(), **model_kwargs})
    with pytest.warns(DeprecationWarning, match="ChatGoogleGenerativeAI"):
        return chat_model(config)


def _invocar(provider, model_kwargs):
    llm = _modelo(provider, model_kwargs)
    with pytest.raises(Exception):  # noqa: B017, PT011 (a exceção muda de um SDK para outro)
        llm.invoke("oi")


@pytest.mark.parametrize("provider", sorted(TENTATIVAS))
def test_sdk_faz_uma_chamada_por_tentativa(provider, pedidos):
    _invocar(provider, {})

    assert len(pedidos) == 1


@pytest.mark.parametrize("provider", sorted(TENTATIVAS))
def test_tentativas_do_sdk_em_model_kwargs_prevalecem(provider, pedidos):
    _invocar(provider, {"max_retries": TENTATIVAS[provider][2]})

    assert len(pedidos) == 3


def test_vertex_ai_tira_o_retry_do_gapic(pedidos):
    _invocar("google_vertexai", {})

    assert pedidos == [None]


@pytest.mark.parametrize("provider", ["bedrock", "bedrock_converse"])
def test_config_do_botocore_mantem_os_prazos_e_ganha_as_tentativas(provider, pedidos):
    """O langchain-aws mesclaria o max_retries com prazos None, que apagam os do usuário."""
    config_do_botocore = importlib.import_module("botocore.config").Config

    config = config_do_botocore(connect_timeout=7, read_timeout=9)
    llm = _modelo(provider, {"config": config})
    cliente = llm.client.meta.config

    assert (cliente.connect_timeout, cliente.read_timeout) == (7, 9)
    # O config do usuário não muda: as tentativas vão numa cópia mesclada.
    assert getattr(config, "retries", None) is None
    with pytest.raises(Exception):  # noqa: B017, PT011
        llm.invoke("oi")
    assert len(pedidos) == 1


@pytest.mark.parametrize("provider", ["bedrock", "bedrock_converse"])
def test_config_do_botocore_com_timeout_fica_em_uma_chamada(provider, pedidos):
    """Com timeout, o langchain-aws mescla retries None sobre o config."""
    config_do_botocore = importlib.import_module("botocore.config").Config

    llm = _modelo(provider, {"config": config_do_botocore(read_timeout=9), "timeout": 5})

    assert llm.client.meta.config.read_timeout == 5
    with pytest.raises(Exception):  # noqa: B017, PT011
        llm.invoke("oi")
    assert len(pedidos) == 1


@pytest.mark.parametrize("provider", ["bedrock", "bedrock_converse"])
def test_config_do_botocore_com_retries_prevalece(provider, pedidos):
    config_do_botocore = importlib.import_module("botocore.config").Config

    _invocar(provider, {"config": config_do_botocore(retries={"total_max_attempts": 2})})

    assert len(pedidos) == 2


# =============================================================================
# A espera respeita o retryDelay do RetryInfo do Vertex AI
# =============================================================================
#
# O 429 é montado como cada SDK o monta: o google.api_core tira os detalhes do
# status do gRPC (protobuf) ou do corpo JSON do REST, e o SDK da Anthropic
# guarda o corpo JSON em `body`.


def _status_do_grpc(*detalhes):
    """O google.rpc.Status do 429 com os detalhes, como o servidor o manda no gRPC."""
    any_pb2 = importlib.import_module("google.protobuf.any_pb2")
    status_pb2 = importlib.import_module("google.rpc.status_pb2")
    # 8 é o RESOURCE_EXHAUSTED do gRPC.
    status = status_pb2.Status(code=8, message="Quota exceeded")
    for detalhe in detalhes:
        empacotado = any_pb2.Any()
        empacotado.Pack(detalhe)
        status.details.append(empacotado)
    return status


def _erro_do_grpc(status):
    """A exceção do google.api_core para a chamada gRPC que terminou com ``status``."""
    grpc = importlib.import_module("grpc")

    class Chamada(grpc.RpcError, grpc.Call):
        def code(self):
            return grpc.StatusCode.RESOURCE_EXHAUSTED

        def details(self):
            return status.message

        def trailing_metadata(self):
            return (("grpc-status-details-bin", status.SerializeToString()),)

        def initial_metadata(self):
            return ()

        def is_active(self):
            return False

        def time_remaining(self):
            return None

        def cancel(self):
            return False

        def add_callback(self, callback):
            return False

    return importlib.import_module("google.api_core.exceptions").from_grpc_error(Chamada())


def _erro_do_rest(corpo):
    """A exceção do google.api_core para a resposta REST com o corpo JSON ``corpo``."""
    requests = importlib.import_module("requests")
    resposta = requests.Response()
    resposta.status_code = 429
    resposta._content = json.dumps(corpo).encode()
    resposta.request = requests.Request("POST", "https://us-east5-aiplatform.googleapis.com").prepare()
    return importlib.import_module("google.api_core.exceptions").from_http_response(resposta)


def _erro_do_chat_vertex_ai(monkeypatch, erro):
    """A exceção que o ChatVertexAI levanta quando o cliente GAPIC levanta ``erro``."""
    cliente_gapic = importlib.import_module(
        "google.cloud.aiplatform_v1beta1.services.prediction_service"
    ).PredictionServiceClient

    def gapic(self, request=None, **kwargs):
        raise erro

    monkeypatch.setattr(cliente_gapic, "generate_content", gapic)
    with pytest.raises(type(erro)) as falha:
        _modelo("google_vertexai", {}).invoke("oi")
    return falha.value


def test_espera_usa_o_retry_delay_do_gapic_pelo_grpc(monkeypatch, primeira_espera):
    error_details_pb2 = importlib.import_module("google.rpc.error_details_pb2")
    duration_pb2 = importlib.import_module("google.protobuf.duration_pb2")
    status = _status_do_grpc(
        error_details_pb2.QuotaFailure(),
        error_details_pb2.RetryInfo(retry_delay=duration_pb2.Duration(seconds=7, nanos=500_000_000)),
    )

    erro = _erro_do_chat_vertex_ai(monkeypatch, _erro_do_grpc(status))

    assert primeira_espera(erro) == 7.5


def test_espera_usa_o_retry_delay_do_gapic_pelo_rest(
    monkeypatch, primeira_espera, corpo_429_do_google
):
    erro = _erro_do_rest(corpo_429_do_google(retry_info="9s"))

    assert primeira_espera(_erro_do_chat_vertex_ai(monkeypatch, erro)) == 9.0


def test_espera_usa_o_retry_delay_do_claude_no_vertex_ai(
    pedidos, pedidos_http, primeira_espera, corpo_429_do_google
):
    def resposta(http, request):
        return http.Response(429, json=corpo_429_do_google(retry_info="6s"), request=request)

    pedidos_http.falha = resposta
    with pytest.raises(anthropic.RateLimitError) as falha:
        _modelo("google_anthropic_vertex", {}).invoke("oi")

    assert primeira_espera(falha.value) == 6.0
