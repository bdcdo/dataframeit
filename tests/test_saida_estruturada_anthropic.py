"""Saída estruturada da Anthropic: nativa quando o esquema cabe, ferramenta quando não cabe.

Os modelos atuais da Anthropic (Claude Opus 5.5, Sonnet 5.5, Fable 5.1 e 5.2 e
Mythos 5.1 e 5.2) recusam ``tool_choice`` forçado com erro 400. Os testes montam o corpo real da
chamada com o langchain-anthropic, sem rede.
"""

import importlib
import json
from enum import StrEnum
from types import SimpleNamespace
from typing import Annotated, Any, Literal
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel, ConfigDict, Field, RootModel, field_validator

from dataframeit.agent import build_search_agent, call_agent
from dataframeit.errors import ProviderOutputError
from dataframeit.llm import (
    LLMConfig,
    SearchConfig,
    build_structured_llm,
    call_langchain,
    chat_model,
    forces_tool_choice,
    native_structured_output,
    prompt_content,
)

ChatAnthropic = pytest.importorskip("langchain_anthropic").ChatAnthropic

TEMPLATE = "Instruções fixas.\n\nTexto a analisar:\n{texto}"
MARCA = {"type": "ephemeral"}
# Um modelo que aceita ferramenta forçada e um que a recusa.
MODELOS = ["claude-sonnet-5", "claude-opus-5-5"]


class Resposta(BaseModel):
    campo: str


class ComDict(BaseModel):
    contagem: dict[str, int]


def _config(model="claude-opus-5-5", provider="anthropic", max_retries=1, **kwargs):
    return LLMConfig(
        model=model,
        provider=provider,
        api_key="chave-falsa",
        max_retries=max_retries,
        base_delay=0.0,
        max_delay=0.0,
        rate_limit_delay=0.0,
        **kwargs,
    )


class _Enviado(Exception):
    """Interrompe a chamada depois de montado o corpo, antes da rede."""


def _corpo_enviado(monkeypatch, runnable, entrada):
    corpos = []

    def create(self, payload):
        corpos.append(payload)
        raise _Enviado

    monkeypatch.setattr(ChatAnthropic, "_create", create)
    with pytest.raises(_Enviado):
        runnable.invoke(entrada)
    return corpos[0]


@pytest.fixture
def busca(monkeypatch):
    """Tavily sem rede: a ferramenta é montada, e o modelo falso não a chama."""
    pytest.importorskip("langchain_tavily")
    monkeypatch.setenv("TAVILY_API_KEY", "chave-falsa")


def _config_de_busca(model="claude-opus-5-5", max_retries=1):
    return _config(model, max_retries=max_retries, search_config=SearchConfig(enabled=True))


# =============================================================================
# Corpo da chamada
# =============================================================================


@pytest.mark.parametrize("model", MODELOS)
def test_chamada_direta_usa_a_saida_nativa_sem_forcar_ferramenta(monkeypatch, model):
    blocos = prompt_content(TEMPLATE, "o texto", marks_cache=True)
    payload = _corpo_enviado(
        monkeypatch, build_structured_llm(Resposta, _config(model)), [("human", blocos)]
    )

    assert "tool_choice" not in payload
    assert "tools" not in payload
    formato = payload["output_config"]["format"]
    assert formato["type"] == "json_schema"
    assert formato["schema"]["properties"] == {"campo": {"type": "string", "title": "Campo"}}
    # O cache de prompt continua: o bloco fixo leva o marcador.
    assert payload["messages"][0]["content"][0]["cache_control"] == MARCA


@pytest.mark.parametrize("model", MODELOS)
def test_agente_de_busca_usa_a_saida_nativa_sem_forcar_ferramenta(monkeypatch, busca, model):
    agente = build_search_agent(Resposta, _config_de_busca(model)).agent
    payload = _corpo_enviado(monkeypatch, agente, {"messages": [("human", "oi")]})

    assert "tool_choice" not in payload
    assert [tool["name"] for tool in payload["tools"]] == ["tavily_search"]
    assert "strict" not in payload["tools"][0]  # fora dos tetos de opcionais e uniões
    assert payload["output_config"]["format"]["type"] == "json_schema"


def test_esquema_fora_da_saida_nativa_usa_a_ferramenta(monkeypatch):
    """Com dict de chaves livres, a saída nativa só devolveria {}; vai a ferramenta."""
    payload = _corpo_enviado(
        monkeypatch, build_structured_llm(ComDict, _config("claude-sonnet-5")), "oi"
    )

    assert "output_config" not in payload
    assert payload["tool_choice"] == {"type": "tool", "name": "ComDict"}


def test_agente_com_esquema_fora_da_saida_nativa_usa_a_ferramenta(monkeypatch, busca):
    agente = build_search_agent(ComDict, _config_de_busca("claude-sonnet-5")).agent
    payload = _corpo_enviado(monkeypatch, agente, {"messages": [("human", "oi")]})

    assert "output_config" not in payload
    assert payload["tool_choice"] == {"type": "any"}


@pytest.mark.parametrize("provider", ["openai", "google_genai", "groq"])
def test_outros_providers_seguem_o_metodo_padrao(monkeypatch, provider):
    base_llm = MagicMock()
    monkeypatch.setattr("dataframeit.llm._create_langchain_llm", lambda *a, **k: base_llm)
    build_structured_llm(Resposta, _config("m", provider))

    assert native_structured_output(Resposta, base_llm) is False
    base_llm.with_structured_output.assert_called_once_with(Resposta, include_raw=True)


# =============================================================================
# Resposta da saída nativa
# =============================================================================


class ComRegra(BaseModel):
    campo: str

    @field_validator("campo")
    @classmethod
    def _so_maiusculas(cls, valor: str) -> str:
        if not valor.isupper():
            msg = "só maiúsculas"
            raise ValueError(msg)
        return valor


_USO = {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11}


def _busca(query):
    return AIMessage(
        content="",
        tool_calls=[{"name": "tavily_search", "args": {"query": query}, "id": query}],
        usage_metadata=_USO,
    )


def _respostas_do_modelo(monkeypatch, respostas):
    """O ChatAnthropic responde em ordem: o texto vem depois de um bloco de raciocínio."""
    respostas = iter(respostas)
    chamadas = []

    def generate(self, messages, stop=None, run_manager=None, **kwargs):
        chamadas.append((messages, kwargs))
        resposta = next(respostas)
        if isinstance(resposta, str):
            content: list[str | dict[Any, Any]] = [
                {"type": "thinking", "thinking": "", "signature": "s"},
                {"type": "text", "text": resposta},
            ]
            resposta = AIMessage(content=content, usage_metadata=_USO)
        return ChatResult(generations=[ChatGeneration(message=resposta)])

    monkeypatch.setattr(ChatAnthropic, "_generate", generate)
    return chamadas


def test_resposta_recusada_volta_ao_modelo_com_o_pedido_de_correcao(monkeypatch):
    chamadas = _respostas_do_modelo(monkeypatch, ['{"campo": "minusculas"}', '{"campo": "OK"}'])
    with pytest.warns(UserWarning, match="Tentativa 1/2 falhou"):
        resultado = call_langchain("o texto", ComRegra, TEMPLATE, _config(max_retries=2))

    assert resultado["data"] == {"campo": "OK"}
    assert all(kwargs["output_config"]["format"]["type"] == "json_schema" for _, kwargs in chamadas)
    segunda = chamadas[1][0]
    assert segunda[0].content[0]["cache_control"] == MARCA
    assert segunda[1].content == '{"campo": "minusculas"}'
    assert "campo: Value error, só maiúsculas" in segunda[2].content


def test_agente_corrige_a_resposta_nativa_sem_refazer_a_linha(monkeypatch, busca):
    """A correção volta ao modelo na mesma execução, sem repetir as buscas."""
    chamadas = _respostas_do_modelo(monkeypatch, ['{"campo": "minusculas"}', '{"campo": "OK"}'])
    config = _config_de_busca(max_retries=2)
    resultado = call_agent("o texto", ComRegra, TEMPLATE, config, save_trace="full")

    assert resultado["data"] == {"campo": "OK"}
    assert resultado["_retry_info"]["retries"] == 0
    segunda = chamadas[1][0]
    assert segunda[0].content[0]["cache_control"] == MARCA
    assert segunda[1].content[-1]["text"] == '{"campo": "minusculas"}'
    assert "campo: Value error, só maiúsculas" in segunda[2].content
    # A resposta recusada entra no estado: o uso e o trace a contam.
    assert resultado["usage"]["input_tokens"] == 20
    tipos = [mensagem["type"] for mensagem in resultado["trace"]["messages"]]
    assert tipos == ["human", "ai", "human", "ai"]


def test_agente_esgota_as_correcoes_sem_refazer_a_linha(monkeypatch, busca):
    """Depois de max_retries respostas recusadas, o erro é definitivo: as buscas não se repetem."""
    chamadas = _respostas_do_modelo(monkeypatch, ['{"campo": "a"}', '{"campo": "valor-secreto"}'])
    with (
        pytest.warns(UserWarning, match="Erro não-recuperável"),
        pytest.raises(ProviderOutputError) as info,
    ):
        call_agent("o texto", ComRegra, TEMPLATE, _config_de_busca(max_retries=2))

    assert len(chamadas) == 2
    assert "campo" in str(info.value)
    assert "valor-secreto" not in str(info.value)
    assert info.value.row_usage["input_tokens"] == 20  # ty: ignore[unresolved-attribute]


def test_agente_soma_as_recusas_com_buscas_entre_elas(monkeypatch, busca):
    """Depois do pedido de correção, o modelo pode buscar de novo; o teto vale para a linha."""
    from langchain_tavily import TavilySearch  # noqa: PLC0415

    monkeypatch.setattr(TavilySearch, "_run", lambda self, *a, **k: {"results": []})
    recusada = '{"campo": "minusculas"}'
    chamadas = _respostas_do_modelo(
        monkeypatch, [recusada, _busca("a"), recusada, _busca("b"), '{"campo": "OK"}']
    )
    with (
        pytest.warns(UserWarning, match="Erro não-recuperável"),
        pytest.raises(ProviderOutputError),
    ):
        call_agent("o texto", ComRegra, TEMPLATE, _config_de_busca(max_retries=2))

    assert len(chamadas) == 3


def test_agente_com_resposta_nativa_fora_do_json(monkeypatch, busca):
    """Resposta cortada (max_tokens) ou recusa não chega a ser JSON."""
    _respostas_do_modelo(monkeypatch, ["texto solto"])
    with (
        pytest.warns(UserWarning, match="Erro não-recuperável"),
        pytest.raises(ProviderOutputError) as info,
    ):
        call_agent("o texto", ComRegra, TEMPLATE, _config_de_busca())

    assert str(info.value) == (
        "Falha no parsing do structured output: resposta fora do esquema (ValueError)"
    )


# =============================================================================
# Esquemas que cabem na saída nativa
# =============================================================================


class Cor(StrEnum):
    AZUL = "azul"
    VERDE = "verde"


class Sub(BaseModel):
    valor: int


class Gato(BaseModel):
    tipo: Literal["gato"]
    miado: str


class Cao(BaseModel):
    tipo: Literal["cao"]
    latido: str


class Cabe(BaseModel):
    """Tipos comuns nos esquemas do dataframeit."""

    decisao: Literal["procedente", "improcedente"]
    cor: Cor
    nota: int = Field(ge=0, le=10)
    resumo: str = Field(max_length=200)
    data: str | None = None
    sub: Sub | None = None
    subs: list[Sub] = []
    lista: list[int] = []
    pet: Annotated[Gato | Cao, Field(discriminator="tipo")]


class No(BaseModel):
    nome: str
    filhos: list["No"] = []


class ComNo(BaseModel):
    raiz: No


class ExtraLivre(BaseModel):
    model_config = ConfigDict(extra="allow")
    campo: str


def _modelo_com(anotacoes: dict[str, Any], padrao: object = ...) -> type[BaseModel]:
    """Modelo gerado; com ``padrao``, todo campo é opcional."""
    padroes = {} if padrao is ... else dict.fromkeys(anotacoes, padrao)
    return type("Gerado", (BaseModel,), {"__annotations__": anotacoes, **padroes})


def _opcionais(n: int) -> type[BaseModel]:
    return _modelo_com({f"c{i}": int for i in range(n)}, padrao=0)


def _unioes(n: int) -> type[BaseModel]:
    """Campos obrigatórios com união: contam no teto de uniões, e não no de opcionais."""
    return _modelo_com({f"c{i}": int | None for i in range(n)})


# Cada uso de uma definição conta de novo: Sub13 tem 13 opcionais, e dois usos dão 26.
Sub13 = _opcionais(13)


@pytest.mark.parametrize(
    ("pydantic_model", "cabe"),
    [
        pytest.param(Resposta, True, id="simples"),
        pytest.param(Cabe, True, id="tipos_comuns"),
        pytest.param(ComDict, False, id="dict"),
        pytest.param(ExtraLivre, False, id="extra_allow"),
        pytest.param(_modelo_com({"x": Any}), False, id="any"),
        pytest.param(_modelo_com({"x": list[Any]}), False, id="lista_de_any"),
        pytest.param(ComNo, False, id="recursivo"),
        pytest.param(No, False, id="raiz_recursiva"),
        pytest.param(RootModel[list[int]], False, id="raiz_lista"),
        pytest.param(_opcionais(24), True, id="24_opcionais"),
        pytest.param(_opcionais(25), False, id="25_opcionais"),
        pytest.param(_unioes(16), True, id="16_unioes"),
        pytest.param(_unioes(17), False, id="17_unioes"),
        pytest.param(
            _modelo_com({f"c{i}": list[int | None] for i in range(16)}),
            True,
            id="16_unioes_em_itens",
        ),
        pytest.param(
            _modelo_com({f"c{i}": list[int | None] for i in range(17)}),
            False,
            id="17_unioes_em_itens",
        ),
        pytest.param(_modelo_com({"x": tuple[int, str]}), False, id="tupla_fixa"),
        pytest.param(_modelo_com({"x": tuple[int, ...]}), True, id="tupla_variavel"),
        pytest.param(_modelo_com({"a": Sub13, "b": Sub13}), False, id="definicao_repetida"),
        pytest.param(_modelo_com({"a": Sub13}), True, id="definicao_unica"),
    ],
)
def test_esquema_cabe_na_saida_nativa(pydantic_model, cabe):
    assert native_structured_output(pydantic_model, chat_model(_config())) is cabe


def test_esquema_que_cabe_chega_a_api_sem_restricao_de_valor(monkeypatch):
    """ge, le e max_length saem do esquema enviado; o Pydantic continua a validá-los."""
    payload = _corpo_enviado(monkeypatch, build_structured_llm(Cabe, _config()), "oi")
    enviado = json.dumps(payload["output_config"]["format"]["schema"])

    for chave in ('"minimum"', '"maximum"', '"maxLength"', '"oneOf"'):
        assert chave not in enviado


# =============================================================================
# Agente com esquema fora da saída nativa, em modelo que não aceita ferramenta forçada
# =============================================================================
#
# O ToolStrategy liga tool_choice "any", que esses modelos recusam com erro 400,
# e que o langchain-anthropic descarta quando o thinking está ligado. O agente
# busca sem response_format, e a resposta sai de uma chamada final com a
# ferramenta do esquema, sem forçá-la.


def test_agente_nao_forca_ferramenta_no_modelo_que_recusa(monkeypatch, busca):
    agente = build_search_agent(ComDict, _config_de_busca("claude-opus-5-5")).agent
    payload = _corpo_enviado(monkeypatch, agente, {"messages": [("human", "oi")]})

    assert "tool_choice" not in payload
    assert "output_config" not in payload
    assert [tool["name"] for tool in payload["tools"]] == ["tavily_search"]
    # Sem a ferramenta da resposta, o esquema vai no system prompt, para guiar as buscas.
    assert '"contagem"' in payload["system"]


_PENSAMENTO = {"type": "thinking", "thinking": "", "signature": "s"}


def _com_pensamento(mensagem: AIMessage) -> AIMessage:
    """A mensagem com um bloco de raciocínio na frente, como respondem os modelos atuais."""
    conteudo = mensagem.content if isinstance(mensagem.content, list) else [mensagem.content]
    blocos: list[str | dict[Any, Any]] = [_PENSAMENTO, *(bloco for bloco in conteudo if bloco)]
    return mensagem.model_copy(update={"content": blocos})


def _registro(argumentos):
    return AIMessage(
        content=[_PENSAMENTO],
        tool_calls=[{"name": "ComDict", "args": argumentos, "id": "registro"}],
        usage_metadata=_USO,
    )


def _corpos(chamadas):
    """O corpo real que o langchain-anthropic montaria para cada chamada registrada."""
    llm = ChatAnthropic(model="claude-opus-5-5", api_key="chave-falsa")
    return [llm._get_request_payload(mensagens, **kwargs) for mensagens, kwargs in chamadas]


@pytest.fixture
def tavily_sem_rede(busca, monkeypatch):
    from langchain_tavily import TavilySearch  # noqa: PLC0415

    monkeypatch.setattr(TavilySearch, "_run", lambda self, *a, **k: {"results": []})


def test_agente_responde_por_chamada_final_sem_forcar_ferramenta(monkeypatch, tavily_sem_rede):
    chamadas = _respostas_do_modelo(
        monkeypatch,
        [
            _com_pensamento(_busca("a")),
            "Há dois itens do tipo x.",
            _registro({"contagem": {"x": 2}}),
        ],
    )
    resultado = call_agent("o texto", ComDict, TEMPLATE, _config_de_busca(), save_trace="full")

    assert resultado["data"] == {"contagem": {"x": 2}}
    assert resultado["_retry_info"]["retries"] == 0
    # O uso e o search_count da linha somam as chamadas do agente e a final.
    assert resultado["usage"]["input_tokens"] == 30
    assert resultado["usage"]["search_count"] == 1

    corpos = _corpos(chamadas)
    assert all("tool_choice" not in corpo for corpo in corpos)
    assert [tool["name"] for tool in corpos[0]["tools"]] == ["tavily_search"]
    final = corpos[2]
    assert [tool["name"] for tool in final["tools"]] == ["ComDict"]
    # O prompt cache continua: o bloco fixo da primeira mensagem leva o marcador.
    assert final["messages"][0]["content"][0]["cache_control"] == MARCA
    # Os resultados das buscas e a resposta do agente vão no contexto, sem os
    # blocos de raciocínio, presos ao conjunto de ferramentas das chamadas do agente.
    enviado = json.dumps(final["messages"], ensure_ascii=False)
    assert '"tool_result"' in enviado
    assert "Há dois itens do tipo x." in enviado
    assert '"thinking"' not in enviado
    assert final["messages"][-1]["role"] == "user"
    assert "ComDict" in final["messages"][-1]["content"]

    tipos = [mensagem["type"] for mensagem in resultado["trace"]["messages"]]
    assert tipos == ["human", "ai", "tool", "ai", "human", "ai"]
    assert resultado["trace"]["search_queries"] == ["a"]


def test_chamada_final_corrige_sem_refazer_as_buscas(monkeypatch, tavily_sem_rede):
    """A resposta sem a ferramenta volta ao modelo; o agente e as buscas não se repetem."""
    chamadas = _respostas_do_modelo(
        monkeypatch,
        [
            _busca("a"),
            # Resposta do agente só com raciocínio: sai do contexto da chamada final.
            AIMessage(content=[_PENSAMENTO], usage_metadata=_USO),
            "contagem: x=2",
            _registro({"contagem": {"x": 2}}),
        ],
    )
    with pytest.warns(UserWarning, match="Tentativa 1/3"):
        resultado = call_agent("o texto", ComDict, TEMPLATE, _config_de_busca(max_retries=3))

    assert resultado["data"] == {"contagem": {"x": 2}}
    assert resultado["_retry_info"]["retries"] == 1
    assert resultado["usage"]["input_tokens"] == 40
    assert resultado["usage"]["search_count"] == 1
    corpos = _corpos(chamadas)
    assert [tool["name"] for tool in corpos[3]["tools"]] == ["ComDict"]
    # A resposta sem a ferramenta volta ao modelo, seguida do pedido de
    # correção. A resposta vazia do agente sai, e uma resposta só de texto fecha
    # as buscas: o resultado da busca não vai na mesma mensagem do pedido final.
    mensagens = corpos[3]["messages"]
    assert [bloco["type"] for bloco in mensagens[-5]["content"]] == ["tool_result"]
    assert mensagens[-4] == {"role": "assistant", "content": "Buscas concluídas."}
    assert "ComDict" in mensagens[-3]["content"]
    assert mensagens[-2] == {"role": "assistant", "content": "contagem: x=2"}
    assert "não veio no formato estruturado" in mensagens[-1]["content"]
    assert all(mensagem["role"] != "assistant" or mensagem["content"] for mensagem in mensagens)


def test_chamada_final_esgota_o_teto_da_linha(monkeypatch, tavily_sem_rede):
    """max_retries conta a execução do agente e as chamadas finais da linha."""
    chamadas = _respostas_do_modelo(
        monkeypatch, ["resposta do agente", "sem ferramenta", "de novo sem ferramenta"]
    )
    with (
        pytest.warns(UserWarning, match="Tentativa 1/2"),
        pytest.raises(ValueError, match="Structured output retornou None") as info,
    ):
        call_agent("o texto", ComDict, TEMPLATE, _config_de_busca(max_retries=2))

    assert len(chamadas) == 3
    assert info.value.row_usage["input_tokens"] == 30  # ty: ignore[unresolved-attribute]


def test_falha_do_agente_refaz_a_execucao(monkeypatch, tavily_sem_rede):
    """Antes da chamada final, uma falha do agente ainda refaz a execução inteira."""
    respostas = iter([RuntimeError("instável"), "resposta do agente", _registro({"contagem": {}})])
    chamadas = []

    def generate(self, messages, stop=None, run_manager=None, **kwargs):
        chamadas.append((messages, kwargs))
        resposta = next(respostas)
        if isinstance(resposta, Exception):
            raise resposta
        if isinstance(resposta, str):
            resposta = AIMessage(content=resposta, usage_metadata=_USO)
        return ChatResult(generations=[ChatGeneration(message=resposta)])

    monkeypatch.setattr(ChatAnthropic, "_generate", generate)
    with pytest.warns(UserWarning, match="Tentativa 1/2"):
        resultado = call_agent("o texto", ComDict, TEMPLATE, _config_de_busca(max_retries=2))

    assert resultado["data"] == {"contagem": {}}
    assert len(chamadas) == 3


def test_duracao_do_trace_e_a_da_tentativa_que_respondeu(monkeypatch):
    """A tentativa que falhou não entra na duração; a execução reaproveitada do agente entra."""
    relogio = iter([0.0, 100.0, 100.5])
    monkeypatch.setattr(
        "dataframeit.agent.time", SimpleNamespace(perf_counter=lambda: next(relogio))
    )
    respostas = iter(
        [RuntimeError("instável"), {"messages": [], "structured_response": Resposta(campo="x")}]
    )

    class Agente:
        def invoke(self, *args, **kwargs):
            resposta = next(respostas)
            if isinstance(resposta, Exception):
                raise resposta
            return resposta

    provedor = MagicMock()
    provedor.name = "tavily"
    provedor.calculate_credits.return_value = 0
    built = SimpleNamespace(
        agent=Agente(), provider=provedor, tool_name="busca", final_answer=None, marks_cache=False
    )
    monkeypatch.setattr("dataframeit.agent.build_search_agent", lambda *a, **k: built)
    with pytest.warns(UserWarning, match="Tentativa 1/2"):
        resultado = call_agent(
            "o texto", Resposta, TEMPLATE, _config_de_busca(max_retries=2), save_trace="minimal"
        )

    assert resultado["trace"]["duration_seconds"] == 0.5


def test_sem_a_lista_privada_do_langchain_anthropic_vale_a_do_dataframeit(monkeypatch):
    """Se a função privada sumir, a lista do dataframeit continua a valer."""
    from langchain_anthropic import chat_models  # noqa: PLC0415

    monkeypatch.delattr(chat_models, "_supports_forced_tool_choice")

    assert forces_tool_choice(_config("claude-sonnet-5")) is True
    assert forces_tool_choice(_config("claude-mythos-5-1")) is False


def test_lista_privada_do_langchain_anthropic_tambem_vale(monkeypatch):
    """Modelo que só a integração marca como sem ferramenta forçada não a força."""
    from langchain_anthropic import chat_models  # noqa: PLC0415

    monkeypatch.setattr(chat_models, "_supports_forced_tool_choice", lambda model: False)

    assert forces_tool_choice(_config("claude-sonnet-5")) is False


# =============================================================================
# Regra única de quando a ferramenta é forçada (guarda da área)
# =============================================================================
#
# Os casos montam o corpo real do langchain-anthropic, sem rede. A lista de
# modelos que recusam a ferramenta forçada vem da documentação da Anthropic e
# fica aqui à parte da de src/, para que uma mudança numa não passe calada.

RECUSAM_FERRAMENTA_FORCADA = (
    "claude-fable-5-1",
    "claude-fable-5-2",
    "claude-mythos-5-1",
    "claude-mythos-5-2",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
)
MATRIZ_MODELOS = [
    "claude-haiku-4-5",
    "claude-opus-4-6",
    "claude-opus-4-7",
    "claude-sonnet-5",
    "claude-opus-5",
    "claude-haiku-5-5",
    "claude-mythos-5-1",
    "claude-fable-5-2",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    # Nome que a integração não reconhece, como o de um deployment do Foundry.
    "meu-opus",
]
MATRIZ_KWARGS = [
    None,
    {"reasoning_effort": "high"},
    {"effort": "low"},
    {"thinking": {"type": "adaptive"}},
]


def _forcada(payload) -> bool:
    return (payload.get("tool_choice") or {}).get("type") in {"any", "tool"}


def _confere_corpo(model, payload):
    """Ferramenta forçada só em modelo que a aceita e sem thinking ligado no corpo."""
    if _forcada(payload):
        assert not model.startswith(RECUSAM_FERRAMENTA_FORCADA)
        assert (payload.get("thinking") or {}).get("type") not in {"enabled", "adaptive"}


@pytest.mark.parametrize("model_kwargs", MATRIZ_KWARGS)
@pytest.mark.parametrize("model", MATRIZ_MODELOS)
def test_chamada_direta_nao_forca_ferramenta_que_a_api_recusa(monkeypatch, model, model_kwargs):
    config = _config(model, model_kwargs=model_kwargs)
    payload = _corpo_enviado(monkeypatch, build_structured_llm(ComDict, config), "oi")

    _confere_corpo(model, payload)
    assert [tool["name"] for tool in payload["tools"]] == ["ComDict"]
    assert _forcada(payload) is forces_tool_choice(config)


@pytest.mark.parametrize("model_kwargs", MATRIZ_KWARGS)
@pytest.mark.parametrize("model", MATRIZ_MODELOS)
def test_agente_nao_forca_ferramenta_que_a_api_recusa(monkeypatch, busca, model, model_kwargs):
    config = _config(model, model_kwargs=model_kwargs, search_config=SearchConfig(enabled=True))
    agente = build_search_agent(ComDict, config).agent
    payload = _corpo_enviado(monkeypatch, agente, {"messages": [("human", "oi")]})

    _confere_corpo(model, payload)
    assert _forcada(payload) is forces_tool_choice(config)
    if not _forcada(payload):
        # Sem a ferramenta da resposta, o agente só busca.
        assert [tool["name"] for tool in payload["tools"]] == ["tavily_search"]


@pytest.mark.parametrize(
    ("model", "model_kwargs", "forca"),
    [
        # Modelos e configurações que já forçavam a ferramenta continuam a forçá-la.
        ("claude-sonnet-5", None, True),
        ("claude-opus-5", None, True),
        ("claude-haiku-5-5", None, True),
        ("claude-opus-5", {"thinking": {"type": "disabled"}}, True),
        # Sem o esforço xhigh no perfil, a integração não liga o thinking.
        ("claude-opus-4-6", {"reasoning_effort": "high"}, True),
        ("claude-haiku-5-5", {"reasoning_effort": "high"}, True),
        # O esforço liga o thinking adaptive no corpo, e a resposta forçada sairia sem ele.
        ("claude-opus-4-7", {"reasoning_effort": "high"}, False),
        ("claude-sonnet-5", {"effort": "high"}, False),
        ("claude-sonnet-5", {"thinking": {"type": "adaptive"}}, False),
        # O Mythos 5.1 recusa a ferramenta forçada com erro 400.
        ("claude-mythos-5-1", None, False),
        ("claude-opus-5-5", None, False),
        # Nome que a integração não reconhece, como o de um deployment do Foundry.
        ("meu-deployment", None, False),
        # Vale o perfil que a integração tem para o nome, e não o passado em model_kwargs.
        ("meu-opus", {"profile": {"max_output_tokens": 128000}}, False),
        ("claude-sonnet-5", {"profile": {"max_output_tokens": 128000}}, True),
    ],
)
def test_caminho_por_modelo_e_configuracao(model, model_kwargs, forca):
    assert forces_tool_choice(_config(model, model_kwargs=model_kwargs)) is forca


def test_chamada_direta_sem_ferramenta_forcada_corrige_a_resposta(monkeypatch):
    """Resposta só em texto e argumentos fora do esquema voltam ao modelo com a correção."""
    chamadas = _respostas_do_modelo(
        monkeypatch,
        ["x=2", _registro({"contagem": {"x": "dois"}}), _registro({"contagem": {"x": 2}})],
    )
    with pytest.warns(UserWarning, match="Tentativa"):
        resultado = call_langchain(
            "o texto", ComDict, TEMPLATE, _config("claude-mythos-5-1", max_retries=3)
        )

    assert resultado["data"] == {"contagem": {"x": 2}}
    assert resultado["usage"]["input_tokens"] == 30
    corpos = _corpos(chamadas)
    assert all("tool_choice" not in corpo for corpo in corpos)
    # A resposta em texto volta ao modelo antes do pedido de correção.
    assert corpos[1]["messages"][-2] == {"role": "assistant", "content": "x=2"}
    assert "não veio no formato estruturado" in corpos[1]["messages"][-1]["content"]
    assert "contagem.x" in corpos[2]["messages"][-1]["content"]


# =============================================================================
# Claude no Microsoft Foundry (Azure)
# =============================================================================
#
# O Foundry serve o Claude pela Messages API, e o dataframeit chega a ele com
# provider="anthropic" e o cliente AnthropicFoundry em model_kwargs. O `model`
# é o nome do deployment, que pode não ser o ID do modelo.

FOUNDRY = "https://meu-recurso.services.ai.azure.com/anthropic/"


@pytest.mark.parametrize(
    ("pydantic_model", "model", "dados"),
    [
        (Resposta, "claude-opus-5-5", {"campo": "x"}),
        (ComDict, "meu-opus", {"contagem": {"x": 2}}),
    ],
)
def test_cliente_do_foundry_com_token_do_entra_id(monkeypatch, pydantic_model, model, dados):
    """O pedido sai do AnthropicFoundry, com o token do Entra ID, e a resposta é lida."""
    import anthropic  # noqa: PLC0415

    # A biblioteca HTTP do SDK: httpx2 nas versões novas, httpx nas antigas.
    sdk = importlib.import_module(f"{anthropic.__name__}._exceptions")
    http = getattr(sdk, "httpx2", None) or sdk.httpx

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    pedidos = []

    def responde(request):
        pedidos.append(request)
        corpo = json.loads(request.content)
        if "output_config" in corpo:
            conteudo = [{"type": "text", "text": json.dumps(dados)}]
        else:
            conteudo = [{"type": "tool_use", "id": "t", "name": "ComDict", "input": dados}]
        return http.Response(
            200,
            json={
                "id": "msg",
                "type": "message",
                "role": "assistant",
                "model": corpo["model"],
                "content": conteudo,
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 3, "output_tokens": 2},
            },
        )

    cliente = anthropic.AnthropicFoundry(
        base_url=FOUNDRY,
        azure_ad_token_provider=lambda: "token-do-entra",
        timeout=600,
        http_client=http.Client(transport=http.MockTransport(responde)),
    )
    config = _config(model, model_kwargs={"client": cliente})
    resultado = call_langchain("o texto", pydantic_model, TEMPLATE, config)

    assert resultado["data"] == dados
    assert resultado["usage"]["input_tokens"] == 3
    (pedido,) = pedidos
    assert str(pedido.url) == FOUNDRY + "v1/messages"
    assert pedido.headers["authorization"] == "Bearer token-do-entra"
    corpo = json.loads(pedido.content)
    assert corpo["model"] == model
    assert "tool_choice" not in corpo
    assert ("output_config" in corpo) is (pydantic_model is Resposta)


# =============================================================================
# Um modelo por execução
# =============================================================================


def _contar_modelos_criados(monkeypatch):
    from dataframeit import llm as modulo  # noqa: PLC0415

    criados = []
    original = modulo._create_langchain_llm

    def criar(*args, **kwargs):
        criados.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(modulo, "_create_langchain_llm", criar)
    return criados


@pytest.mark.parametrize("pydantic_model", [Resposta, ComDict], ids=["nativa", "chamada_final"])
def test_agente_cria_um_modelo_so(monkeypatch, busca, pydantic_model):
    """A regra, o agente e a chamada final usam o mesmo modelo, sem o compartilhado."""
    criados = _contar_modelos_criados(monkeypatch)
    built = build_search_agent(pydantic_model, _config_de_busca("claude-opus-5-5"))

    assert len(criados) == 1
    assert (built.final_answer is None) is (pydantic_model is Resposta)


def test_execucao_sem_busca_cria_um_modelo_para_todas_as_linhas(monkeypatch):
    from dataframeit import dataframeit  # noqa: PLC0415

    criados = _contar_modelos_criados(monkeypatch)
    monkeypatch.setattr(
        ChatAnthropic,
        "_generate",
        lambda self, *a, **k: ChatResult(
            generations=[ChatGeneration(message=AIMessage(content='{"campo": "x"}'))]
        ),
    )
    resultado = dataframeit(
        ["a", "b", "c"],
        Resposta,
        TEMPLATE,
        provider="anthropic",
        model="claude-opus-5-5",
        api_key="chave-falsa",
    )

    assert list(resultado["campo"]) == ["x", "x", "x"]
    assert len(criados) == 1


@pytest.mark.parametrize("model", ["claude-sonnet-5-v2", "claude-sonnet-5@prod"])
def test_deployment_do_foundry_com_cara_de_id_de_plataforma_nao_forca(model):
    """O sufixo de versão do Bedrock e a data do Vertex não valem no nome do ChatAnthropic."""
    assert forces_tool_choice(_config(model)) is False
