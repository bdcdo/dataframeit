"""Saída estruturada da Anthropic: nativa quando o esquema cabe, ferramenta quando não cabe.

Os modelos atuais da Anthropic (Claude Opus 5.5, Sonnet 5.5, Fable 5.1 e 5.2)
recusam ``tool_choice`` forçado com erro 400. Os testes montam o corpo real da
chamada com o langchain-anthropic, sem rede.
"""

import json
from enum import StrEnum
from types import SimpleNamespace
from typing import Annotated, Any, Literal
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel, ConfigDict, Field, RootModel, ValidationError, field_validator

from dataframeit.agent import build_search_agent, call_agent
from dataframeit.errors import ProviderRejectedOutputError
from dataframeit.llm import (
    LLMConfig,
    SearchConfig,
    build_structured_llm,
    call_langchain,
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


def _agente(monkeypatch, pydantic_model, config):
    monkeypatch.setenv("TAVILY_API_KEY", "chave-falsa")
    pytest.importorskip("langchain_tavily")
    return build_search_agent(pydantic_model, config).agent


# =============================================================================
# Corpo da chamada
# =============================================================================


@pytest.mark.parametrize("model", MODELOS)
def test_chamada_direta_usa_a_saida_nativa_sem_forcar_ferramenta(monkeypatch, model):
    blocos = prompt_content(TEMPLATE, "o texto", "anthropic")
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
def test_agente_de_busca_usa_a_saida_nativa_sem_forcar_ferramenta(monkeypatch, model):
    config = _config(model, search_config=SearchConfig(enabled=True))
    payload = _corpo_enviado(
        monkeypatch, _agente(monkeypatch, Resposta, config), {"messages": [("human", "oi")]}
    )

    assert "tool_choice" not in payload
    assert [tool["name"] for tool in payload["tools"]] == ["tavily_search"]
    assert payload["output_config"]["format"]["type"] == "json_schema"


def test_esquema_fora_da_saida_nativa_usa_a_ferramenta(monkeypatch):
    """Com dict de chaves livres, a saída nativa só devolveria {}; vai a ferramenta."""
    payload = _corpo_enviado(
        monkeypatch, build_structured_llm(ComDict, _config("claude-sonnet-5")), "oi"
    )

    assert "output_config" not in payload
    assert payload["tool_choice"] == {"type": "tool", "name": "ComDict"}


def test_esquema_fora_da_saida_nativa_nao_forca_ferramenta_no_modelo_que_recusa(monkeypatch):
    """O langchain-anthropic deixa o tool_choice livre; a falta da ferramenta vira correção."""
    with pytest.warns(UserWarning, match="forced tool calling"):
        llm = build_structured_llm(ComDict, _config("claude-opus-5-5"))
    payload = _corpo_enviado(monkeypatch, llm, "oi")

    assert "tool_choice" not in payload
    assert [tool["name"] for tool in payload["tools"]] == ["ComDict"]


def test_agente_com_esquema_fora_da_saida_nativa_usa_a_ferramenta(monkeypatch):
    config = _config("claude-sonnet-5", search_config=SearchConfig(enabled=True))
    payload = _corpo_enviado(
        monkeypatch, _agente(monkeypatch, ComDict, config), {"messages": [("human", "oi")]}
    )

    assert "output_config" not in payload
    assert payload["tool_choice"] == {"type": "any"}


@pytest.mark.parametrize("provider", ["openai", "google_genai", "groq"])
def test_outros_providers_seguem_o_metodo_padrao(provider):
    base_llm = MagicMock()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("dataframeit.llm._create_langchain_llm", lambda *a, **k: base_llm)
        build_structured_llm(Resposta, _config("m", provider))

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


def test_resposta_recusada_volta_ao_modelo_com_o_pedido_de_correcao(monkeypatch):
    """A resposta nativa vem em texto, depois dos blocos de raciocínio."""
    respostas = iter(['{"campo": "minusculas"}', '{"campo": "OK"}'])
    chamadas = []

    def generate(self, messages, stop=None, run_manager=None, **kwargs):
        chamadas.append((messages, kwargs))
        content = [
            {"type": "thinking", "thinking": "", "signature": "s"},
            {"type": "text", "text": next(respostas)},
        ]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    monkeypatch.setattr(ChatAnthropic, "_generate", generate)
    with pytest.warns(UserWarning, match="Tentativa 1/2 falhou"):
        resultado = call_langchain("o texto", ComRegra, TEMPLATE, _config(max_retries=2))

    assert resultado["data"] == {"campo": "OK"}
    assert all(kwargs["output_config"]["format"]["type"] == "json_schema" for _, kwargs in chamadas)
    segunda = chamadas[1][0]
    assert segunda[0].content[0]["cache_control"] == MARCA
    assert segunda[1].content == '{"campo": "minusculas"}'
    assert "campo: Value error, só maiúsculas" in segunda[2].content


def _erro_do_provider_strategy(texto: str) -> Exception:
    """O erro que o create_agent levanta quando a resposta nativa não valida."""
    from langchain.agents.structured_output import (  # noqa: PLC0415
        ProviderStrategy,
        ProviderStrategyBinding,
        StructuredOutputValidationError,
    )

    binding = ProviderStrategyBinding.from_schema_spec(ProviderStrategy(ComRegra).schema_spec)
    mensagem = AIMessage(content=texto)
    try:
        binding.parse(mensagem)
    except ValueError as error:
        return StructuredOutputValidationError("ComRegra", error, mensagem)
    raise AssertionError


def _call_agent_levantando(monkeypatch, erro):
    class AgenteQueRecusa:
        def invoke(self, payload, config=None):
            raise erro

    provider = MagicMock()
    provider.name = "tavily"
    provider.create_tool = lambda **kwargs: SimpleNamespace(name="busca_web")
    provider.calculate_credits.return_value = 0
    monkeypatch.setattr("dataframeit.llm._create_langchain_llm", lambda *a, **k: object())
    monkeypatch.setattr("langchain.agents.create_agent", lambda **kwargs: AgenteQueRecusa())
    monkeypatch.setattr("dataframeit.agent.get_provider", lambda name: provider)
    config = _config(search_config=SearchConfig(enabled=True))
    with pytest.raises(ProviderRejectedOutputError) as info:
        call_agent("o texto", ComRegra, TEMPLATE, config)
    return info.value


def test_agente_com_resposta_nativa_recusada_tenta_a_linha_de_novo(monkeypatch):
    """A mensagem leva o campo e a regra, sem o valor recusado."""
    erro = _call_agent_levantando(
        monkeypatch, _erro_do_provider_strategy('{"campo": "valor-secreto"}')
    )

    assert "campo" in str(erro)
    assert "valor-secreto" not in str(erro)
    assert isinstance(erro.__cause__.source.__cause__, ValidationError)


def test_agente_com_resposta_nativa_fora_do_json(monkeypatch):
    """Resposta cortada (max_tokens) ou recusa não chega a ser JSON."""
    erro = _call_agent_levantando(monkeypatch, _erro_do_provider_strategy("texto solto"))

    assert str(erro) == "Falha no parsing do structured output: resposta fora do esquema"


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
    par: tuple[int, str] | None = None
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
        (Resposta, True),
        (Cabe, True),
        (ComDict, False),
        (ExtraLivre, False),
        (_modelo_com({"x": Any}), False),
        (_modelo_com({"x": list[Any]}), False),
        (ComNo, False),
        (No, False),
        (RootModel[list[int]], False),
        (_opcionais(24), True),
        (_opcionais(25), False),
        (_unioes(16), True),
        (_unioes(17), False),
        (_modelo_com({"a": Sub13, "b": Sub13}), False),
        (_modelo_com({"a": Sub13}), True),
    ],
    ids=[
        "simples",
        "tipos_comuns",
        "dict",
        "extra_allow",
        "any",
        "lista_de_any",
        "recursivo",
        "raiz_recursiva",
        "raiz_lista",
        "24_opcionais",
        "25_opcionais",
        "16_unioes",
        "17_unioes",
        "definicao_repetida",
        "definicao_unica",
    ],
)
def test_esquema_cabe_na_saida_nativa(pydantic_model, cabe):
    assert native_structured_output(pydantic_model, _config()) is cabe


def test_saida_nativa_so_na_anthropic():
    assert native_structured_output(Resposta, _config("m", "openai")) is False


def test_esquema_que_cabe_chega_a_api_sem_restricao_de_valor(monkeypatch):
    """ge, le e max_length saem do esquema enviado; o Pydantic continua a validá-los."""
    payload = _corpo_enviado(monkeypatch, build_structured_llm(Cabe, _config()), "oi")
    enviado = json.dumps(payload["output_config"]["format"]["schema"])

    for chave in ('"minimum"', '"maximum"', '"maxLength"', '"oneOf"'):
        assert chave not in enviado
