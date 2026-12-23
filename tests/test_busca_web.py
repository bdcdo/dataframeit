"""Ferramentas de busca (Exa, Tavily), teto de buscas por execução e contagem."""

import asyncio
import dataclasses
import itertools
import warnings
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from auxiliares_de_busca import config_de_busca, executar_com_busca
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import override

from dataframeit import ProviderUsageLimitError, dataframeit
from dataframeit.agent import (
    SearchAgent,
    _blocked_tool_call_ids,
    _extract_trace,
    _recursion_limit,
    call_agent,
)
from dataframeit.errors import ProviderOutputError
from dataframeit.llm import SearchConfig
from dataframeit.search import SearchToolError, get_provider


class Resposta(BaseModel):
    campo: str


# =============================================================================
# Exa
# =============================================================================


@pytest.fixture
def exa_falso(monkeypatch):
    exa_py = pytest.importorskip("exa_py")

    monkeypatch.setenv("EXA_API_KEY", "chave-de-teste")
    # O teste lê as chamadas e preenche os resultados que a busca devolve.
    falso = SimpleNamespace(chamadas=[], resultados=[])

    def search(self, query, *, num_results=None, contents=None):
        falso.chamadas.append((query, {"num_results": num_results, "contents": contents}))
        return SimpleNamespace(results=falso.resultados)

    monkeypatch.setattr(exa_py.Exa, "search", search)
    return falso


def test_exa_respeita_max_results_e_pede_highlights(exa_falso):

    ferramenta = get_provider("exa").create_tool(max_results=3)
    ferramenta.invoke({"query": "dipirona anvisa"})

    assert exa_falso.chamadas == [
        ("dipirona anvisa", {"num_results": 3, "contents": {"highlights": True}})
    ]


def test_exa_entrega_ao_modelo_titulo_url_data_e_trechos(exa_falso):
    exa_falso.resultados[:] = [
        SimpleNamespace(
            title="Resolução da Anvisa",
            url="https://anvisa.gov.br/r",
            published_date="2026-03-01",
            highlights=["trecho um", "trecho dois"],
        ),
        SimpleNamespace(
            title=None, url="https://exemplo.org", published_date=None, highlights=None
        ),
    ]

    saida = get_provider("exa").create_tool(max_results=3).invoke({"query": "x"})

    assert saida == (
        "Resolução da Anvisa\nhttps://anvisa.gov.br/r\nPublished: 2026-03-01\n"
        "- trecho um\n- trecho dois\n\n(no title)\nhttps://exemplo.org"
    )


def test_exa_sem_resultados_diz_isso_ao_modelo(exa_falso):
    saida = get_provider("exa").create_tool(max_results=3).invoke({"query": "x"})

    assert saida == "No results."


def _exa_que_falha(monkeypatch, erro_do_cliente):
    """Cliente do Exa cuja busca levanta o erro; devolve uma entrada por chamada."""
    exa_py = pytest.importorskip("exa_py")

    monkeypatch.setenv("EXA_API_KEY", "chave-de-teste")
    chamadas = []

    def falha(self, query, *, num_results=None, contents=None):
        chamadas.append(1)
        raise erro_do_cliente

    monkeypatch.setattr(exa_py.Exa, "search", falha)
    return chamadas


@pytest.mark.parametrize(
    ("erro_do_cliente", "status"),
    [
        (RuntimeError("401 Unauthorized: invalid api key"), None),
        # Texto que o exa_py levanta quando a API responde com erro.
        (ValueError('Request failed with status code 401: {"error":"Invalid API key"}'), 401),
    ],
)
def test_exa_levanta_o_erro_do_provider(monkeypatch, erro_do_cliente, status):
    _exa_que_falha(monkeypatch, erro_do_cliente)

    ferramenta = get_provider("exa").create_tool(max_results=3)
    with pytest.raises(SearchToolError) as erro:
        ferramenta.invoke({"query": "x"})
    assert erro.value.provider == "exa"
    assert erro.value.status_code == status
    assert erro.value.__cause__ is erro_do_cliente
    assert str(erro.value) == f"{type(erro_do_cliente).__name__}: {erro_do_cliente}"


@pytest.mark.parametrize(
    "tag", ["NO_MORE_CREDITS", "API_KEY_BUDGET_EXCEEDED", "TEAM_BUDGET_EXCEEDED"]
)
def test_exa_com_credito_esgotado_levanta_provider_usage_limit_error(monkeypatch, tag):
    # Corpo da resposta 402 como a documentação do Exa o descreve (requestId, error, tag).
    erro_do_cliente = ValueError(
        f'Request failed with status code 402: {{"requestId":"r","error":"x","tag":"{tag}"}}'
    )
    _exa_que_falha(monkeypatch, erro_do_cliente)

    ferramenta = get_provider("exa").create_tool(max_results=3)
    with pytest.raises(
        ProviderUsageLimitError, match="crédito ou orçamento do Exa esgotado"
    ) as erro:
        ferramenta.invoke({"query": "x"})
    assert erro.value.__cause__ is erro_do_cliente
    assert tag in str(erro.value)


# =============================================================================
# Tavily
# =============================================================================


@pytest.fixture
def tavily_disponivel(monkeypatch):
    pytest.importorskip("langchain_tavily")
    monkeypatch.setenv("TAVILY_API_KEY", "chave-de-teste")
    # Import direto, e não importorskip: se o módulo interno mudar de lugar numa versão
    # nova, o teste deve quebrar, e não pular.
    from langchain_tavily import _utilities  # noqa: PLC0415

    return _utilities.TavilySearchAPIWrapper


@pytest.mark.parametrize(
    "mensagem",
    [
        "Error 401: Unauthorized: missing or invalid API key.",
        "Error 429: Too many requests.",
        "Error 500: Internal server error.",
    ],
)
def test_tavily_levanta_o_erro_do_provider(tavily_disponivel, monkeypatch, mensagem):
    # O wrapper real levanta ValueError com o status só no texto.
    def falha(self, **kwargs):
        raise ValueError(mensagem)

    monkeypatch.setattr(tavily_disponivel, "raw_results", falha)

    ferramenta = get_provider("tavily").create_tool(max_results=3)
    with pytest.raises(SearchToolError, match=f"ValueError: {mensagem[:9]}") as erro:
        ferramenta.invoke({"query": "x"})
    assert erro.value.provider == "tavily"
    assert erro.value.status_code == int(mensagem[6:9])
    assert isinstance(erro.value.__cause__, ValueError)


@pytest.mark.parametrize(
    "mensagem",
    [
        "Error 400: Query is too long. Max query length is 400 characters.",
        "Error 422: Invalid time_range.",
    ],
)
def test_tavily_devolve_ao_modelo_o_erro_de_argumento(tavily_disponivel, monkeypatch, mensagem):
    def falha(self, **kwargs):
        raise ValueError(mensagem)

    monkeypatch.setattr(tavily_disponivel, "raw_results", falha)

    ferramenta = get_provider("tavily").create_tool(max_results=3)
    assert mensagem in str(ferramenta.invoke({"query": "x"}))


@pytest.mark.parametrize(
    "mensagem",
    [
        "Error 432: This request exceeds your plan's set usage limit.",
        "Error 433: This request exceeds the pay-as-you-go limit.",
    ],
)
def test_tavily_com_limite_de_uso_esgotado_levanta_provider_usage_limit_error(
    tavily_disponivel, monkeypatch, mensagem
):
    def falha(self, **kwargs):
        raise ValueError(mensagem)

    monkeypatch.setattr(tavily_disponivel, "raw_results", falha)

    ferramenta = get_provider("tavily").create_tool(max_results=3)
    with pytest.raises(ProviderUsageLimitError, match="plano do Tavily") as erro:
        ferramenta.invoke({"query": "x"})
    assert isinstance(erro.value.__cause__, ValueError)


def test_tavily_assincrono_tambem_levanta(tavily_disponivel, monkeypatch):

    async def falha(self, **kwargs):
        msg = "Error 500: Internal server error."
        raise ValueError(msg)

    monkeypatch.setattr(tavily_disponivel, "raw_results_async", falha)

    ferramenta = get_provider("tavily").create_tool(max_results=3)
    with pytest.raises(SearchToolError, match="Error 500") as erro:
        asyncio.run(ferramenta.ainvoke({"query": "x"}))
    assert erro.value.status_code == 500


def test_tavily_sem_resultado_continua_sendo_mensagem_ao_modelo(tavily_disponivel, monkeypatch):
    monkeypatch.setattr(tavily_disponivel, "raw_results", lambda self, **kwargs: {"results": []})

    ferramenta = get_provider("tavily").create_tool(max_results=3)
    assert "No search results" in str(ferramenta.invoke({"query": "x"}))


def test_tavily_com_resultado_devolve_a_resposta_ao_modelo(tavily_disponivel, monkeypatch):
    resultados = {"results": [{"title": "Bula", "url": "https://exemplo.org", "content": "x"}]}
    monkeypatch.setattr(tavily_disponivel, "raw_results", lambda self, **kwargs: resultados)

    ferramenta = get_provider("tavily").create_tool(max_results=3)
    resposta = ferramenta.invoke({"query": "dipirona"})

    assert resposta["results"] == resultados["results"]


# =============================================================================
# Teto de buscas por execução
# =============================================================================


def _chamar_agente(monkeypatch, config, mensagens=(), resposta=None):

    capturado = {}
    resposta = resposta if resposta is not None else Resposta(campo="ok")

    class AgenteFalso:
        def invoke(self, _payload, config=None):
            capturado["config"] = config
            return {"structured_response": resposta, "messages": list(mensagens)}

    def create_agent(**kwargs):
        capturado.update(kwargs)
        return AgenteFalso()

    class FerramentaFalsa:
        name = "busca_web"

    monkeypatch.setattr("dataframeit.llm._create_langchain_llm", lambda *a, **k: object())
    monkeypatch.setattr("langchain.agents.create_agent", create_agent)
    with patch("dataframeit.agent.get_provider") as get_provider:
        provider = MagicMock()
        provider.name = "tavily"
        provider.create_tool = lambda **kwargs: FerramentaFalsa()
        provider.calculate_credits.side_effect = lambda search_count, **kw: search_count
        get_provider.return_value = provider
        resultado = call_agent("t", type(resposta), "Responda {texto}", config, save_trace="full")
    return capturado, resultado


class RespostaQueSerializaPeloAlias(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)
    campo: str = Field(alias="Campo")


def test_agente_devolve_o_campo_pelo_nome_com_serialize_by_alias(monkeypatch):
    """A resposta do agente chega à coluna do campo, e não sob o alias do dump."""
    _, resultado = _chamar_agente(
        monkeypatch,
        config_de_busca(provider="openai"),
        resposta=RespostaQueSerializaPeloAlias(Campo="ok"),
    )

    assert resultado["data"] == {"campo": "ok"}


def test_agente_recebe_o_teto_de_buscas(monkeypatch):

    capturado, _ = _chamar_agente(
        monkeypatch, config_de_busca(provider="openai", max_search_calls=4)
    )
    assert capturado["config"]["recursion_limit"] == 3 * 4 + 20
    assert len(capturado["config"]["callbacks"]) == 1

    limites = [m for m in capturado["middleware"] if isinstance(m, ToolCallLimitMiddleware)]
    assert len(limites) == 1
    assert limites[0].run_limit == 4
    assert limites[0].tool_name == "busca_web"
    assert limites[0].exit_behavior == "continue"


def test_busca_bloqueada_pelo_teto_nao_conta(monkeypatch):

    mensagens = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "busca_web", "args": {"query": "a"}, "id": "1"},
                {"name": "busca_web", "args": {"query": "b"}, "id": "2"},
            ],
        ),
        ToolMessage(content="resultado", tool_call_id="1", name="busca_web"),
        ToolMessage(
            content="Tool call limit exceeded. Do not call 'busca_web' again.",
            tool_call_id="2",
            name="busca_web",
            status="error",
        ),
        AIMessage(
            content="", tool_calls=[{"name": "Resposta", "args": {"campo": "ok"}, "id": "3"}]
        ),
    ]
    _, resultado = _chamar_agente(monkeypatch, config_de_busca(provider="openai"), mensagens)

    assert resultado["usage"]["search_count"] == 1
    assert resultado["trace"]["search_queries"] == ["a"]
    assert resultado["trace"]["total_tool_calls"] == 3


# =============================================================================
# max_search_calls na API
# =============================================================================


@pytest.mark.parametrize("valor", [0, True, 2.5])
def test_max_search_calls_invalido(valor):
    with pytest.raises(ValueError, match="max_search_calls"):
        executar_com_busca(Resposta, sem_chamadas=True, max_search_calls=valor)


@pytest.mark.parametrize("valor", [3, np.int64(3)], ids=["int", "int_do_numpy"])
def test_max_search_calls_chega_ao_agente(valor):
    call_agent = executar_com_busca(Resposta, max_search_calls=valor)
    config = call_agent.call_args.args[3]
    assert config.search_config.max_search_calls == 3


def test_max_search_calls_por_campo_e_por_grupo():
    class Modelo(BaseModel):
        a: str = Field(json_schema_extra={"max_search_calls": 2})
        b: str = ""
        c: str = ""

    limites = {}

    def falso(text, model, prompt, config, save_trace=None):
        limites[tuple(model.model_fields)] = config.search_config.max_search_calls
        return {"data": dict.fromkeys(model.model_fields, "x"), "usage": {}}

    with patch("dataframeit.agent.call_agent", side_effect=falso):
        dataframeit(
            pd.DataFrame({"texto": ["t"]}),
            questions=Modelo,
            prompt="{texto}",
            use_search=True,
            search_per_field=True,
            track_tokens=False,
            search_groups={"g": {"fields": ["b", "c"], "max_search_calls": 5}},
        )

    assert limites == {("a",): 2, ("b", "c"): 5}


def test_max_search_calls_invalido_por_campo():
    class Modelo(BaseModel):
        a: str = Field(json_schema_extra={"max_search_calls": 0})

    with pytest.raises(ValueError, match="Campo 'a': max_search_calls"):
        executar_com_busca(Modelo, sem_chamadas=True, search_per_field=True)


@pytest.mark.parametrize("chave", ["prompt", "prompt_replace", "prompt_append"])
def test_prompt_nao_texto_por_campo_e_recusado_antes_de_processar(chave):
    class Item(BaseModel):
        nome: str = Field(json_schema_extra={chave: ["não", "é", "texto"]})

    class Modelo(BaseModel):
        a: str = Field(json_schema_extra={chave: 123})
        itens: list[Item] = []

    with pytest.raises(ValueError, match=f"Campo 'a': {chave} deve ser texto, não int"):
        executar_com_busca(Modelo, sem_chamadas=True, search_per_field=True)

    class SoAninhado(BaseModel):
        itens: list[Item] = []

    with pytest.raises(ValueError, match=f"Campo 'itens.nome': {chave} deve ser texto, não list"):
        executar_com_busca(SoAninhado, sem_chamadas=True, search_per_field=True)


def test_prompt_none_por_campo_e_aceito():
    class Modelo(BaseModel):
        a: str = Field(json_schema_extra={"prompt": None, "prompt_append": "Seja breve."})

    prompt = executar_com_busca(Modelo, search_per_field=True).call_args.args[2]
    assert prompt.endswith("Seja breve.")


def test_prompt_nao_texto_por_grupo_e_recusado_antes_de_processar():
    class Modelo(BaseModel):
        b: str = ""
        c: str = ""

    with pytest.raises(ValueError, match="Grupo 'g': prompt deve ser texto, não int"):
        executar_com_busca(
            Modelo,
            sem_chamadas=True,
            search_per_field=True,
            search_groups={"g": {"fields": ["b", "c"], "prompt": 123}},
        )


def test_trace_nao_confunde_structured_output_com_busca():

    mensagens = [
        SimpleNamespace(
            type="ai",
            content="",
            tool_calls=[
                {"name": "ResearchResult", "args": {"query": "nao e busca"}, "id": "9"},
            ],
        ),
    ]
    trace = _extract_trace({"messages": mensagens}, "m", 0.1, "full", None, "busca_web")
    assert trace["search_queries"] == []
    assert trace["total_tool_calls"] == 1


def test_max_search_calls_invalido_por_grupo():
    class Modelo(BaseModel):
        b: str = ""
        c: str = ""

    with pytest.raises(ValueError, match="max_search_calls"):
        executar_com_busca(
            Modelo,
            sem_chamadas=True,
            search_per_field=True,
            search_groups={"g": {"fields": ["b", "c"], "max_search_calls": 0}},
        )


def test_max_search_calls_padrao_e_10():
    assert SearchConfig().max_search_calls == 10
    config = executar_com_busca(Resposta).call_args.args[3]
    assert config.search_config.max_search_calls == 10


def test_sem_resultados_nao_conta_como_busca_bloqueada():
    """ "Sem resultados" é ToolMessage com status 'error', mas a busca aconteceu."""

    mensagens = [
        AIMessage(
            content="", tool_calls=[{"name": "busca_web", "args": {"query": "a"}, "id": "1"}]
        ),
        ToolMessage(
            content="No search results found for 'a'.",
            tool_call_id="1",
            name="busca_web",
            status="error",
        ),
        ToolMessage(
            content="Tool call limit exceeded. Do not call 'busca_web' again.",
            tool_call_id="2",
            name="busca_web",
            status="success",
        ),
    ]
    assert _blocked_tool_call_ids(mensagens) == set()


class ModeloQueSempreBusca(GenericFakeChatModel):
    """Modelo falso que responde a toda chamada com as mensagens dadas, sem ver ferramentas."""

    @override
    def bind_tools(self, tools, **kwargs):
        return self


class _SempreBusca:
    """Mensagens infinitas, cada uma chamando a ferramenta; conta as geradas em `chamadas`.

    É um iterador de classe, e não um gerador: no modo paralelo, as linhas
    pedem a próxima mensagem de threads diferentes, e o gerador pedido por
    duas ao mesmo tempo levanta "generator already executing". O `next` do
    `itertools.count` é uma chamada só do interpretador.
    """

    def __init__(self, ferramenta, chamadas=None):
        self._ferramenta = ferramenta
        self._chamadas = chamadas
        self._contador = itertools.count()

    def __iter__(self):
        return self

    def __next__(self):
        i = next(self._contador)
        if self._chamadas is not None:
            self._chamadas.append(i)
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": self._ferramenta,
                    "args": {"query": str(i)},
                    "id": f"c{i}",
                    "type": "tool_call",
                }
            ],
        )


def test_recursion_limit_interrompe_modelo_que_insiste_em_buscar():
    """Com o teto e o limite de passos, um modelo que ignora o bloqueio para cedo."""

    chamadas = []

    def busca(query: str) -> str:
        """Busca."""
        return "x"

    agente = create_agent(
        model=ModeloQueSempreBusca(messages=_SempreBusca("busca", chamadas)),
        tools=[StructuredTool.from_function(busca, name="busca")],
        response_format=ToolStrategy(Resposta),
        middleware=[
            ToolCallLimitMiddleware(tool_name="busca", run_limit=2, exit_behavior="continue")
        ],
    )
    with pytest.raises(GraphRecursionError):
        agente.invoke(
            {"messages": [("user", "q")]}, config={"recursion_limit": _recursion_limit(2)}
        )
    assert len(chamadas) < 20


def _dataframeit_com_modelo_que_so_busca(monkeypatch, modelo, **opcoes):
    """Agente do LangChain de verdade, com um modelo que nunca responde; devolve saída e buscas."""
    buscas = []

    def busca_web(query: str) -> str:
        """Busca."""
        buscas.append(query)
        return "x"

    provider = MagicMock()
    provider.name = "tavily"
    provider.create_tool = lambda **kwargs: StructuredTool.from_function(
        busca_web, name="busca_web"
    )
    provider.calculate_credits.side_effect = lambda search_count, **kwargs: search_count
    monkeypatch.setattr(
        "dataframeit.llm._create_langchain_llm",
        lambda *a, **k: ModeloQueSempreBusca(messages=_SempreBusca("busca_web")),
    )
    with patch("dataframeit.agent.get_provider", return_value=provider):
        resultado = dataframeit(
            pd.DataFrame({"texto": ["a"]}),
            questions=modelo,
            prompt="{texto}",
            use_search=True,
            max_retries=3,
            base_delay=0.0,
            max_delay=0.0,
            max_search_calls=2,
            **opcoes,
        )
    return resultado, buscas


class DoisCampos(BaseModel):
    campo: str
    outro: str


@pytest.mark.parametrize(
    ("modelo", "opcoes"),
    [
        (Resposta, {}),
        (Resposta, {"search_per_field": True}),
        (
            DoisCampos,
            {"search_per_field": True, "search_groups": {"g": {"fields": ["campo", "outro"]}}},
        ),
    ],
    ids=["linha", "campo", "grupo"],
)
def test_limite_de_passos_encerra_a_linha_sem_repetir_as_buscas(monkeypatch, modelo, opcoes):
    with (
        pytest.warns(UserWarning, match="RESPOSTA FORA DO CONTRATO DE SAÍDA"),
        pytest.warns(UserWarning, match=r"não-recuperável detectado \(ProviderOutputError\)"),
    ):
        resultado, buscas = _dataframeit_com_modelo_que_so_busca(monkeypatch, modelo, **opcoes)

    # Uma execução só do agente, com as 2 buscas do teto.
    assert len(buscas) == 2
    assert resultado["_dataframeit_status"].tolist() == ["error"]
    [detalhes] = resultado["_error_details"]
    assert "limite de 26 passos" in detalhes
    assert "max_search_calls" in detalhes


@pytest.mark.parametrize("chamada_final", [False, True])
def test_limite_de_passos_leva_o_uso_no_registro_da_falha(
    monkeypatch, registro_da_falha, chamada_final
):
    execucoes = []
    esgotado = GraphRecursionError("Recursion limit of 50 reached")

    class AgenteQueNaoTermina:
        def invoke(self, _payload, config):
            execucoes.append(1)
            [captura] = config["callbacks"]
            captura.usage["input_tokens"] = 7
            captura.search_count = 2
            raise esgotado

    provider = MagicMock()
    provider.calculate_credits.side_effect = lambda search_count, **kwargs: search_count
    agente = SearchAgent(
        agent=cast("Any", AgenteQueNaoTermina()),
        provider=provider,
        tool_name="busca_web",
        final_answer=MagicMock() if chamada_final else None,
    )

    with (
        pytest.warns(UserWarning, match="não-recuperável"),
        pytest.raises(ProviderOutputError, match="limite de 50 passos") as erro,
    ):
        call_agent(
            "t",
            Resposta,
            "{texto}",
            dataclasses.replace(config_de_busca(), max_retries=3),
            search_agent=cast("Any", lambda: agente),
        )

    assert len(execucoes) == 1
    assert erro.value.__cause__ is esgotado
    registro = registro_da_falha(erro.value)
    assert registro.attempts == 1
    assert registro.usage["input_tokens"] == 7
    assert registro.usage["search_count"] == 2
    assert registro.usage["search_credits"] == 2


def test_chamada_da_busca_sem_consulta_conta_mas_nao_entra_no_trace(monkeypatch):
    """O modelo pode chamar a busca sem o argumento query; não há consulta a registrar."""

    mensagens = [
        AIMessage(content="", tool_calls=[{"name": "busca_web", "args": {}, "id": "1"}]),
        ToolMessage(content="resultado", tool_call_id="1", name="busca_web"),
    ]
    _, resultado = _chamar_agente(monkeypatch, config_de_busca(provider="openai"), mensagens)

    assert resultado["trace"]["search_queries"] == []
    assert resultado["trace"]["total_tool_calls"] == 1
    assert resultado["usage"]["search_count"] == 1


@pytest.mark.parametrize("paralelo", [1, 2])
@pytest.mark.parametrize("por_campo", [False, True])
def test_agente_sem_resposta_estruturada_vira_erro_da_linha(monkeypatch, por_campo, paralelo):
    chamadas = []

    class AgenteSemResposta:
        def invoke(self, payload, config=None):
            chamadas.append(payload)
            return {"messages": []}

    class FerramentaFalsa:
        name = "busca_web"

    monkeypatch.setattr("dataframeit.llm._create_langchain_llm", lambda *a, **k: object())
    monkeypatch.setattr("langchain.agents.create_agent", lambda **kwargs: AgenteSemResposta())
    provider = MagicMock()
    provider.create_tool = lambda **kwargs: FerramentaFalsa()
    with (
        patch("dataframeit.agent.get_provider", return_value=provider),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        resultado = dataframeit(
            pd.DataFrame({"texto": ["a", "b"]}),
            questions=Resposta,
            prompt="{texto}",
            use_search=True,
            search_per_field=por_campo,
            max_retries=2,
            base_delay=0.0,
            max_delay=0.0,
            parallel_requests=paralelo,
            track_tokens=False,
        )

    assert resultado["_dataframeit_status"].tolist() == ["error", "error"]
    assert len(chamadas) == 4
    assert (
        resultado["_error_details"].tolist()
        == ["[Falhou após 2 tentativa(s)] ValueError: Agente não retornou resposta estruturada"] * 2
    )


# =============================================================================
# Falha da busca dentro do agente
# =============================================================================


def _rodar_agente_real_com_tavily(tavily_disponivel, monkeypatch, mensagem, **kwargs):
    """Agente do LangChain de verdade, com a ferramenta do Tavily cujo cliente falha.

    Devolve a saída e a lista com uma entrada por chamada ao cliente do Tavily.
    """
    chamadas = []

    def falha(self, **kwargs):
        chamadas.append(1)
        raise ValueError(mensagem)

    monkeypatch.setattr(tavily_disponivel, "raw_results", falha)
    return _rodar_agente_real(monkeypatch, "tavily_search", **kwargs), chamadas


def _rodar_agente_real(monkeypatch, ferramenta, **kwargs):
    """Três linhas com o agente do LangChain de verdade e um modelo que sempre chama a ferramenta."""
    monkeypatch.setattr(
        "dataframeit.llm._create_langchain_llm",
        lambda *a, **k: ModeloQueSempreBusca(messages=_SempreBusca(ferramenta)),
    )
    return dataframeit(
        pd.DataFrame({"texto": ["a", "b", "c"]}),
        questions=Resposta,
        prompt="{texto}",
        provider="openai",
        use_search=True,
        max_retries=3,
        base_delay=0.0,
        max_delay=0.0,
        track_tokens=False,
        rate_limit_delay=1.0,
        **kwargs,
    )


@pytest.mark.parametrize("paralelo", [1, 2])
def test_chave_invalida_do_tavily_aponta_a_chave_do_tavily(
    tavily_disponivel, monkeypatch, recwarn, paralelo
):
    resultado, _ = _rodar_agente_real_com_tavily(
        tavily_disponivel,
        monkeypatch,
        "Error 401: Unauthorized: missing or invalid API key.",
        parallel_requests=paralelo,
    )

    assert resultado["_dataframeit_status"].tolist() == ["error"] * 3
    falhas = [str(w.message) for w in recwarn if "Falha ao processar linha" in str(w.message)]
    assert len(falhas) == 3
    assert all("TAVILY_API_KEY" in falha for falha in falhas)
    assert not any("OPENAI_API_KEY" in falha for falha in falhas)


@pytest.mark.parametrize("paralelo", [1, 2])
def test_limite_do_plano_do_tavily_interrompe_a_execucao(tavily_disponivel, monkeypatch, paralelo):
    with pytest.warns(
        UserWarning,
        match=r"interrompida.*limite de uso do plano do Tavily.*use_search=False.*renovação do período",
    ):
        resultado, chamadas = _rodar_agente_real_com_tavily(
            tavily_disponivel,
            monkeypatch,
            "Error 432: This request exceeds your plan's set usage limit.",
            parallel_requests=paralelo,
        )

    # Sem nova tentativa da linha, e sem despachar as seguintes: no paralelo,
    # só as que já estavam em voo.
    assert len(chamadas) <= paralelo
    status = resultado["_dataframeit_status"]
    assert "error" not in status.tolist()
    assert status.isna().all()


@pytest.mark.parametrize("paralelo", [1, 2])
def test_credito_esgotado_do_exa_interrompe_a_execucao(monkeypatch, paralelo):
    chamadas = _exa_que_falha(
        monkeypatch,
        ValueError('Request failed with status code 402: {"error":"x","tag":"NO_MORE_CREDITS"}'),
    )
    with pytest.warns(
        UserWarning,
        match=r"interrompida.*crédito ou orçamento do Exa esgotado.*use_search=False.*renovação do período",
    ):
        resultado = _rodar_agente_real(
            monkeypatch,
            "exa_search",
            search_provider="exa",
            parallel_requests=paralelo,
        )

    assert len(chamadas) <= paralelo
    status = resultado["_dataframeit_status"]
    assert "error" not in status.tolist()
    assert status.isna().all()
