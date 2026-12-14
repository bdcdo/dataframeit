"""Testes para suporte a múltiplos provedores de busca (Tavily e Exa)."""

import inspect
import os
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import UUID

import pandas as pd
import pytest
from pydantic import BaseModel, Field

from dataframeit.agent import _extract_usage, call_agent
from dataframeit.core import dataframeit
from dataframeit.errors import get_friendly_error_message, validate_search_dependencies
from dataframeit.llm import LLMConfig, SearchConfig
from dataframeit.search import ExaProvider, TavilyProvider, get_available_providers, get_provider


class SampleModel(BaseModel):
    """Modelo de teste."""

    campo: str = Field(description="Campo de teste")


# =============================================================================
# Testes de registro de provedores
# =============================================================================


def test_get_provider_tavily():
    """Verifica que get_provider retorna TavilyProvider."""

    provider = get_provider("tavily")
    assert isinstance(provider, TavilyProvider)
    assert provider.name == "tavily"


def test_get_provider_exa():
    """Verifica que get_provider retorna ExaProvider."""

    provider = get_provider("exa")
    assert isinstance(provider, ExaProvider)
    assert provider.name == "exa"


def test_get_provider_invalid():
    """Verifica que get_provider levanta erro para provedor inválido."""

    with pytest.raises(ValueError, match="não suportado") as exc_info:
        get_provider("invalid_provider")

    assert "não suportado" in str(exc_info.value)


def test_get_available_providers():
    """Verifica lista de provedores disponíveis."""

    providers = get_available_providers()
    assert "tavily" in providers
    assert "exa" in providers


# =============================================================================
# Testes de TavilyProvider
# =============================================================================


def test_tavily_provider_properties():
    """Verifica propriedades do TavilyProvider."""

    provider = TavilyProvider()
    assert provider.name == "tavily"
    assert provider.env_var == "TAVILY_API_KEY"
    assert provider.package_name == "langchain_tavily"
    assert provider.install_name == "langchain-tavily"
    assert "tavily" in provider.signup_url.lower()


def test_tavily_calculate_credits_basic():
    """Verifica cálculo de créditos Tavily com depth basic."""

    provider = TavilyProvider()
    creditos = provider.calculate_credits(search_count=3, search_depth="basic")
    assert creditos == 3  # 3 buscas x 1 crédito


def test_tavily_calculate_credits_advanced():
    """Verifica cálculo de créditos Tavily com depth advanced."""

    provider = TavilyProvider()
    creditos = provider.calculate_credits(search_count=3, search_depth="advanced")
    assert creditos == 6  # 3 buscas x 2 créditos


# =============================================================================
# Testes de ExaProvider
# =============================================================================


def test_exa_provider_properties():
    """Verifica propriedades do ExaProvider."""

    provider = ExaProvider()
    assert provider.name == "exa"
    assert provider.env_var == "EXA_API_KEY"
    assert provider.package_name == "langchain_exa"
    assert provider.install_name == "langchain-exa"
    assert "exa" in provider.signup_url.lower()


def test_exa_calculate_credits_small_results():
    """Verifica cálculo de créditos Exa com <=25 resultados."""

    provider = ExaProvider()
    creditos = provider.calculate_credits(search_count=3, max_results=10)
    assert creditos == 3  # 3 buscas x 1 crédito


def test_exa_calculate_credits_large_results():
    """Verifica cálculo de créditos Exa com >25 resultados."""

    provider = ExaProvider()
    creditos = provider.calculate_credits(search_count=3, max_results=50)
    assert creditos == 15  # 3 buscas x 5 créditos


# =============================================================================
# Testes de SearchConfig com provider
# =============================================================================


def test_search_config_default_provider():
    """Verifica que provider padrão é 'tavily'."""

    config = SearchConfig()
    assert config.provider == "tavily"


def test_search_config_exa_provider():
    """Verifica criação de SearchConfig com provider exa."""

    config = SearchConfig(enabled=True, provider="exa")
    assert config.provider == "exa"


# =============================================================================
# Testes de validação de dependências
# =============================================================================


def test_validate_search_dependencies_tavily():
    """Verifica validação de dependências Tavily."""

    original = os.environ.get("TAVILY_API_KEY")
    try:
        os.environ["TAVILY_API_KEY"] = "test-key"

        with patch("importlib.import_module") as mock_import:
            mock_import.return_value = MagicMock()
            # Não deve levantar exceção
            validate_search_dependencies("tavily")
    finally:
        if original is not None:
            os.environ["TAVILY_API_KEY"] = original
        elif "TAVILY_API_KEY" in os.environ:
            del os.environ["TAVILY_API_KEY"]


def test_validate_search_dependencies_exa():
    """Verifica validação de dependências Exa."""

    original = os.environ.get("EXA_API_KEY")
    try:
        os.environ["EXA_API_KEY"] = "test-key"

        with patch("importlib.import_module") as mock_import:
            mock_import.return_value = MagicMock()
            # Não deve levantar exceção
            validate_search_dependencies("exa")
    finally:
        if original is not None:
            os.environ["EXA_API_KEY"] = original
        elif "EXA_API_KEY" in os.environ:
            del os.environ["EXA_API_KEY"]


def test_validate_search_dependencies_exa_missing_package():
    """Verifica erro quando langchain-exa não está instalado."""

    with patch("importlib.import_module") as mock_import:

        def side_effect(name):
            if name == "langchain_exa":
                msg = "No module named 'langchain_exa'"
                raise ImportError(msg)
            return MagicMock()

        mock_import.side_effect = side_effect

        with pytest.raises(ImportError) as exc_info:
            validate_search_dependencies("exa")

        assert "langchain-exa" in str(exc_info.value) or "langchain_exa" in str(exc_info.value)


def test_validate_search_dependencies_exa_missing_key():
    """Verifica erro quando EXA_API_KEY não está configurada."""

    original = os.environ.get("EXA_API_KEY")
    try:
        if "EXA_API_KEY" in os.environ:
            del os.environ["EXA_API_KEY"]

        with patch("importlib.import_module") as mock_import:
            mock_import.return_value = MagicMock()

            with pytest.raises(ValueError, match="EXA_API_KEY") as exc_info:
                validate_search_dependencies("exa")

            assert "EXA_API_KEY" in str(exc_info.value)
    finally:
        if original is not None:
            os.environ["EXA_API_KEY"] = original


def test_validate_search_dependencies_invalid_provider():
    """Verifica erro para provedor inválido."""

    with pytest.raises(ValueError, match="não suportado") as exc_info:
        validate_search_dependencies("invalid")

    assert "não suportado" in str(exc_info.value)


# =============================================================================
# Testes de parâmetro search_provider em dataframeit
# =============================================================================


def test_search_provider_default():
    """Verifica que search_provider='tavily' é o padrão."""

    sig = inspect.signature(dataframeit)
    assert sig.parameters["search_provider"].default == "tavily"


def test_search_provider_invalid_raises():
    """Verifica que search_provider inválido gera erro."""

    df = pd.DataFrame({"texto": ["teste"]})

    with patch("dataframeit.core.validate_provider_dependencies"):
        with pytest.raises(ValueError, match="search_provider") as exc_info:
            dataframeit(
                df,
                questions=SampleModel,
                prompt="Pesquise {texto}",
                use_search=True,
                search_provider="invalid",
            )

        assert "search_provider" in str(exc_info.value)


# =============================================================================
# Testes de criação de ferramenta via factory
# =============================================================================


def test_create_tool_tavily(monkeypatch):
    """Verifica que TavilyProvider.create_tool cria TavilySearch."""

    class DummyTavilySearch:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    # Mock do módulo langchain_tavily
    mock_module = types.SimpleNamespace(TavilySearch=DummyTavilySearch)
    monkeypatch.setitem(sys.modules, "langchain_tavily", mock_module)

    provider = TavilyProvider()
    tool = provider.create_tool(max_results=10, search_depth="advanced")

    assert isinstance(tool, DummyTavilySearch)
    assert tool.kwargs["max_results"] == 10
    assert tool.kwargs["search_depth"] == "advanced"


class _ClienteExa2:
    """Cliente do exa-py 2: o conteúdo vem pelo `contents` do search."""

    def __init__(self):
        self.chamadas = []

    def search(self, query, *, num_results=None, contents=None):
        self.chamadas.append(("search", query, {"num_results": num_results, "contents": contents}))
        return "resultados"

    def search_and_contents(self, query, **kwargs):
        pytest.fail("o search_and_contents é deprecado no exa-py 2")


class _ClienteExa1:
    """Cliente do exa-py 1: o search não aceita `contents`."""

    def __init__(self):
        self.chamadas = []

    def search(self, query, *, num_results=None):
        pytest.fail("o search do exa-py 1 não traz o conteúdo")

    def search_and_contents(self, query, **kwargs):
        self.chamadas.append(("search_and_contents", query, kwargs))
        return "resultados"


@pytest.mark.parametrize(
    ("classe_do_cliente", "chamada_esperada"),
    [
        (
            _ClienteExa2,
            (
                "search",
                "dipirona",
                {"num_results": 15, "contents": {"text": {"max_characters": 1000}}},
            ),
        ),
        (
            _ClienteExa1,
            (
                "search_and_contents",
                "dipirona",
                {"num_results": 15, "text": {"max_characters": 1000}},
            ),
        ),
    ],
)
def test_create_tool_exa(monkeypatch, classe_do_cliente, chamada_esperada):
    """A ferramenta do Exa fixa max_results e o limite de texto na chamada ao cliente.

    ExaSearchResults aceita num_results no construtor sem usá-lo; por isso a
    classe falsa tem cliente, e o teste confere os argumentos da busca, no
    search do exa-py 2 e no search_and_contents do exa-py 1.
    """

    cliente = classe_do_cliente()

    class DummyExaSearchResults:
        name = "exa_search_results_json"
        description = "Exa Search"

        def __init__(self, **kwargs):
            self.client = cliente

    mock_module = types.SimpleNamespace(ExaSearchResults=DummyExaSearchResults)
    monkeypatch.setitem(sys.modules, "langchain_exa", mock_module)

    tool = ExaProvider().create_tool(max_results=15)
    tool.invoke({"query": "dipirona"})

    assert tool.name == "exa_search_results_json"
    assert set(tool.args) == {"query"}
    assert cliente.chamadas == [chamada_esperada]


# =============================================================================
# Testes de _extract_usage com provider
# =============================================================================


def test_extract_usage_includes_provider_name():
    """Verifica que _extract_usage inclui nome do provider."""

    provider = TavilyProvider()
    search_config = SearchConfig(enabled=True, provider="tavily")

    mock_result = {
        "messages": [
            MagicMock(
                usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
                tool_calls=[{"name": "tavily_search"}],
            ),
        ],
    }

    usage = _extract_usage(mock_result, provider, search_config, "tavily_search")

    assert usage["search_provider"] == "tavily"


def test_extract_usage_with_exa_provider():
    """Verifica _extract_usage com ExaProvider."""

    provider = ExaProvider()
    search_config = SearchConfig(enabled=True, provider="exa", max_results=10)

    mock_result = {
        "messages": [
            MagicMock(
                usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
                tool_calls=[
                    {"name": "exa_search_results_json"},
                    {"name": "exa_search_results_json"},
                ],
            ),
        ],
    }

    usage = _extract_usage(mock_result, provider, search_config, "exa_search_results_json")

    assert usage["search_provider"] == "exa"
    assert usage["search_count"] == 2
    # Exa: 2 buscas x 1 crédito (max_results <= 25)
    assert usage["search_credits"] == 2


def test_extract_usage_accumulates_reasoning_tokens():
    """#65: reasoning tokens (GPT-5, o-series) devem ser extraídos de output_token_details."""

    provider = TavilyProvider()
    search_config = SearchConfig(enabled=True, provider="tavily")

    # Duas mensagens com reasoning tokens — simula multi-agent (gpt-5 + reasoning_effort)
    mock_result = {
        "messages": [
            MagicMock(
                usage_metadata={
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "total_tokens": 150,
                    "output_token_details": {"reasoning": 40},
                },
                tool_calls=[],
            ),
            MagicMock(
                usage_metadata={
                    "input_tokens": 80,
                    "output_tokens": 30,
                    "total_tokens": 110,
                    "output_token_details": {"reasoning": 25},
                },
                tool_calls=[],
            ),
        ],
    }

    usage = _extract_usage(mock_result, provider, search_config, "tavily_search")

    assert usage["reasoning_tokens"] == 65
    assert usage["input_tokens"] == 180
    assert usage["output_tokens"] == 80


def test_extract_usage_reasoning_tokens_default_zero():
    """Se `output_token_details` está ausente, reasoning_tokens deve ser 0 (sem quebrar)."""

    provider = TavilyProvider()
    search_config = SearchConfig(enabled=True, provider="tavily")

    mock_result = {
        "messages": [
            MagicMock(
                usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
                tool_calls=[],
            ),
        ],
    }

    usage = _extract_usage(mock_result, provider, search_config, "tavily_search")
    assert usage["reasoning_tokens"] == 0


# =============================================================================
# Testes de mensagens de erro amigáveis
# =============================================================================


def test_exa_authentication_error_message():
    """Verifica mensagem amigável para erro de autenticação Exa."""

    # Criar erro específico do Exa
    # A função get_friendly_error_message verifica padrões no error_str
    class ExaError(Exception):
        pass

    # Usar erro com "exa" e um padrão de API key que não seja capturado pelo genérico primeiro
    error = ExaError("Exa: Invalid api_key provided")
    msg = get_friendly_error_message(error)

    # O título é o da Exa; a caixa genérica de autenticação do LLM não serve.
    assert "ERRO DE AUTENTICAÇÃO EXA" in msg


# =============================================================================
# Testes de integração com call_agent
# =============================================================================


def test_call_agent_uses_provider_factory(monkeypatch):
    """Verifica que call_agent usa factory para criar ferramenta."""

    class DummyAgent:
        def invoke(self, _payload, config=None):
            return {"structured_response": SampleModel(campo="ok"), "messages": []}

    class DummySearchTool:
        def __init__(self, **kwargs):
            self.name = "search"

    dummy_llm = object()
    captured_tools = []

    def fake_create_agent(*, model, tools, response_format, **kwargs):
        captured_tools.extend(tools)
        return DummyAgent()

    monkeypatch.setattr("dataframeit.llm._create_langchain_llm", lambda *args, **kwargs: dummy_llm)
    monkeypatch.setattr("langchain.agents.create_agent", fake_create_agent)

    # Mock do provider (no caminho correto: dataframeit.agent.get_provider)
    def mock_create_tool(**kwargs):
        return DummySearchTool(**kwargs)

    with patch("dataframeit.agent.get_provider") as mock_get_provider:
        mock_provider = MagicMock()
        mock_provider.name = "tavily"
        mock_provider.create_tool = mock_create_tool
        mock_provider.calculate_credits.return_value = 0
        mock_get_provider.return_value = mock_provider

        config = LLMConfig(
            model="gpt-4o-mini",
            provider="openai",
            api_key=None,
            max_retries=1,
            base_delay=0.0,
            max_delay=0.0,
            rate_limit_delay=0.0,
            model_kwargs={},
            search_config=SearchConfig(enabled=True, provider="tavily"),
        )

        call_agent("teste", SampleModel, "Responda {texto}", config)

        # Verifica que a factory foi chamada
        mock_get_provider.assert_called_once_with("tavily")

        # Verifica que a ferramenta foi criada e passada
        assert len(captured_tools) == 1


def test_call_agent_sem_resposta_estruturada_conta_uso_na_falha():
    """A resposta sem dados ainda consumiu tokens e créditos da busca."""

    class AgenteSemResposta:
        def invoke(self, _payload, config=None):
            return {
                "messages": [
                    SimpleNamespace(
                        type="ai",
                        usage_metadata={
                            "input_tokens": 12,
                            "output_tokens": 4,
                            "total_tokens": 16,
                        },
                        tool_calls=[{"name": "busca_web", "args": {}, "id": "1"}],
                    )
                ]
            }

    provider = MagicMock()
    provider.name = "tavily"
    provider.calculate_credits.return_value = 1
    config = LLMConfig(
        model="m",
        provider="openai",
        api_key=None,
        max_retries=1,
        base_delay=0,
        max_delay=0,
        rate_limit_delay=0,
        search_config=SearchConfig(enabled=True, provider="tavily"),
    )
    built = SimpleNamespace(agent=AgenteSemResposta(), provider=provider, tool_name="busca_web")

    with (
        patch("dataframeit.agent.build_search_agent", return_value=built),
        pytest.raises(ValueError, match="resposta estruturada") as erro,
    ):
        call_agent("texto", SampleModel, "Responda {texto}", config)

    assert erro.value.row_usage["input_tokens"] == 12  # ty: ignore[unresolved-attribute]
    assert erro.value.row_usage["search_count"] == 1  # ty: ignore[unresolved-attribute]
    assert erro.value.row_usage["search_credits"] == 1  # ty: ignore[unresolved-attribute]


@pytest.mark.parametrize("busca_concluida", [False, True])
def test_call_agent_preserva_uso_quando_invoke_levanta(busca_concluida):
    """O agente pode levantar depois de concluir chamadas já cobradas."""

    class AgenteQueFalha:
        def invoke(self, _payload, config=None):
            assert config is not None
            capture = config["callbacks"][0]
            capture.on_llm_end(
                SimpleNamespace(
                    generations=[
                        [
                            SimpleNamespace(
                                message=SimpleNamespace(
                                    usage_metadata={
                                        "input_tokens": 9,
                                        "output_tokens": 2,
                                        "total_tokens": 11,
                                    }
                                )
                            )
                        ]
                    ]
                )
            )
            capture.on_tool_start({"name": "outra_ferramenta"}, "consulta", run_id=UUID(int=2))
            capture.on_tool_end("resultado", run_id=UUID(int=2))
            if busca_concluida:
                capture.on_tool_start({"name": "busca_web"}, "consulta", run_id=UUID(int=1))
                capture.on_tool_end("resultado", run_id=UUID(int=1))
            msg = "falha após a busca"
            raise RuntimeError(msg)

    provider = MagicMock()
    provider.name = "tavily"
    provider.calculate_credits.return_value = 1
    config = LLMConfig(
        model="m",
        provider="openai",
        api_key=None,
        max_retries=1,
        base_delay=0,
        max_delay=0,
        rate_limit_delay=0,
        search_config=SearchConfig(enabled=True, provider="tavily"),
    )
    built = SimpleNamespace(agent=AgenteQueFalha(), provider=provider, tool_name="busca_web")

    with (
        patch("dataframeit.agent.build_search_agent", return_value=built),
        pytest.raises(RuntimeError, match="falha após a busca") as erro,
    ):
        call_agent("texto", SampleModel, "Responda {texto}", config)

    assert erro.value.row_usage["total_tokens"] == 11  # ty: ignore[unresolved-attribute]
    assert erro.value.row_usage.get("search_credits", 0) == int(busca_concluida)  # ty: ignore[unresolved-attribute]


def test_call_agent_conta_so_chamadas_da_ferramenta_de_busca(monkeypatch):
    """O nome do modelo de structured output não conta como busca, mesmo contendo "search"."""

    class ResearchResult(BaseModel):
        campo: str

    mensagens = [
        SimpleNamespace(type="ai", tool_calls=[{"name": "busca_web", "args": {}, "id": "1"}]),
        SimpleNamespace(type="ai", tool_calls=[{"name": "ResearchResult", "args": {}, "id": "2"}]),
        SimpleNamespace(type="ai", tool_calls=[{"name": "NestedSearch_x", "args": {}, "id": "3"}]),
    ]

    class AgenteFalso:
        def invoke(self, _payload, config=None):
            return {"structured_response": ResearchResult(campo="ok"), "messages": mensagens}

    class FerramentaFalsa:
        name = "busca_web"

    monkeypatch.setattr("dataframeit.llm._create_langchain_llm", lambda *a, **k: object())
    monkeypatch.setattr("langchain.agents.create_agent", lambda **kwargs: AgenteFalso())

    with patch("dataframeit.agent.get_provider") as get_provider:
        provider = MagicMock()
        provider.name = "tavily"
        provider.create_tool = lambda **kwargs: FerramentaFalsa()
        provider.calculate_credits.side_effect = lambda search_count, **kw: search_count
        get_provider.return_value = provider

        config = LLMConfig(
            model="m",
            provider="openai",
            api_key=None,
            max_retries=1,
            base_delay=0.0,
            max_delay=0.0,
            rate_limit_delay=0.0,
            search_config=SearchConfig(enabled=True, provider="tavily"),
        )
        resultado = call_agent("teste", ResearchResult, "Responda {texto}", config)

    assert resultado["usage"]["search_count"] == 1
    assert resultado["usage"]["search_credits"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
