"""Testes para suporte a múltiplos provedores de busca (Tavily e Exa)."""

import importlib
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest
from auxiliares_de_busca import config_de_busca
from auxiliares_de_caixa import linha_da_biblioteca, linha_do_pip
from pydantic import BaseModel, Field

from dataframeit.agent import _extract_usage, call_agent
from dataframeit.errors import validate_search_dependencies
from dataframeit.llm import SearchConfig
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

    with pytest.raises(ValueError, match="não suportado"):
        get_provider("invalid_provider")


def test_get_available_providers():
    """Verifica lista de provedores disponíveis."""

    providers = get_available_providers()
    assert "tavily" in providers
    assert "exa" in providers


# =============================================================================
# Testes de ExaProvider
# =============================================================================


def test_exa_calculate_credits_large_results():
    """Verifica cálculo de créditos Exa com >25 resultados."""

    provider = ExaProvider()
    creditos = provider.calculate_credits(search_count=3, max_results=50)
    assert creditos == 15  # 3 buscas x 5 créditos


# =============================================================================
# Testes de validação de dependências
# =============================================================================

_PROVEDORES_DE_BUSCA = [
    pytest.param(
        "tavily",
        "langchain_tavily",
        "langchain-tavily",
        "TAVILY_API_KEY",
        "Tavily Search",
        id="tavily",
    ),
    pytest.param(
        "exa",
        "exa_py",
        "exa-py",
        "EXA_API_KEY",
        "Exa Search",
        id="exa",
    ),
]


@pytest.mark.parametrize(
    ("search_provider", "pacote", "_instalar", "env_var", "_nome"),
    _PROVEDORES_DE_BUSCA,
)
def test_validate_search_dependencies_com_pacote_e_chave_passa(
    monkeypatch, search_provider, pacote, _instalar, env_var, _nome
):
    importados = []
    monkeypatch.setattr(importlib, "import_module", importados.append)
    monkeypatch.setenv(env_var, "test-key")

    validate_search_dependencies(search_provider)
    if search_provider == "tavily":
        validate_search_dependencies()
        assert importados == [pacote, pacote]
    else:
        assert importados == [pacote]


@pytest.mark.parametrize(
    ("search_provider", "pacote", "instalar", "_env_var", "nome"),
    _PROVEDORES_DE_BUSCA,
)
def test_validate_search_dependencies_pacote_ausente(
    monkeypatch, search_provider, pacote, instalar, _env_var, nome
):
    import_module = importlib.import_module

    def importar(modulo):
        if modulo == pacote:
            raise ImportError(modulo)
        return import_module(modulo)

    monkeypatch.setattr(importlib, "import_module", importar)

    with pytest.raises(ImportError) as exc_info:
        validate_search_dependencies(search_provider)

    linhas = str(exc_info.value).splitlines()
    assert linha_da_biblioteca(pacote, nome) in linhas
    assert linha_do_pip(instalar) in linhas


@pytest.mark.parametrize(
    ("search_provider", "_pacote", "_instalar", "env_var", "nome"),
    _PROVEDORES_DE_BUSCA,
)
def test_validate_search_dependencies_chave_ausente(
    monkeypatch, search_provider, _pacote, _instalar, env_var, nome
):
    monkeypatch.setattr(importlib, "import_module", lambda _modulo: None)
    monkeypatch.delenv(env_var, raising=False)

    with pytest.raises(ValueError, match=env_var) as exc_info:
        validate_search_dependencies(search_provider)

    assert f"CHAVE DE API DO {nome.upper()} NÃO CONFIGURADA" in str(exc_info.value)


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


def test_create_tool_exa(monkeypatch):
    """A ferramenta do Exa expõe só a consulta e cria o cliente com a chave do ambiente.

    O módulo exa_py falso dispensa o extra de busca; os argumentos da busca ficam
    em test_busca_web.py, com o exa_py real.
    """

    class ExaFalso:
        def __init__(self, api_key):
            # None faz o exa_py ler a chave de EXA_API_KEY.
            assert api_key is None

    monkeypatch.setitem(sys.modules, "exa_py", types.SimpleNamespace(Exa=ExaFalso))

    tool = ExaProvider().create_tool(max_results=15)

    assert tool.name == "exa_search"
    assert set(tool.args) == {"query"}


# =============================================================================
# Testes de _extract_usage com provider
# =============================================================================


def test_extract_usage_with_exa_provider():
    """Verifica _extract_usage com ExaProvider."""

    provider = ExaProvider()
    search_config = SearchConfig(enabled=True, provider="exa", max_results=10)

    mock_result = {
        "messages": [
            MagicMock(
                usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
                tool_calls=[
                    {"name": "exa_search"},
                    {"name": "exa_search"},
                ],
            ),
        ],
    }

    usage = _extract_usage(mock_result, provider, search_config, "exa_search")

    assert usage["search_provider"] == "exa"
    assert usage["search_count"] == 2
    # Exa: 2 buscas x 1 crédito (max_results <= 25)
    assert usage["search_credits"] == 2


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

        config = config_de_busca(model="gpt-4o-mini", provider="openai")

        call_agent("teste", SampleModel, "Responda {texto}", config)

        # Verifica que a factory foi chamada
        mock_get_provider.assert_called_once_with("tavily")

        # Verifica que a ferramenta foi criada e passada
        assert len(captured_tools) == 1


def test_call_agent_sem_resposta_estruturada_conta_uso_na_falha(registro_da_falha):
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
    config = config_de_busca(provider="openai")
    built = SimpleNamespace(
        agent=AgenteSemResposta(),
        provider=provider,
        tool_name="busca_web",
        final_answer=None,
        cache_marker=None,
    )

    with (
        patch("dataframeit.agent.build_search_agent", return_value=built),
        pytest.raises(ValueError, match="resposta estruturada") as erro,
    ):
        call_agent("texto", SampleModel, "Responda {texto}", config)

    uso = registro_da_falha(erro.value).usage
    assert uso["input_tokens"] == 12
    assert uso["search_count"] == 1
    assert uso["search_credits"] == 1


@pytest.mark.parametrize("busca_concluida", [False, True])
def test_call_agent_preserva_uso_quando_invoke_levanta(busca_concluida, registro_da_falha):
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
    config = config_de_busca(provider="openai")
    built = SimpleNamespace(
        agent=AgenteQueFalha(),
        provider=provider,
        tool_name="busca_web",
        final_answer=None,
        cache_marker=None,
    )

    with (
        patch("dataframeit.agent.build_search_agent", return_value=built),
        pytest.raises(RuntimeError, match="falha após a busca") as erro,
    ):
        call_agent("texto", SampleModel, "Responda {texto}", config)

    uso = registro_da_falha(erro.value).usage
    assert uso["total_tokens"] == 11
    assert uso.get("search_credits", 0) == int(busca_concluida)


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

        config = config_de_busca(provider="openai")
        resultado = call_agent("teste", ResearchResult, "Responda {texto}", config)

    assert resultado["usage"]["search_count"] == 1
    assert resultado["usage"]["search_credits"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
