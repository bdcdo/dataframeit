"""Cache de prompt nos providers de API: prefixo fixo marcado e chave de roteamento."""

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel

from dataframeit.agent import _extract_trace, build_search_agent, call_agent
from dataframeit.core import DEFAULT_MODELS, dataframeit
from dataframeit.llm import (
    LLMConfig,
    SearchConfig,
    _messages,
    _with_openai_cache_key,
    call_langchain,
    chat_model,
    history_cache_settings,
    prompt_cache_key,
    prompt_content,
)

TEMPLATE = "Instruções fixas.\n\nTexto a analisar:\n{texto}"
PREFIXO = "Instruções fixas.\n\nTexto a analisar:\n"
MARCA = {"type": "ephemeral"}
SEM_CORRECAO = {"ai": None, "human": None}


class Resposta(BaseModel):
    campo: str


class Outra(BaseModel):
    campo: str


def _config(provider, **kwargs):
    return LLMConfig(
        model="m",
        provider=provider,
        api_key="chave-falsa",
        max_retries=1,
        base_delay=0.0,
        max_delay=0.0,
        rate_limit_delay=0.0,
        **kwargs,
    )


def _corpo(config, mensagens):
    """Corpo da chamada que a integração LangChain montaria, sem enviá-la."""
    llm: Any = chat_model(config)
    return llm._get_request_payload(mensagens)


# =============================================================================
# Conteúdo do prompt
# =============================================================================


def test_sem_marcador_o_prompt_vai_em_texto():
    """OpenAI e Google guardam o prefixo sozinhos; o prompt segue como antes."""
    assert prompt_content(TEMPLATE, "o texto", cache=None) == PREFIXO + "o texto"


def test_anthropic_marca_o_fim_da_parte_fixa():
    assert prompt_content(TEMPLATE, "o texto", cache="cache_control") == [
        {"type": "text", "text": PREFIXO, "cache_control": MARCA},
        {"type": "text", "text": "o texto"},
    ]


def test_anthropic_leva_o_sufixo_no_bloco_do_texto():
    """Só o que vem antes do primeiro {texto} é fixo; o resto muda com a linha."""
    assert prompt_content("Antes {texto} depois {texto}.", "X", cache="cache_control") == [
        {"type": "text", "text": "Antes ", "cache_control": MARCA},
        {"type": "text", "text": "X depois X."},
    ]


@pytest.mark.parametrize("template", ["{texto}\n\nInstruções depois.", "  \n{texto}", "sem marca"])
def test_anthropic_sem_parte_fixa_antes_do_texto_nao_marca(template):
    assert prompt_content(template, "o texto", cache="cache_control") == template.replace(
        "{texto}", "o texto"
    )


def test_anthropic_sem_texto_nem_sufixo_manda_so_a_parte_fixa():
    """A Anthropic recusa bloco de texto vazio."""
    assert prompt_content(TEMPLATE, "", cache="cache_control") == [
        {"type": "text", "text": PREFIXO, "cache_control": MARCA},
    ]


def test_converse_fecha_a_parte_fixa_com_o_cache_point():
    """O Converse do Bedrock marca o cache com um bloco próprio, depois do texto fixo."""
    assert prompt_content(TEMPLATE, "o texto", cache="cachePoint") == [
        {"type": "text", "text": PREFIXO},
        {"cachePoint": {"type": "default"}},
        {"type": "text", "text": "o texto"},
    ]


# =============================================================================
# Mensagens, com e sem pedido de correção
# =============================================================================


def test_blocos_vao_numa_mensagem_do_usuario():
    blocos = prompt_content(TEMPLATE, "t", cache="cache_control")
    assert _messages(blocos, SEM_CORRECAO) == [("human", blocos)]


def test_texto_sem_correcao_segue_como_texto():
    assert _messages("prompt", SEM_CORRECAO) == "prompt"


@pytest.mark.parametrize("cache", ["cache_control", "cachePoint", None])
def test_correcao_com_resposta_bruta_mantem_o_prompt_na_primeira_mensagem(cache):
    prompt = prompt_content(TEMPLATE, "t", cache=cache)
    mensagens = _messages(prompt, {"ai": '{"x": 1}', "human": "corrija"})
    assert mensagens == [("human", prompt), ("ai", '{"x": 1}'), ("human", "corrija")]


def test_correcao_sem_resposta_bruta_junta_o_pedido_ao_texto():
    assert _messages("prompt", {"ai": None, "human": "corrija"}) == [("human", "prompt\n\ncorrija")]


def test_correcao_sem_resposta_bruta_vem_depois_do_bloco_marcado():
    blocos = prompt_content(TEMPLATE, "t", cache="cache_control")
    assert _messages(blocos, {"ai": None, "human": "corrija"}) == [
        ("human", [*blocos, {"type": "text", "text": "\n\ncorrija"}])
    ]


def test_call_langchain_manda_os_blocos_para_a_anthropic():
    structured_llm = MagicMock()
    structured_llm.invoke.return_value = {
        "parsed": Resposta(campo="ok"),
        "raw": None,
        "parsing_error": None,
    }
    base_llm = MagicMock(spec=pytest.importorskip("langchain_anthropic").ChatAnthropic)
    base_llm.model = "claude-opus-5-5"
    base_llm.with_structured_output.return_value = structured_llm

    with patch("dataframeit.llm._create_langchain_llm", return_value=base_llm):
        call_langchain("o texto", Resposta, TEMPLATE, _config("anthropic"))

    assert structured_llm.invoke.call_args[0][0] == [
        ("human", prompt_content(TEMPLATE, "o texto", cache="cache_control"))
    ]


def test_agente_de_busca_manda_os_blocos_para_a_anthropic(monkeypatch):
    enviado = {}

    class AgenteFalso:
        def invoke(self, payload, config=None):
            enviado.update(payload)
            return {"structured_response": Resposta(campo="ok"), "messages": []}

    provider = MagicMock()
    provider.name = "tavily"
    provider.create_tool = lambda **kwargs: SimpleNamespace(name="busca_web")
    provider.calculate_credits.return_value = 0
    chat_anthropic = pytest.importorskip("langchain_anthropic").ChatAnthropic
    llm = MagicMock(spec=chat_anthropic)
    llm.model = "claude-opus-5-5"
    monkeypatch.setattr("dataframeit.llm._create_langchain_llm", lambda *a, **k: llm)
    monkeypatch.setattr("langchain.agents.create_agent", lambda **kwargs: AgenteFalso())
    monkeypatch.setattr("dataframeit.agent.get_provider", lambda name: provider)

    config = _config("anthropic", search_config=SearchConfig(enabled=True))
    call_agent("o texto", Resposta, TEMPLATE, config)

    assert enviado["messages"] == [
        {"role": "user", "content": prompt_content(TEMPLATE, "o texto", cache="cache_control")}
    ]


@pytest.mark.parametrize("mode", ["full", "minimal"])
def test_trace_guarda_o_prompt_em_texto(mode):
    """O trace mostra o prompt que o modelo leu, sem os blocos do cache."""
    blocos = [*prompt_content(TEMPLATE, "o texto", cache="cache_control"), "!"]
    mensagens = [HumanMessage(content=blocos), AIMessage(content="ok")]
    trace = _extract_trace({"messages": mensagens}, "m", 0.1, mode)
    assert trace["messages"][0] == {"type": "human", "content": PREFIXO + "o texto!"}
    assert trace["messages"][1]["content"] == "ok"


def test_corpo_da_anthropic_leva_o_marcador_no_bloco_fixo():
    """O langchain-anthropic repassa o cache_control do bloco ao corpo da chamada."""
    pytest.importorskip("langchain_anthropic")
    payload = _corpo(
        _config("anthropic"),
        _messages(prompt_content(TEMPLATE, "o texto", cache="cache_control"), SEM_CORRECAO),
    )
    assert payload["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": PREFIXO, "cache_control": MARCA},
                {"type": "text", "text": "o texto"},
            ],
        }
    ]


def test_corpo_da_anthropic_na_correcao_mantem_o_marcador():
    pytest.importorskip("langchain_anthropic")
    blocos = prompt_content(TEMPLATE, "o texto", cache="cache_control")
    payload = _corpo(_config("anthropic"), _messages(blocos, {"ai": "{}", "human": "corrija"}))
    assert payload["messages"] == [
        {"role": "user", "content": blocos},
        {"role": "assistant", "content": "{}"},
        {"role": "user", "content": "corrija"},
    ]


# =============================================================================
# Histórico do agente de busca
# =============================================================================


class ComDict(BaseModel):
    """Fora da saída nativa: o agente só busca, e a resposta sai da chamada final."""

    contagem: dict[str, int]


def _corpos_do_agente(monkeypatch, modelo, base_url=None):
    """Corpos das chamadas de um agente que busca uma vez e responde."""
    chat_anthropic = pytest.importorskip("langchain_anthropic").ChatAnthropic
    pytest.importorskip("langchain_tavily")
    monkeypatch.setenv("TAVILY_API_KEY", "chave-falsa")
    monkeypatch.delenv("ANTHROPIC_API_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    corpos: list[dict[str, Any]] = []

    def gerar(self, mensagens, stop=None, run_manager=None, **kwargs):
        corpos.append(self._get_request_payload(mensagens, stop=stop, **kwargs))
        if len(corpos) == 1:
            busca = {"name": "tavily_search", "args": {"query": "q"}, "id": "t1"}
            resposta = AIMessage(content="", tool_calls=[busca])
        else:
            resposta = AIMessage(content='{"campo": "ok"}')
        return ChatResult(generations=[ChatGeneration(message=resposta)])

    monkeypatch.setattr(chat_anthropic, "_generate", gerar)
    monkeypatch.setattr(
        "langchain_tavily.TavilySearch._run", lambda self, *args, **kwargs: {"results": ["achado"]}
    )
    config = _config(
        "anthropic",
        model_kwargs={"base_url": base_url} if base_url else {},
        search_config=SearchConfig(enabled=True),
    )
    agente = build_search_agent(modelo, config).agent
    conteudo = prompt_content(TEMPLATE, "o texto", cache="cache_control")
    agente.invoke({"messages": [{"role": "user", "content": conteudo}]})
    return corpos


@pytest.mark.parametrize("modelo", [Resposta, ComDict])
def test_agente_marca_o_fim_da_conversa_em_todo_passo(monkeypatch, modelo):
    """O passo seguinte lê do cache o texto da linha e as buscas que já foram."""
    corpos = _corpos_do_agente(monkeypatch, modelo)
    assert [corpo["cache_control"] for corpo in corpos] == [MARCA, MARCA]
    assert len(corpos[1]["messages"]) == 3


def test_marca_do_fim_da_conversa_nao_muda_o_resto_do_corpo(monkeypatch):
    """Sem o cache_control do corpo, a chamada é a mesma de um gateway, que fica sem ele."""
    marcados = _corpos_do_agente(monkeypatch, Resposta)
    no_gateway = _corpos_do_agente(monkeypatch, Resposta, base_url="http://localhost:4000")
    assert all("cache_control" not in corpo for corpo in no_gateway)
    for corpo in marcados:
        del corpo["cache_control"]
    assert marcados == no_gateway


@pytest.mark.parametrize(
    "parametros",
    [
        {"cache_control": {"type": "ephemeral", "ttl": "1h"}},
        {"system": [{"type": "text", "text": "s", "cache_control": MARCA}]},
    ],
)
def test_cache_control_do_usuario_prevalece(parametros):
    """A API recusa a chamada com mais de 4 marcadores, somados os do usuário."""
    pytest.importorskip("langchain_anthropic")
    config = _config("anthropic", model_kwargs={"model_kwargs": parametros})
    assert history_cache_settings(chat_model(config)) == {}


def test_outro_provider_fica_sem_a_marca_do_historico():
    pytest.importorskip("langchain_openai")
    assert history_cache_settings(chat_model(_config("openai"))) == {}


# =============================================================================
# Chave de roteamento do cache da OpenAI
# =============================================================================


def test_chave_estavel_para_o_mesmo_modelo_template_e_schema():
    chave = prompt_cache_key("gpt", TEMPLATE, Resposta)
    assert chave == prompt_cache_key("gpt", TEMPLATE, Resposta)
    assert chave.startswith("dataframeit-")
    assert len(chave) == len("dataframeit-") + 32


@pytest.mark.parametrize(
    ("modelo", "template", "schema"),
    [("outro", TEMPLATE, Resposta), ("gpt", "Outro {texto}", Resposta), ("gpt", TEMPLATE, Outra)],
)
def test_chave_muda_com_o_prefixo(modelo, template, schema):
    assert prompt_cache_key(modelo, template, schema) != prompt_cache_key("gpt", TEMPLATE, Resposta)


def test_chave_sem_modelo():
    assert prompt_cache_key(None, TEMPLATE, Resposta) != prompt_cache_key("m", TEMPLATE, Resposta)


@pytest.mark.parametrize("use_responses_api", [False, True])
def test_corpo_da_openai_leva_a_chave(use_responses_api):
    pytest.importorskip("langchain_openai")
    config = _config(
        "openai",
        model_kwargs={"use_responses_api": use_responses_api},
        prompt_cache_key="chave",
    )
    payload = _corpo(config, "prompt")
    assert payload["prompt_cache_key"] == "chave"


def test_openai_em_outra_base_url_fica_sem_a_chave():
    """Servidor compatível com a API da OpenAI pode recusar o parâmetro."""
    pytest.importorskip("langchain_openai")
    config = _config(
        "openai", model_kwargs={"base_url": "http://localhost:8000/v1"}, prompt_cache_key="chave"
    )
    assert "prompt_cache_key" not in _corpo(config, "prompt")


def test_chave_do_usuario_prevalece():
    pytest.importorskip("langchain_openai")
    config = _config(
        "openai",
        model_kwargs={"model_kwargs": {"prompt_cache_key": "minha"}},
        prompt_cache_key="chave",
    )
    assert _corpo(config, "prompt")["prompt_cache_key"] == "minha"


def test_modelo_sem_model_kwargs_segue_igual():
    llm = SimpleNamespace(
        root_client=SimpleNamespace(base_url=SimpleNamespace(host="api.openai.com"))
    )
    assert _with_openai_cache_key(cast("Any", llm), "chave") is llm


@pytest.mark.parametrize(
    ("provider", "chave"), [("openai", None), ("anthropic", "chave"), ("google_genai", "chave")]
)
def test_chave_so_vai_para_a_openai(provider, chave):
    modelo = object()
    with (
        patch("dataframeit.llm._create_langchain_llm", return_value=modelo),
        patch("dataframeit.llm._with_openai_cache_key") as com_chave,
    ):
        assert chat_model(_config(provider, prompt_cache_key=chave)) is modelo
    com_chave.assert_not_called()


@pytest.mark.parametrize("use_search", [False, True])
def test_execucao_usa_a_chave_do_template_e_do_schema(use_search):
    """Todas as linhas, com ou sem busca, saem com a chave do prefixo da execução."""
    chaves = []

    def com_chave(llm, chave):
        chaves.append(chave)
        return llm

    llm = MagicMock()
    llm.with_structured_output.return_value.invoke.return_value = {
        "parsed": Resposta(campo="ok"),
        "raw": None,
        "parsing_error": None,
    }
    agente = MagicMock()
    agente.invoke.return_value = {"structured_response": Resposta(campo="ok"), "messages": []}
    provider = MagicMock()
    provider.create_tool = lambda **kwargs: SimpleNamespace(name="busca_web")
    provider.calculate_credits.return_value = 0

    with (
        patch("dataframeit.llm._create_langchain_llm", return_value=llm),
        patch("dataframeit.llm._with_openai_cache_key", side_effect=com_chave),
        patch("langchain.agents.create_agent", return_value=agente),
        patch("dataframeit.agent.get_provider", return_value=provider),
    ):
        dataframeit(pd.DataFrame({"texto": ["a", "b"]}), Resposta, TEMPLATE, use_search=use_search)

    assert chaves == [prompt_cache_key(DEFAULT_MODELS["openai"], TEMPLATE, Resposta)]
