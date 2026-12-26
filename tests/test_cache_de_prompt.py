"""Cache de prompt nos providers de API: prefixo fixo marcado e chave de roteamento."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel

from dataframeit._checkpoint_signature import _run_signature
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
SO_EXPLICITO = {"mode": "explicit"}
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
    """O Google e a OpenAI antes do GPT-5.6 guardam o prefixo sozinhos."""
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


def test_openai_marca_o_fim_da_parte_fixa():
    assert prompt_content(TEMPLATE, "o texto", cache="prompt_cache_breakpoint") == [
        {"type": "text", "text": PREFIXO, "prompt_cache_breakpoint": SO_EXPLICITO},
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
# Breakpoint da parte fixa na OpenAI, do GPT-5.6 em diante
# =============================================================================


def _corpos_da_openai(
    monkeypatch, model, *, busca=False, responses=False, template=TEMPLATE, **model_kwargs
):
    """Corpos das chamadas de uma linha, na chamada direta ou no agente que busca uma vez."""
    base = pytest.importorskip("langchain_openai.chat_models.base")
    pytest.importorskip("langchain_tavily")
    monkeypatch.setenv("TAVILY_API_KEY", "chave-falsa")
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    corpos: list[dict[str, Any]] = []

    def gerar(self, mensagens, stop=None, run_manager=None, **kwargs):
        corpos.append(self._get_request_payload(mensagens, stop=stop, **kwargs))
        if not busca:
            # A integração põe em `parsed` a resposta que o SDK validou.
            validada = {"parsed": Resposta(campo="ok")}
            resposta = AIMessage(content='{"campo": "ok"}', additional_kwargs=validada)
        elif len(corpos) == 1:
            chamada = {"name": "tavily_search", "args": {"query": "q"}, "id": "t1"}
            resposta = AIMessage(content="", tool_calls=[chamada])
        else:
            chamada = {"name": "Resposta", "args": {"campo": "ok"}, "id": "t2"}
            resposta = AIMessage(content="", tool_calls=[chamada])
        return ChatResult(generations=[ChatGeneration(message=resposta)])

    monkeypatch.setattr(base.BaseChatOpenAI, "_generate", gerar)
    monkeypatch.setattr(base.ChatOpenAI, "_generate", gerar)
    monkeypatch.setattr(
        "langchain_tavily.TavilySearch._run", lambda self, *args, **kwargs: {"results": ["achado"]}
    )
    config = replace(
        _config(
            "openai",
            model_kwargs={"use_responses_api": responses, **model_kwargs},
            search_config=SearchConfig(enabled=True) if busca else None,
        ),
        model=model,
    )
    chamada_da_linha = call_agent if busca else call_langchain
    assert chamada_da_linha("o texto", Resposta, template, config)["data"] == {"campo": "ok"}
    return corpos


def _conteudo(corpo):
    """O conteúdo da primeira mensagem, na Chat Completions ou na Responses API."""
    return corpo.get("messages", corpo.get("input"))[0]["content"]


GPT_COM_BREAKPOINT = ["gpt-5.6", "gpt-5.6-sol", "gpt-5.10", "gpt-6-luna", "gpt-6.3-astra"]
GPT_SEM_BREAKPOINT = [
    "gpt-4o",
    "gpt-4.1-mini",
    "gpt-5",
    "gpt-5-codex",
    "gpt-5.5",
    "o3",
    "gpt-oss",
    "ft:gpt-5.6-sol:x",
]


@pytest.mark.parametrize("responses", [False, True], ids=["chat", "responses"])
@pytest.mark.parametrize("model", GPT_COM_BREAKPOINT)
def test_openai_direta_grava_so_a_parte_fixa(monkeypatch, model, responses):
    """O modo padrão gravaria também o texto da linha, a 1,25 vez o preço da entrada."""
    (corpo,) = _corpos_da_openai(monkeypatch, model, responses=responses)
    tipo = "input_text" if responses else "text"
    assert corpo["prompt_cache_options"] == SO_EXPLICITO
    assert _conteudo(corpo) == [
        {"type": tipo, "text": PREFIXO, "prompt_cache_breakpoint": SO_EXPLICITO},
        {"type": tipo, "text": "o texto"},
    ]


def test_openai_direta_sem_parte_fixa_nao_grava_nada(monkeypatch):
    """Sem breakpoint, o modo explícito não usa o cache nem cobra escrita."""
    (corpo,) = _corpos_da_openai(monkeypatch, "gpt-6-luna", template="{texto}\n\nResuma.")
    assert corpo["prompt_cache_options"] == SO_EXPLICITO
    assert "prompt_cache_breakpoint" not in str(corpo)


@pytest.mark.parametrize("busca", [False, True], ids=["direta", "busca"])
@pytest.mark.parametrize("model", GPT_SEM_BREAKPOINT)
def test_openai_antes_do_gpt_5_6_fica_sem_parametros_de_cache(monkeypatch, model, busca):
    """Os modelos anteriores não têm breakpoints explícitos."""
    corpos = _corpos_da_openai(monkeypatch, model, busca=busca)
    assert _conteudo(corpos[0]) == PREFIXO + "o texto"
    assert all("prompt_cache" not in str(corpo) for corpo in corpos)


@pytest.mark.parametrize("responses", [False, True], ids=["chat", "responses"])
def test_agente_da_openai_marca_a_parte_fixa_e_mantem_o_cache_da_conversa(monkeypatch, responses):
    """No modo implícito, o passo seguinte lê do cache o texto e as buscas que já foram."""
    corpos = _corpos_da_openai(monkeypatch, "gpt-6-luna", busca=True, responses=responses)
    assert len(corpos) == 2
    for corpo in corpos:
        assert "prompt_cache_options" not in corpo
        assert _conteudo(corpo)[0]["prompt_cache_breakpoint"] == SO_EXPLICITO
        assert str(corpo).count("prompt_cache_breakpoint") == 1


@pytest.mark.parametrize("busca", [False, True], ids=["direta", "busca"])
def test_openai_em_outra_base_url_fica_sem_o_breakpoint(monkeypatch, busca):
    """O nome não prova o modelo, e o servidor pode recusar os parâmetros."""
    corpos = _corpos_da_openai(
        monkeypatch, "gpt-6-luna", busca=busca, base_url="http://localhost:8000/v1"
    )
    assert all("prompt_cache" not in str(corpo) for corpo in corpos)


@pytest.mark.parametrize("base_url", ["https://api.openai.com/v1", "http://localhost:8000/v1"])
@pytest.mark.parametrize("lugar", ["direto", "extra_body"])
def test_opcoes_de_cache_do_usuario_prevalecem_e_ligam_o_breakpoint(monkeypatch, base_url, lugar):
    """Quem passa ``prompt_cache_options`` declara que o modelo aceita breakpoints."""
    opcoes = {"prompt_cache_options": {"mode": "implicit", "ttl": "30m"}}
    model_kwargs = opcoes if lugar == "direto" else {"extra_body": opcoes}
    (corpo,) = _corpos_da_openai(monkeypatch, "gpt-6-luna", base_url=base_url, **model_kwargs)
    enviadas = corpo if lugar == "direto" else corpo["extra_body"]
    assert enviadas["prompt_cache_options"] == opcoes["prompt_cache_options"]
    assert str(corpo).count("prompt_cache_options") == 1
    assert _conteudo(corpo)[0]["prompt_cache_breakpoint"] == SO_EXPLICITO


@pytest.mark.parametrize("base_url", ["https://api.openai.com/v1", "http://localhost:8000/v1"])
def test_ttl_do_usuario_sem_modo_nao_grava_o_texto_da_linha(monkeypatch, base_url):
    """Sem ``mode``, a OpenAI usaria o implícito, que grava o texto da linha com o ``ttl`` pedido."""
    opcoes = {"ttl": "12h"}
    (corpo,) = _corpos_da_openai(
        monkeypatch, "gpt-6-luna", responses=True, base_url=base_url, prompt_cache_options=opcoes
    )
    assert corpo["prompt_cache_options"] == {"mode": "explicit", "ttl": "12h"}
    assert opcoes == {"ttl": "12h"}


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


def test_opcoes_de_cache_nao_invalidam_o_checkpoint():
    """Elas mudam a cobrança, e não a resposta: ligá-las não refaz as linhas prontas."""

    def assinatura(**model_kwargs):
        return _run_signature(
            Resposta,
            TEMPLATE,
            provider="azure_openai",
            model="gpt-6-luna",
            model_kwargs=model_kwargs,
            search_config=None,
            text_column="texto",
            status_col="status",
        )

    assert assinatura(prompt_cache_options=SO_EXPLICITO) == assinatura()
    assert assinatura(temperature=0) != assinatura()
