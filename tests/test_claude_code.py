"""Testes para o provider claude_code (Claude Code SDK)."""

import _thread
import asyncio
import json
import logging
import os
import signal
import sys
import threading
import types
import warnings
from contextlib import nullcontext
from dataclasses import replace
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from auxiliares_de_interrupcao import ctrl_c_em_cada_passo_da_espera
from pydantic import BaseModel, ConfigDict, Field, field_validator

from dataframeit import _worker_pool, dataframeit
from dataframeit._worker_pool import _WorkerPool
from dataframeit.claude_code import _build_json_system_prompt, call_claude_code
from dataframeit.core import _empty_token_stats, _format_token_stats
from dataframeit.errors import (
    ProviderAbortError,
    ProviderError,
    ProviderOverloadedError,
    ProviderRejectedOutputError,
    ProviderTransientError,
    get_friendly_error_message,
    is_rate_limit_error,
    is_recoverable_error,
    validate_provider_dependencies,
)
from dataframeit.llm import LLMConfig, _set_failed_usage


class SampleModel(BaseModel):
    sentimento: str
    confianca: float


class TestValidateProviderDependencies:
    """Testes para validação de dependências do provider claude_code."""

    def test_claude_code_missing_raises_import_error(self):
        """Deve levantar ImportError com mensagem amigável quando claude_agent_sdk não está instalado."""

        with (
            patch("importlib.import_module", side_effect=ImportError("No module")),
            pytest.raises(ImportError, match="claude_agent_sdk"),
        ):
            validate_provider_dependencies("claude_code")

    def test_claude_code_installed_passes(self):
        """Deve passar sem erro quando claude_agent_sdk está instalado."""

        with patch("importlib.import_module", return_value=MagicMock()) as importar:
            validate_provider_dependencies("claude_code")

        importar.assert_called_once_with("claude_agent_sdk")


class TestUseSearchWithClaudeCode:
    """Testes para validação de use_search com claude_code."""

    def test_use_search_with_claude_code_raises(self):
        """Deve levantar ValueError quando use_search=True com provider='claude_code'."""

        with pytest.raises(ValueError, match=r"use_search.*claude_code"):
            dataframeit(
                ["texto teste"],
                questions=SampleModel,
                prompt="Analise: {texto}",
                provider="claude_code",
                model="haiku",
                use_search=True,
            )


class TestBuildJsonSystemPrompt:
    """Testes para geração do system prompt com JSON schema."""

    def test_inclui_o_schema_e_pede_so_o_json(self):
        prompt = _build_json_system_prompt(SampleModel.model_json_schema())

        assert "sentimento" in prompt
        assert "confianca" in prompt
        assert "JSON Schema" in prompt
        assert "Responda APENAS com JSON válido seguindo o schema abaixo." in prompt
        assert "Não inclua texto antes ou depois do JSON." in prompt


# ---------------------------------------------------------------------------
# call_claude_code com SDK falso
# ---------------------------------------------------------------------------
#
# O SDK falso substitui `claude_agent_sdk` em sys.modules, de modo que estes
# testes rodam sem o extra `claude-code` instalado. `ClaudeAgentOptions` só
# guarda os kwargs recebidos, e `query` devolve as mensagens definidas em
# `mensagens_do_sdk`, na mesma forma que o SDK real emite.


class _OpcoesFalsas:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        for chave, valor in kwargs.items():
            setattr(self, chave, valor)


class _TextBlockFalso:
    def __init__(self, text):
        self.text = text


class _AssistantMessageFalso:
    def __init__(self, content):
        self.content = content


class _ResultMessageFalso:
    def __init__(self, usage=None, total_cost_usd=None):
        self.usage = usage
        self.total_cost_usd = total_cost_usd


@pytest.fixture
def sdk_falso(monkeypatch):
    """Instala um `claude_agent_sdk` falso e devolve o estado compartilhado."""

    estado: dict[str, Any] = {
        "opcoes": [],
        "mensagens_do_usuario": [],
        "prompts": [],
        "mensagens_do_sdk": [
            _AssistantMessageFalso(
                [_TextBlockFalso('{"sentimento": "positivo", "confianca": 0.9}')]
            ),
            _ResultMessageFalso(usage=None),
        ],
    }

    async def query_falsa(prompt, options):
        estado["opcoes"].append(options)
        # O SDK recebe um iterador com a mensagem do usuário; "prompts" guarda o
        # texto dela, com os blocos juntos.
        [mensagem_do_usuario] = [mensagem async for mensagem in prompt]
        estado["mensagens_do_usuario"].append(mensagem_do_usuario)
        conteudo = mensagem_do_usuario["message"]["content"]
        estado["prompts"].append(
            conteudo if isinstance(conteudo, str) else "".join(b["text"] for b in conteudo)
        )
        # 'por_chamada' dá uma lista de mensagens a cada tentativa, em ordem.
        por_chamada = estado.get("por_chamada")
        mensagens = por_chamada.pop(0) if por_chamada else estado["mensagens_do_sdk"]
        for mensagem in mensagens:
            # Uma exceção na lista é levantada naquele ponto do laço, como o SDK
            # faz com a saída do CLI depois do ResultMessage de erro.
            if isinstance(mensagem, BaseException):
                raise mensagem
            yield mensagem

    modulo = types.ModuleType("claude_agent_sdk")
    modulo.__dict__.update(
        ClaudeAgentOptions=_OpcoesFalsas,
        query=query_falsa,
        AssistantMessage=_AssistantMessageFalso,
        ResultMessage=_ResultMessageFalso,
        TextBlock=_TextBlockFalso,
    )
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", modulo)
    return estado


def _config_claude_code(**model_kwargs):

    return LLMConfig(
        model="haiku",
        provider="claude_code",
        api_key=None,
        max_retries=1,
        base_delay=0.0,
        max_delay=0.0,
        rate_limit_delay=0.0,
        model_kwargs=model_kwargs,
    )


def _aviso_sem_retry(classe):
    """O erro não recuperável avisa que não haverá retry; o transitório, com max_retries=1, não."""
    if issubclass(classe, ProviderTransientError):
        return nullcontext()
    return pytest.warns(UserWarning, match="Erro não-recuperável detectado")


def _chamar(config=None):

    return call_claude_code(
        "texto da linha", SampleModel, "Analise: {texto}", config or _config_claude_code()
    )


class TestTentativasDoCli:
    """O CLI não repete o pedido à API: a única camada é o retry_with_backoff."""

    @pytest.mark.parametrize("valor", [None, ""], ids=["ausente", "vazia"])
    def test_cli_roda_sem_tentativas_proprias(self, sdk_falso, monkeypatch, valor):
        """A variável vazia o CLI trata como ausente, e ele faria as 10 tentativas dele."""
        if valor is None:
            monkeypatch.delenv("CLAUDE_CODE_MAX_RETRIES", raising=False)
        else:
            monkeypatch.setenv("CLAUDE_CODE_MAX_RETRIES", valor)

        _chamar()

        assert sdk_falso["opcoes"][0].kwargs["env"]["CLAUDE_CODE_MAX_RETRIES"] == "0"

    def test_variavel_definida_pelo_usuario_prevalece(self, sdk_falso, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_MAX_RETRIES", "3")

        _chamar()

        assert "CLAUDE_CODE_MAX_RETRIES" not in sdk_falso["opcoes"][0].kwargs["env"]


class TestParteFixaNoCache:
    """A parte fixa do prompt vai num bloco com cache, e o texto da linha, no seguinte."""

    @pytest.fixture(autouse=True)
    def _sem_variavel_de_cache(self, monkeypatch):
        for variavel in list(os.environ):
            if variavel.startswith("DISABLE_PROMPT_CACHING"):
                monkeypatch.delenv(variavel)

    @staticmethod
    def _conteudo(sdk_falso, template, texto="texto da linha"):
        call_claude_code(texto, SampleModel, template, _config_claude_code())
        [mensagem] = sdk_falso["mensagens_do_usuario"]
        assert mensagem["client_composed"] is True
        return mensagem["message"]["content"]

    @pytest.mark.parametrize(
        ("template", "fixa", "da_linha"),
        [
            ("Classifique o texto:\n{texto}", "Classifique o ", "texto:\n/help"),
            ("Leia {texto} e {texto}.", None, "Leia /help e /help."),
            ("Agora leia {texto} e {texto}.", "Agora ", "leia /help e /help."),
            # A palavra que abre o bloco da linha não pode começar com barra.
            ("Abra o arquivo /{texto}", None, "Abra o arquivo //help"),
            ("\n {texto}", None, "\n /help"),
            ("\n Texto: {texto}", None, "\n Texto: /help"),
            ("{texto}\n\nClassifique o texto.", None, "/help\n\nClassifique o texto."),
            ("Sem marcador de texto", None, "Sem marcador de texto"),
        ],
    )
    def test_corte_entre_a_parte_fixa_e_a_linha(self, sdk_falso, template, fixa, da_linha):
        conteudo = self._conteudo(sdk_falso, template, "/help")

        if fixa is None:
            assert conteudo == da_linha
        else:
            assert conteudo == [
                {"type": "text", "text": fixa, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": da_linha},
            ]
        assert sdk_falso["prompts"] == [template.replace("{texto}", "/help")]

    @pytest.mark.parametrize(
        ("variavel", "valor", "marca"),
        [
            ("DISABLE_PROMPT_CACHING", "1", False),
            ("DISABLE_PROMPT_CACHING_HAIKU", "1", False),
            ("DISABLE_PROMPT_CACHING", " True ", False),
            ("DISABLE_PROMPT_CACHING_SONNET", "1", True),
            ("DISABLE_PROMPT_CACHING", "off", True),
            ("DISABLE_PROMPT_CACHING", "0", True),
            ("DISABLE_PROMPT_CACHING", "", True),
        ],
    )
    def test_cache_desligado_no_ambiente_tira_o_marcador(
        self, sdk_falso, monkeypatch, variavel, valor, marca
    ):
        monkeypatch.setenv(variavel, valor)

        conteudo = self._conteudo(sdk_falso, "Classifique o texto: {texto}")

        assert isinstance(conteudo, list) is marca

    def test_correcao_mantem_a_parte_fixa_no_mesmo_bloco(self, sdk_falso):
        sdk_falso["por_chamada"] = [_resposta("não é json"), _resposta_valida(0.2)]

        with pytest.warns(UserWarning, match="Tentativa 1/2 falhou"):
            call_claude_code(
                "texto da linha",
                SampleModel,
                "Classifique o texto: {texto}",
                replace(_config_claude_code(), max_retries=2),
            )

        primeiro, segundo = (m["message"]["content"] for m in sdk_falso["mensagens_do_usuario"])
        assert segundo[0] == primeiro[0]
        assert segundo[1]["text"].startswith(primeiro[1]["text"] + "\n\n")


class TestOpcoesSemFerramentas:
    """O texto das linhas é conteúdo não confiável: nenhuma ferramenta pode ficar disponível."""

    def test_nenhuma_ferramenta_disponivel(self, sdk_falso):
        _chamar()

        opcoes = sdk_falso["opcoes"][0]
        assert opcoes.kwargs.get("tools") == []

    def test_nao_aprova_ferramentas_automaticamente(self, sdk_falso):
        _chamar()

        opcoes = sdk_falso["opcoes"][0]
        assert opcoes.kwargs.get("permission_mode") == "default"
        assert not opcoes.kwargs.get("allowed_tools")

    def test_sdk_real_aceita_tools_vazio(self):
        """A versão instalada do SDK aceita `tools=[]` e o traduz em `--tools` vazio."""
        sdk = pytest.importorskip("claude_agent_sdk")
        # Import direto, e não importorskip: se o módulo interno mudar de lugar numa
        # versão nova do SDK, o teste deve quebrar, e não pular.
        from claude_agent_sdk._internal.transport import subprocess_cli  # noqa: PLC0415

        opcoes = sdk.ClaudeAgentOptions(tools=[], permission_mode="default")
        transporte = subprocess_cli.SubprocessCLITransport(prompt="x", options=opcoes)
        transporte._cli_path = "claude"
        comando = transporte._build_command()

        assert _valor_da_flag(comando, "--tools") == ""
        assert _valor_da_flag(comando, "--permission-mode") == "default"
        assert not any(arg.split("=")[0] == "--allowedTools" for arg in comando)


def _valor_da_flag(comando, flag):
    """Valor da flag no comando do CLI, em `--flag valor` ou `--flag=valor`.

    As versões recentes do SDK juntam flag e valor num argumento só; as antigas
    os passam separados.
    """
    for indice, argumento in enumerate(comando):
        if argumento == flag:
            return comando[indice + 1]
        if argumento.startswith(f"{flag}="):
            return argumento.removeprefix(f"{flag}=")
    msg = f"{flag} ausente do comando: {comando}"
    raise AssertionError(msg)


class TestEventLoopAtivo:
    """Em Jupyter já existe um event loop rodando no thread principal."""

    def test_funciona_dentro_de_loop_ativo(self, sdk_falso):

        async def main():
            return _chamar()

        resultado = asyncio.run(main())

        assert resultado["data"] == {"sentimento": "positivo", "confianca": 0.9}

    def test_resultado_chega_depois_de_varias_fatias_de_espera(self, sdk_falso, monkeypatch):
        """A espera pela query que passa de uma fatia continua até o resultado."""
        fatia_vencida = threading.Event()

        espera_original = _WorkerPool.wait

        def espera_observada(self, timeout):
            if (pronto := espera_original(self, timeout)) is None:
                fatia_vencida.set()
            return pronto

        async def query_lenta(prompt, options):
            # Só termina depois de o thread principal esgotar uma fatia.
            await asyncio.to_thread(fatia_vencida.wait, 30)
            for mensagem in sdk_falso["mensagens_do_sdk"]:
                yield mensagem

        async def main():
            return _chamar()

        monkeypatch.setattr(sys.modules["claude_agent_sdk"], "query", query_lenta)
        monkeypatch.setattr(_WorkerPool, "wait", espera_observada)
        monkeypatch.setattr(_worker_pool, "_WAIT_SLICE_SECONDS", 0.01)

        resultado = asyncio.run(main())

        assert fatia_vencida.is_set()
        assert resultado["data"]["sentimento"] == "positivo"

    def test_ctrl_c_chega_ao_chamador_sem_esperar_a_query(self, sdk_falso, monkeypatch):
        """No Jupyter, o Ctrl-C sai do loop ativo com a query ainda rodando no outro thread.

        O `interrupt_main` deixa o SIGINT pendente sem interromper a espera.
        """
        liberada = threading.Event()
        terminou = threading.Event()

        async def query_lenta(prompt, options):
            # A query só termina quando o teste a libera ou 30 s depois.
            _thread.interrupt_main()
            await asyncio.to_thread(liberada.wait, 30)
            terminou.set()
            for mensagem in sdk_falso["mensagens_do_sdk"]:
                yield mensagem

        def ctrl_c(signum, frame):
            # O kernel do Jupyter transforma o SIGINT em KeyboardInterrupt.
            raise KeyboardInterrupt

        async def main():
            return _chamar()

        monkeypatch.setattr(sys.modules["claude_agent_sdk"], "query", query_lenta)
        monkeypatch.setattr(_worker_pool, "_WAIT_SLICE_SECONDS", 0.01)
        anterior = signal.signal(signal.SIGINT, ctrl_c)
        try:
            with pytest.raises(KeyboardInterrupt):
                asyncio.run(main())
            query_em_andamento = not terminou.is_set()
        finally:
            signal.signal(signal.SIGINT, anterior)
            liberada.set()
            terminou.wait(30)

        assert query_em_andamento

    def test_ctrl_c_em_qualquer_passo_da_espera_nao_prende_a_query(self, sdk_falso, monkeypatch):
        """O Ctrl-C que cai em qualquer passo da espera sai sem travar o thread da query.

        Um passo que tomasse um lock que o thread da query usa ao gravar o
        resultado e não o soltasse deixaria esse thread preso para sempre.
        """
        monkeypatch.setattr(_worker_pool, "_WAIT_SLICE_SECONDS", 0.001)

        def executa(liberar):
            async def query_lenta(prompt, options):
                await asyncio.to_thread(liberar.wait, 10)
                for mensagem in sdk_falso["mensagens_do_sdk"]:
                    yield mensagem

            async def main():
                return _chamar()

            monkeypatch.setattr(sys.modules["claude_agent_sdk"], "query", query_lenta)
            asyncio.run(main())

        ctrl_c_em_cada_passo_da_espera(executa, _worker_pool._wait_for.__code__)


class TestUsageReal:
    """Tokens vêm do `ResultMessage.usage` do SDK, nunca de valores fixos."""

    def test_tokens_extraidos_do_result_message(self, sdk_falso):
        sdk_falso["mensagens_do_sdk"][-1] = _ResultMessageFalso(
            usage={
                "input_tokens": 100,
                "cache_read_input_tokens": 40,
                "cache_creation_input_tokens": 10,
                "output_tokens": 25,
                "service_tier": "standard",
            },
            total_cost_usd=0.0012,
        )

        usage = _chamar()["usage"]

        # input_tokens inclui leitura e criação de cache, como no provider LangChain
        assert usage["input_tokens"] == 150
        assert usage["cached_input_tokens"] == 40
        assert usage["output_tokens"] == 25
        assert usage["total_tokens"] == 175
        assert usage["reasoning_tokens"] == 0

    def test_sem_usage_do_sdk_devolve_none(self, sdk_falso):
        sdk_falso["mensagens_do_sdk"][-1] = _ResultMessageFalso(usage=None)

        resultado = _chamar()

        assert resultado["usage"] is None

    def test_sem_usage_core_deixa_colunas_de_token_vazias(self, sdk_falso):
        """O core aceita usage None: colunas de token ficam nulas e a agregação não quebra."""

        df = dataframeit(
            pd.DataFrame({"texto": ["um", "dois"]}),
            questions=SampleModel,
            prompt="Analise: {texto}",
            provider="claude_code",
            model="haiku",
        )

        assert list(df["sentimento"]) == ["positivo", "positivo"]
        assert df["_input_tokens"].isna().all()
        assert df["_output_tokens"].isna().all()


# =============================================================================
# Isolamento, ResultMessage com erro e custo
# =============================================================================


def test_claude_code_nao_carrega_settings_nem_mcp_do_usuario(sdk_falso):
    _chamar()
    opcoes = sdk_falso["opcoes"][0]
    assert opcoes.kwargs.get("setting_sources") == []
    assert opcoes.kwargs.get("strict_mcp_config") is True


def test_sdk_real_monta_as_flags_de_isolamento():
    sdk = pytest.importorskip("claude_agent_sdk")
    # Import direto pelo mesmo motivo do teste acima.
    from claude_agent_sdk._internal.transport import subprocess_cli  # noqa: PLC0415

    opcoes = sdk.ClaudeAgentOptions(
        tools=[],
        setting_sources=[],
        strict_mcp_config=True,
    )
    transporte = subprocess_cli.SubprocessCLITransport(prompt="x", options=opcoes)
    transporte._cli_path = "claude"
    comando = transporte._build_command()

    assert _valor_da_flag(comando, "--setting-sources") == ""
    assert "--strict-mcp-config" in comando


def _resultado(**campos):
    mensagem = _ResultMessageFalso(usage=None, total_cost_usd=campos.pop("total_cost_usd", None))
    for chave, valor in campos.items():
        setattr(mensagem, chave, valor)
    return mensagem


@pytest.mark.parametrize(
    ("campos", "classe"),
    [
        ({"subtype": "error_max_budget_usd"}, ProviderError),
        ({"subtype": "error_max_turns"}, ProviderError),
        ({"subtype": "success", "api_error_status": 529}, ProviderOverloadedError),
        ({"subtype": "success", "api_error_status": 429}, ProviderOverloadedError),
        ({"subtype": "success", "api_error_status": 500}, ProviderTransientError),
        ({"subtype": "success", "api_error_status": 408}, ProviderTransientError),
        ({"subtype": "success", "api_error_status": 409}, ProviderTransientError),
        ({"subtype": "success", "api_error_status": 400}, ProviderError),
        ({"subtype": "error_during_execution"}, ProviderTransientError),
    ],
)
def test_result_message_com_erro_vira_erro_classificado(sdk_falso, campos, classe):
    sdk_falso["mensagens_do_sdk"] = [_resultado(is_error=True, **campos)]

    with _aviso_sem_retry(classe), pytest.raises(classe) as erro:
        _chamar()

    assert type(erro.value) is classe
    esperado_recuperavel = issubclass(classe, ProviderTransientError)
    assert is_recoverable_error(erro.value) is esperado_recuperavel
    assert is_rate_limit_error(erro.value) is (classe is ProviderOverloadedError)


def test_status_408_do_sdk_da_a_caixa_de_timeout(sdk_falso):
    sdk_falso["mensagens_do_sdk"] = [
        _resultado(
            is_error=True,
            subtype="error_during_execution",
            api_error_status=408,
            result="Request timed out",
        )
    ]

    with pytest.raises(ProviderTransientError) as erro:
        _chamar()

    assert "TEMPO ESGOTADO" in get_friendly_error_message(erro.value, "claude_code")


# O SDK repassa o api_error_status do JSON sem conferir o tipo: o mesmo número
# classifica igual em int, texto de dígitos e float inteiro, e bool ou outro
# texto contam como status ausente.
@pytest.mark.parametrize(
    ("status", "classe", "status_code", "caixa"),
    [
        (401, ProviderError, 401, "ERRO DE AUTENTICAÇÃO"),
        ("401", ProviderError, 401, "ERRO DE AUTENTICAÇÃO"),
        (401.0, ProviderError, 401, "ERRO DE AUTENTICAÇÃO"),
        (429, ProviderOverloadedError, 429, "LIMITE DE REQUISIÇÕES"),
        ("429", ProviderOverloadedError, 429, "LIMITE DE REQUISIÇÕES"),
        (True, ProviderTransientError, None, "ERRO NO PROCESSAMENTO"),
        (False, ProviderTransientError, None, "ERRO NO PROCESSAMENTO"),
        ("abc", ProviderTransientError, None, "ERRO NO PROCESSAMENTO"),
        ("4O1", ProviderTransientError, None, "ERRO NO PROCESSAMENTO"),
        # Dígitos fora do ASCII: o arábico-índico, que int() aceitaria, e o
        # sobrescrito, que isdigit() aceita e int() recusa.
        ("\u0664\u0660\u0661", ProviderTransientError, None, "ERRO NO PROCESSAMENTO"),
        ("40\u00b9", ProviderTransientError, None, "ERRO NO PROCESSAMENTO"),
        (401.5, ProviderTransientError, None, "ERRO NO PROCESSAMENTO"),
        (float("nan"), ProviderTransientError, None, "ERRO NO PROCESSAMENTO"),
    ],
    ids=[
        "int-401",
        "texto-401",
        "float-401",
        "int-429",
        "texto-429",
        "true",
        "false",
        "texto-abc",
        "texto-4O1",
        "digitos-arabico-indicos",
        "digito-sobrescrito",
        "float-401.5",
        "float-nan",
    ],
)
def test_status_do_sdk_e_normalizado_antes_de_classificar(
    sdk_falso, status, classe, status_code, caixa
):
    sdk_falso["mensagens_do_sdk"] = [
        _resultado(
            is_error=True, subtype="error_during_execution", api_error_status=status, result="x"
        )
    ]

    with _aviso_sem_retry(classe), pytest.raises(classe) as erro:
        _chamar()

    assert type(erro.value) is classe
    assert erro.value.status_code == status_code
    assert type(erro.value.status_code) is type(status_code)
    assert caixa in get_friendly_error_message(erro.value, "claude_code")


def test_custo_informado_pelo_sdk_entra_no_usage(sdk_falso):
    sdk_falso["mensagens_do_sdk"] = [
        _AssistantMessageFalso([_TextBlockFalso('{"sentimento": "positivo", "confianca": 0.9}')]),
        _resultado(
            is_error=False,
            subtype="success",
            total_cost_usd=0.0125,
            usage={"input_tokens": 10, "output_tokens": 5},
        ),
    ]
    resultado = _chamar()
    assert resultado["usage"]["cost_usd"] == pytest.approx(0.0125)


def test_custo_somado_nas_estatisticas():
    resumo = _format_token_stats(
        {
            **_empty_token_stats(),
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "cost_usd": 0.25,
        },
        model=None,
    )
    assert "US$ 0.2500" in resumo


def _resposta_valida(custo):
    return [
        _AssistantMessageFalso([_TextBlockFalso('{"sentimento": "positivo", "confianca": 0.9}')]),
        _resultado(
            is_error=False,
            subtype="success",
            total_cost_usd=custo,
            usage={"input_tokens": 10, "output_tokens": 5},
        ),
    ]


def test_custo_soma_as_tentativas_re_tentadas(sdk_falso):
    sdk_falso["por_chamada"] = [
        [
            _AssistantMessageFalso([_TextBlockFalso("não é json")]),
            _resultado(
                is_error=False,
                subtype="success",
                total_cost_usd=0.1,
                usage={"input_tokens": 3, "output_tokens": 2},
            ),
        ],
        _resposta_valida(0.2),
    ]

    with pytest.warns(UserWarning, match="Tentativa 1/2 falhou"):
        resultado = _chamar(replace(_config_claude_code(), max_retries=2))
    assert resultado["usage"]["cost_usd"] == pytest.approx(0.3)
    assert resultado["usage"]["input_tokens"] == 13
    assert resultado["usage"]["total_tokens"] == 20


def test_linha_que_falha_leva_o_custo_no_registro_da_falha(sdk_falso, registro_da_falha):
    sdk_falso["mensagens_do_sdk"] = [
        _resultado(
            is_error=True,
            subtype="error_max_budget_usd",
            total_cost_usd=0.5,
            usage={"input_tokens": 4, "output_tokens": 1},
        ),
    ]
    with (
        pytest.warns(UserWarning, match="Erro não-recuperável detectado"),
        pytest.raises(ProviderError) as erro,
    ):
        _chamar()
    uso = registro_da_falha(erro.value).usage
    assert uso["cost_usd"] == pytest.approx(0.5)
    assert uso["total_tokens"] == 5


@pytest.mark.parametrize("parallel_requests", [1, 2])
def test_resumo_soma_o_custo_das_linhas_e_das_falhas(caplog, parallel_requests):

    def call_claude_code(text, *args, **kwargs):
        if text.endswith("falha"):
            erro = ProviderError("orçamento estourado")
            _set_failed_usage(erro, {"cost_usd": 0.5})
            raise erro
        return {
            "data": {"sentimento": "positivo", "confianca": 0.9},
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "cost_usd": 0.1},
        }

    with (
        patch("dataframeit.claude_code.call_claude_code", side_effect=call_claude_code),
        warnings.catch_warnings(),
        caplog.at_level(logging.INFO, logger="dataframeit.stats"),
    ):
        warnings.simplefilter("ignore")
        dataframeit(
            pd.DataFrame({"texto": ["a", "b", "falha"]}),
            questions=SampleModel,
            prompt="{texto}",
            provider="claude_code",
            parallel_requests=parallel_requests,
        )
    assert "US$ 0.7000" in caplog.text


def test_custo_sem_tokens_aparece_no_resumo():
    resumo = _format_token_stats(
        {
            **_empty_token_stats(),
            "cost_usd": 0.25,
        },
        model=None,
    )
    assert "US$ 0.2500" in resumo


# =============================================================================
# Mensagens do SDK, opções repassadas e resposta vazia
# =============================================================================


class _ThinkingBlockFalso:
    def __init__(self, thinking):
        self.thinking = thinking


class _SystemMessageFalso:
    def __init__(self, subtype):
        self.subtype = subtype


def test_so_os_blocos_de_texto_do_assistente_compoem_a_resposta(sdk_falso):
    """Mensagem de sistema e bloco de raciocínio não entram no JSON lido."""
    sdk_falso["mensagens_do_sdk"] = [
        _SystemMessageFalso("init"),
        _AssistantMessageFalso(
            [
                _ThinkingBlockFalso("vou responder em JSON"),
                _TextBlockFalso('{"sentimento": "neutro", "confianca": 0.5}'),
            ]
        ),
        _ResultMessageFalso(usage=None),
    ]

    resultado = _chamar()

    assert resultado["data"] == {"sentimento": "neutro", "confianca": 0.5}


def test_usage_sem_custo_nao_ganha_chave_de_custo(sdk_falso):
    sdk_falso["mensagens_do_sdk"][-1] = _ResultMessageFalso(
        usage={"input_tokens": 10, "output_tokens": 5}, total_cost_usd=None
    )

    usage = _chamar()["usage"]

    assert usage["total_tokens"] == 15
    assert "cost_usd" not in usage


def test_effort_de_model_kwargs_chega_as_opcoes(sdk_falso):
    _chamar(_config_claude_code(effort="high"))

    assert sdk_falso["opcoes"][0].kwargs["effort"] == "high"


def test_sem_effort_as_opcoes_nao_levam_a_chave(sdk_falso):
    _chamar()

    assert "effort" not in sdk_falso["opcoes"][0].kwargs


def test_sem_modelo_o_runtime_escolhe(sdk_falso):
    """Com model=None, dataframeit não passa modelo e o Claude Code usa o seu padrão."""
    resultado = dataframeit(
        pd.DataFrame({"texto": ["um"]}),
        questions=SampleModel,
        prompt="Analise: {texto}",
        provider="claude_code",
    )

    assert resultado["sentimento"].tolist() == ["positivo"]
    assert "model" not in sdk_falso["opcoes"][0].kwargs


def _resposta(texto):
    return [
        _AssistantMessageFalso([_TextBlockFalso(texto)]),
        _ResultMessageFalso(usage={"input_tokens": 3, "output_tokens": 2}, total_cost_usd=0.1),
    ]


def test_resposta_so_com_espacos_e_recusada(sdk_falso):
    sdk_falso["mensagens_do_sdk"] = _resposta("  \n ")

    with pytest.raises(
        ProviderRejectedOutputError, match=r"^Claude Code SDK retornou resposta vazia$"
    ):
        _chamar()


@pytest.mark.parametrize(
    ("recusada", "trechos"),
    [
        (
            '{"sentimento": "positivo", "confianca": "alta"}',
            [
                '{"sentimento": "positivo", "confianca": "alta"}',
                "- confianca: Input should be a valid number",
                'Valor recusado: "alta"',
            ],
        ),
        ("não é json", ["não é json", "Falha ao decodificar JSON"]),
        ("  ", ["A resposta não veio no formato estruturado pedido."]),
    ],
    ids=["validacao", "parsing", "vazia"],
)
def test_tentativa_depois_da_recusa_leva_o_pedido_de_correcao(sdk_falso, recusada, trechos):
    sdk_falso["por_chamada"] = [_resposta(recusada), _resposta_valida(0.2)]

    with pytest.warns(UserWarning, match=r"Tentativa 1/2 falhou \(ProviderRejectedOutputError\)"):
        resultado = _chamar(replace(_config_claude_code(), max_retries=2))

    primeiro, segundo = sdk_falso["prompts"]
    assert primeiro == "Analise: texto da linha"
    assert segundo.startswith(primeiro + "\n\n")
    for trecho in [*trechos, "Responda de novo ao pedido original"]:
        assert trecho in segundo
    # A correção é só texto do pedido: as travas das ferramentas são as mesmas.
    assert sdk_falso["opcoes"][0].kwargs == sdk_falso["opcoes"][1].kwargs
    assert resultado["usage"]["input_tokens"] == 13
    assert resultado["usage"]["cost_usd"] == pytest.approx(0.3)


def test_tentativa_depois_de_erro_transitorio_repete_o_pedido(sdk_falso):
    sdk_falso["por_chamada"] = [
        _erro_da_api(503, "Service unavailable"),
        _resposta("não é json"),
        _erro_da_api(429, "Rate limited"),
        _resposta_valida(0.2),
    ]

    with pytest.warns(UserWarning, match=r"Tentativa [123]/4 falhou"):
        _chamar(replace(_config_claude_code(), max_retries=4))

    primeiro, segundo, terceiro, quarto = sdk_falso["prompts"]
    assert segundo == primeiro
    assert terceiro != primeiro
    # O 429 depois da recusa repete o pedido com a correção.
    assert quarto == terceiro


# Números como '401' ou '403' aparecem em texto jurídico ("art. 401 da CLT",
# "Súmula 403"); a resposta recusada não pode virar erro de credencial.
@pytest.mark.parametrize(
    "resposta",
    [
        '{"sentimento": "positivo", "confianca": "art. 401 da CLT"}',
        '{"sentimento": "Súmula 403 do STJ", "confianca": 0.9',
    ],
)
def test_resposta_recusada_com_numero_no_texto_e_tentada_de_novo(sdk_falso, resposta):
    sdk_falso["mensagens_do_sdk"] = [
        _AssistantMessageFalso([_TextBlockFalso(resposta)]),
        _ResultMessageFalso(usage=None),
    ]

    with (
        pytest.warns(UserWarning, match=r"Tentativa 1/2 falhou \(ProviderRejectedOutputError\)"),
        pytest.raises(ProviderRejectedOutputError) as erro,
    ):
        _chamar(replace(_config_claude_code(), max_retries=2))

    assert len(sdk_falso["opcoes"]) == 2
    mensagem = str(erro.value)
    assert "401" not in mensagem
    assert "403" not in mensagem
    amigavel = get_friendly_error_message(erro.value, "claude_code")
    assert "AUTENTICAÇÃO" not in amigavel
    assert "PERMISSÃO" not in amigavel


def test_resposta_recusada_leva_caminho_e_regra_sem_o_valor(sdk_falso):
    sdk_falso["mensagens_do_sdk"] = [
        _AssistantMessageFalso(
            [_TextBlockFalso('{"sentimento": "positivo", "confianca": "valor secreto"}')]
        ),
        _ResultMessageFalso(usage=None),
    ]

    with pytest.raises(ProviderRejectedOutputError) as erro:
        _chamar()

    assert str(erro.value) == (
        "Falha na validação da resposta: 1 erro(s): confianca: "
        "Input should be a valid number, unable to parse string as a number"
    )


# =============================================================================
# Erro da API que o SDK levanta depois do ResultMessage de erro
# =============================================================================
#
# Quando a API recusa a chamada, o CLI emite o ResultMessage com is_error e sai
# com código não zero; o SDK entrega a mensagem e depois levanta a saída do
# processo (ResultError nas versões recentes). A exceção falsa imita o texto do
# ResultError, que só traz o número do status quando a mensagem da API o traz.


class _ResultErrorFalso(Exception):
    def __init__(self, texto, status):
        super().__init__(f"Claude Code returned an error result: {texto} (exit code: 1)")
        self.api_error_status = status


def _erro_da_api(status, texto, custo=None):
    return [
        _resultado(
            is_error=True,
            subtype="success",
            api_error_status=status,
            result=texto,
            total_cost_usd=custo,
        ),
        _ResultErrorFalso(texto, status),
    ]


def _config_com_tentativas(max_retries):
    return replace(_config_claude_code(), max_retries=max_retries)


@pytest.mark.parametrize(
    ("status", "texto"),
    [
        (401, "Invalid API key · Please run /login"),
        (400, "API Error: 400 invalid_request_error"),
    ],
)
def test_erro_definitivo_da_api_nao_e_repetido(sdk_falso, status, texto):
    sdk_falso["mensagens_do_sdk"] = _erro_da_api(status, texto)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ProviderError) as erro:
            _chamar(_config_com_tentativas(3))

    assert len(sdk_falso["opcoes"]) == 1
    assert is_recoverable_error(erro.value) is False
    assert is_rate_limit_error(erro.value) is False


def test_sobrecarga_da_api_e_repetida_como_rate_limit(sdk_falso):
    sdk_falso["mensagens_do_sdk"] = _erro_da_api(529, "API Error: Overloaded")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ProviderOverloadedError) as erro:
            _chamar(_config_com_tentativas(3))

    assert len(sdk_falso["opcoes"]) == 3
    assert is_rate_limit_error(erro.value) is True


def test_dataframeit_grava_as_tentativas_feitas_pelo_claude_code(sdk_falso):
    sdk_falso["mensagens_do_sdk"] = _erro_da_api(529, "API Error: Overloaded")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        saida = dataframeit(
            pd.DataFrame({"texto": ["a"]}),
            questions=SampleModel,
            prompt="{texto}",
            provider="claude_code",
            max_retries=2,
            base_delay=0.0,
        )

    assert len(sdk_falso["opcoes"]) == 2
    assert (
        saida["_error_details"]
        .iloc[0]
        .startswith("[Falhou após 2 tentativa(s)] ProviderOverloadedError: ")
    )


def test_custo_de_cada_tentativa_recusada_entra_no_total(sdk_falso):
    sdk_falso["por_chamada"] = [
        _erro_da_api(529, "API Error: Overloaded", custo=0.1),
        _erro_da_api(529, "API Error: Overloaded", custo=0.2),
        _resposta_valida(0.3),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resultado = _chamar(_config_com_tentativas(3))

    assert resultado["usage"]["cost_usd"] == pytest.approx(0.6)


def test_linha_recusada_pela_api_leva_o_custo_no_registro_da_falha(sdk_falso, registro_da_falha):
    sdk_falso["mensagens_do_sdk"] = _erro_da_api(401, "Invalid API key", custo=0.05)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ProviderError) as erro:
            _chamar(_config_com_tentativas(3))

    assert registro_da_falha(erro.value).usage["cost_usd"] == pytest.approx(0.05)


def test_rate_limit_da_api_reduz_os_workers(sdk_falso, monkeypatch):
    sdk_falso["mensagens_do_sdk"] = _erro_da_api(429, "API Error: Rate limited")
    # O evento de rate limit é limpo na hora, sem o timer de 5 s.
    monkeypatch.setattr(
        "dataframeit.core.threading.Timer",
        lambda _intervalo, funcao: types.SimpleNamespace(start=funcao),
    )

    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        dataframeit(
            pd.DataFrame({"texto": ["a", "b"]}),
            questions=SampleModel,
            prompt="{texto}",
            provider="claude_code",
            parallel_requests=2,
            max_retries=1,
        )

    assert any("Reduzindo workers de 2 para 1" in str(aviso.message) for aviso in avisos)


@pytest.mark.parametrize(
    "mensagens",
    [
        [],
        [_ResultMessageFalso(usage=None)],
    ],
    ids=["sem_resultado", "depois_de_resultado_sem_erro"],
)
def test_falha_do_sdk_sem_resultado_de_erro_e_repassada(sdk_falso, mensagens):
    sdk_falso["mensagens_do_sdk"] = [*mensagens, RuntimeError("Command failed (exit code: 1)")]

    with pytest.raises(RuntimeError, match="Command failed"):
        _chamar()


@pytest.mark.parametrize("interrupcao", [KeyboardInterrupt, asyncio.CancelledError])
def test_interrupcao_depois_do_resultado_de_erro_sobe_intacta(sdk_falso, interrupcao):
    # Ctrl+C ou cancelamento da tarefa não é falha do SDK: mesmo com um ResultMessage
    # de erro já recebido, a interrupção sobe como veio, sem virar erro da API.
    sdk_falso["mensagens_do_sdk"] = [
        _resultado(is_error=True, subtype="success", api_error_status=529),
        interrupcao(),
    ]

    with pytest.raises(interrupcao):
        _chamar(_config_com_tentativas(3))

    assert len(sdk_falso["opcoes"]) == 1


class _TransporteDoSdkFalso:
    """Transporte no lugar do processo do CLI, para o laço de leitura do SDK instalado.

    Responde ao initialize, entrega o frame `result` de erro da API e falha com
    a saída do processo, a sequência que o SDK converte em exceção.
    """

    def __init__(self, erro_de_saida):
        self.erro_de_saida = erro_de_saida
        self.fila: asyncio.Queue[Any] = asyncio.Queue()

    async def connect(self):
        pass

    async def write(self, dados):
        mensagem = json.loads(dados)
        if mensagem.get("type") == "control_request":
            resposta = {"subtype": "success", "request_id": mensagem["request_id"]}
            await self.fila.put({"type": "control_response", "response": resposta})
        elif mensagem.get("type") == "user":
            await self.fila.put(
                {
                    "type": "result",
                    "subtype": "success",
                    "duration_ms": 1,
                    "duration_api_ms": 1,
                    "is_error": True,
                    "num_turns": 1,
                    "session_id": "s",
                    "total_cost_usd": 0.05,
                    "api_error_status": 401,
                    "result": "Invalid API key · Please run /login",
                }
            )
            await self.fila.put(self.erro_de_saida)

    async def read_messages(self):
        while True:
            item = await self.fila.get()
            if isinstance(item, Exception):
                raise item
            yield item

    async def end_input(self):
        pass

    async def close(self):
        pass

    def is_ready(self):
        return True


def _chamar_pelo_sdk_real(monkeypatch):
    """Chama o provider com o SDK instalado e devolve a exceção e o número de chamadas."""
    pytest.importorskip("claude_agent_sdk")
    from claude_agent_sdk import ProcessError  # noqa: PLC0415
    from claude_agent_sdk._internal import client as cliente_do_sdk  # noqa: PLC0415

    transportes = []

    def transporte(**_kwargs):
        transportes.append(_TransporteDoSdkFalso(ProcessError("Command failed", exit_code=1)))
        return transportes[-1]

    monkeypatch.setattr(cliente_do_sdk, "SubprocessCLITransport", transporte)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ProviderError) as erro:
            _chamar(_config_com_tentativas(3))
    return erro.value, len(transportes)


def test_sdk_real_classifica_pelo_resultado_de_erro_e_soma_o_custo(monkeypatch, registro_da_falha):
    """Laço de leitura do SDK instalado sobre um transporte falso, sem processo nem rede."""
    erro, chamadas = _chamar_pelo_sdk_real(monkeypatch)

    assert registro_da_falha(erro).usage["cost_usd"] == pytest.approx(0.05 * chamadas)


def test_sdk_real_nao_repete_o_401(monkeypatch):
    pytest.importorskip("claude_agent_sdk")

    erro, chamadas = _chamar_pelo_sdk_real(monkeypatch)

    assert chamadas == 1
    assert "status 401" in str(erro)


class ModeloQueSerializaPeloAlias(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)
    sentimento: str = Field(alias="Sentimento")


def test_resposta_devolve_o_campo_pelo_nome_com_serialize_by_alias(sdk_falso):
    """A coluna do campo tem o nome dele, e não o alias com que o dump o traz."""
    sdk_falso["mensagens_do_sdk"] = [
        _AssistantMessageFalso([_TextBlockFalso('{"Sentimento": "neutro"}')]),
        _ResultMessageFalso(usage=None),
    ]

    resultado = call_claude_code(
        "texto", ModeloQueSerializaPeloAlias, "{texto}", _config_claude_code()
    )

    assert resultado["data"] == {"sentimento": "neutro"}


class _Cidade(BaseModel):
    model_config = ConfigDict(frozen=True)
    nome: str


class _ConjuntoDeModelo(BaseModel):
    campo: set[_Cidade]


def test_conjunto_de_submodelos_volta_como_lista(sdk_falso):
    sdk_falso["mensagens_do_sdk"] = [
        _AssistantMessageFalso([_TextBlockFalso('{"campo": [{"nome": "SP"}, {"nome": "RJ"}]}')]),
        _ResultMessageFalso(usage=None),
    ]

    resultado = call_claude_code(
        "texto da linha",
        _ConjuntoDeModelo,
        "Analise: {texto}",
        replace(_config_claude_code(), max_retries=3),
    )

    assert resultado["data"] == {"campo": [{"nome": "RJ"}, {"nome": "SP"}]}
    assert len(sdk_falso["opcoes"]) == 1


class _ChaveDeModelo(BaseModel):
    campo: dict[_Cidade, int]

    @field_validator("campo", mode="before")
    @classmethod
    def _chave_em_modelo(cls, valor):
        return {_Cidade(nome=nome): numero for nome, numero in valor.items()}


def test_chave_de_dict_que_e_submodelo_interrompe_sem_nova_tentativa(sdk_falso):
    sdk_falso["mensagens_do_sdk"] = [
        _AssistantMessageFalso([_TextBlockFalso('{"campo": {"SP": 1}}')]),
        _ResultMessageFalso(usage=None),
    ]

    with pytest.raises(ProviderAbortError, match="unhashable type: 'dict'"):
        call_claude_code(
            "texto da linha",
            _ChaveDeModelo,
            "Analise: {texto}",
            replace(_config_claude_code(), max_retries=3),
        )

    assert len(sdk_falso["opcoes"]) == 1
