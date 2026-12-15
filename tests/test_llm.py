"""Testes para dataframeit.llm."""

import copy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel, ConfigDict, Field

from dataframeit.llm import (
    LLMConfig,
    SearchConfig,
    SearchGroupConfig,
    _create_langchain_llm,
    build_prompt,
    call_langchain,
    chat_model,
)


class SampleModel(BaseModel):
    campo: str = Field(description="Campo de teste")


class TestBuildPrompt:
    """Substituicao do placeholder {texto} no template."""

    def test_substitui_placeholder(self):

        result = build_prompt("Analise: {texto}", "ola mundo")
        assert result == "Analise: ola mundo"

    def test_multiplas_ocorrencias(self):

        result = build_prompt("{texto} e {texto}", "X")
        assert result == "X e X"

    def test_template_sem_placeholder(self):

        result = build_prompt("template fixo", "ignorado")
        assert result == "template fixo"


class TestSearchGroupConfigDefaults:
    def test_defaults_none(self):

        cfg = SearchGroupConfig(fields=["a", "b"])
        assert cfg.fields == ["a", "b"]
        assert cfg.prompt is None
        assert cfg.max_results is None
        assert cfg.search_depth is None


class TestSearchConfigDefaults:
    def test_defaults(self):

        cfg = SearchConfig()
        assert cfg.enabled is False
        assert cfg.provider == "tavily"
        assert cfg.per_field is False
        assert cfg.max_results == 5
        assert cfg.search_depth == "basic"
        assert cfg.groups is None


class TestCreateLangchainLLM:
    """Parametros que chegam ao init_chat_model do LangChain."""

    def _kwargs_repassados(self, extra_kwargs=None, api_key=None):

        with patch("langchain.chat_models.init_chat_model") as init_chat_model:
            _create_langchain_llm("modelo-x", "anthropic", api_key, extra_kwargs)
        init_chat_model.assert_called_once()
        return init_chat_model.call_args

    def test_nao_injeta_temperature(self):
        """Varios modelos atuais rejeitam temperature com erro 400."""
        chamada = self._kwargs_repassados()
        assert chamada.args == ("modelo-x",)
        assert chamada.kwargs == {"model_provider": "anthropic"}

    def test_repassa_temperature_explicita(self):
        chamada = self._kwargs_repassados(extra_kwargs={"temperature": 0, "seed": 42})
        assert chamada.kwargs["temperature"] == 0
        assert chamada.kwargs["seed"] == 42

    def test_repassa_api_key(self):
        chamada = self._kwargs_repassados(api_key="chave")
        assert chamada.kwargs == {"model_provider": "anthropic", "api_key": "chave"}

    def test_copia_dicts_e_listas_e_compartilha_objetos(self):
        """A integração recebe cópia dos contêineres, e os objetos são os mesmos."""
        limitador = object()
        extra = {
            "model_kwargs": {"thinking": {"type": "enabled"}},
            "stop": ["fim"],
            "rate_limiter": limitador,
        }
        chamada = self._kwargs_repassados(extra_kwargs=extra)
        assert chamada.kwargs["model_kwargs"] == extra["model_kwargs"]
        assert chamada.kwargs["model_kwargs"] is not extra["model_kwargs"]
        assert chamada.kwargs["model_kwargs"]["thinking"] is not extra["model_kwargs"]["thinking"]
        assert chamada.kwargs["stop"] == ["fim"]
        assert chamada.kwargs["stop"] is not extra["stop"]
        assert chamada.kwargs["rate_limiter"] is limitador


@pytest.mark.parametrize(
    ("modulo", "provider", "modelo", "aninhado", "campo"),
    [
        (
            "langchain_anthropic",
            "anthropic",
            "claude-sonnet-4-6",
            {"thinking": {"type": "enabled", "budget_tokens": 2000}},
            "thinking",
        ),
        ("langchain_openai", "openai", "gpt-5", {"reasoning": {"effort": "low"}}, "reasoning"),
        (
            "langchain_google_genai",
            "google_genai",
            "gemini-2.5-flash",
            {"thinking_budget": 10},
            "thinking_budget",
        ),
    ],
)
def test_criar_modelo_nao_altera_model_kwargs_do_usuario(modulo, provider, modelo, aninhado, campo):
    """A integração tira o parâmetro de model_kwargs aninhado, e o dict do usuário fica intacto.

    Sem a cópia, o segundo modelo da mesma config (outra chamada ao
    dataframeit, o agente de busca, os modos por campo) sairia sem o parâmetro.
    """
    pytest.importorskip(modulo)

    model_kwargs = {"model_kwargs": aninhado}
    esperado = copy.deepcopy(model_kwargs)
    config = LLMConfig(
        model=modelo,
        provider=provider,
        api_key="chave",
        max_retries=1,
        base_delay=0.0,
        max_delay=0.0,
        rate_limit_delay=0.0,
        model_kwargs=model_kwargs,
    )
    for _ in range(2):
        with pytest.warns(UserWarning, match="should be specified explicitly"):
            llm = chat_model(config)
        assert getattr(llm, campo) == esperado["model_kwargs"][campo]
    assert model_kwargs == esperado


class TestLLMConfigDefaults:
    def test_model_kwargs_factory(self):
        """model_kwargs deve ser dict independente entre instancias."""

        cfg1 = LLMConfig(
            model="m",
            provider="p",
            api_key=None,
            max_retries=1,
            base_delay=1.0,
            max_delay=2.0,
            rate_limit_delay=0.0,
        )
        cfg2 = LLMConfig(
            model="m",
            provider="p",
            api_key=None,
            max_retries=1,
            base_delay=1.0,
            max_delay=2.0,
            rate_limit_delay=0.0,
        )
        cfg1.model_kwargs["x"] = 1
        assert cfg2.model_kwargs == {}

    def test_search_config_default_none(self):

        cfg = LLMConfig(
            model="m",
            provider="p",
            api_key=None,
            max_retries=1,
            base_delay=1.0,
            max_delay=2.0,
            rate_limit_delay=0.0,
        )
        assert cfg.search_config is None


def _make_config():

    return LLMConfig(
        model="gemini-test",
        provider="google_genai",
        api_key="key",
        max_retries=1,
        base_delay=0.0,
        max_delay=0.0,
        rate_limit_delay=0.0,
    )


def _patch_call_langchain(structured_llm):
    """Patches _create_langchain_llm para retornar um LLM cujo with_structured_output
    devolve structured_llm."""
    base_llm = MagicMock()
    base_llm.with_structured_output.return_value = structured_llm
    return patch("dataframeit.llm._create_langchain_llm", return_value=base_llm)


class TestCallLangchain:
    def test_sucesso_retorna_data_e_usage(self):

        parsed = SampleModel(campo="valor")
        raw = SimpleNamespace(
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "input_token_details": {"cache_read": 6, "cache_creation": 4},
                "output_token_details": {"reasoning": 2},
            }
        )
        structured_llm = MagicMock()
        structured_llm.invoke.return_value = {"parsed": parsed, "raw": raw, "parsing_error": None}

        with _patch_call_langchain(structured_llm):
            result = call_langchain("texto", SampleModel, "Use: {texto}", _make_config())

        assert result["data"] == {"campo": "valor"}
        assert result["usage"] == {
            "input_tokens": 10,
            "cached_input_tokens": 6,
            "output_tokens": 5,
            "total_tokens": 15,
            "reasoning_tokens": 2,
        }
        # retry_with_backoff adiciona _retry_info ao dict de resultado
        assert "_retry_info" in result
        # E o prompt enviado tem o placeholder substituido
        sent_prompt = structured_llm.invoke.call_args[0][0]
        assert sent_prompt == "Use: texto"

    def test_parsing_error_levanta_value_error(self):

        structured_llm = MagicMock()
        structured_llm.invoke.return_value = {
            "parsed": None,
            "raw": None,
            "parsing_error": "schema invalido",
        }

        with _patch_call_langchain(structured_llm), pytest.raises(ValueError, match="parsing"):
            call_langchain("t", SampleModel, "{texto}", _make_config())

    def test_parsed_none_sem_parsing_error_levanta_value_error(self):

        structured_llm = MagicMock()
        structured_llm.invoke.return_value = {"parsed": None, "raw": None, "parsing_error": None}

        with _patch_call_langchain(structured_llm), pytest.raises(ValueError, match="None"):
            call_langchain("t", SampleModel, "{texto}", _make_config())

    def test_usage_metadata_como_objeto(self):
        """usage_metadata pode vir como objeto (nao dict) em algumas integracoes."""

        meta = SimpleNamespace(
            input_tokens=3,
            output_tokens=4,
            total_tokens=7,
            input_token_details=SimpleNamespace(cache_read=2, cache_creation=1),
            output_token_details=SimpleNamespace(reasoning=2),
        )
        raw = SimpleNamespace(usage_metadata=meta)
        structured_llm = MagicMock()
        structured_llm.invoke.return_value = {
            "parsed": SampleModel(campo="x"),
            "raw": raw,
            "parsing_error": None,
        }

        with _patch_call_langchain(structured_llm):
            result = call_langchain("t", SampleModel, "{texto}", _make_config())

        assert result["usage"]["input_tokens"] == 3
        assert result["usage"]["cached_input_tokens"] == 2
        assert result["usage"]["output_tokens"] == 4
        assert result["usage"]["total_tokens"] == 7
        assert result["usage"]["reasoning_tokens"] == 2

    def test_output_token_details_como_objeto_com_meta_dict(self):
        """meta dict + output_token_details como objeto: getattr fallback."""

        raw = SimpleNamespace(
            usage_metadata={
                "input_tokens": 3,
                "output_tokens": 4,
                "total_tokens": 7,
                "output_token_details": SimpleNamespace(reasoning=7),
            }
        )
        structured_llm = MagicMock()
        structured_llm.invoke.return_value = {
            "parsed": SampleModel(campo="x"),
            "raw": raw,
            "parsing_error": None,
        }

        with _patch_call_langchain(structured_llm):
            result = call_langchain("t", SampleModel, "{texto}", _make_config())

        assert result["usage"]["reasoning_tokens"] == 7

    def test_sem_output_token_details_reasoning_zero(self):

        raw = SimpleNamespace(
            usage_metadata={
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
            }
        )
        structured_llm = MagicMock()
        structured_llm.invoke.return_value = {
            "parsed": SampleModel(campo="x"),
            "raw": raw,
            "parsing_error": None,
        }

        with _patch_call_langchain(structured_llm):
            result = call_langchain("t", SampleModel, "{texto}", _make_config())

        assert result["usage"]["reasoning_tokens"] == 0

    def test_raw_sem_usage_metadata_retorna_usage_none(self):

        raw = SimpleNamespace()  # sem atributo usage_metadata
        structured_llm = MagicMock()
        structured_llm.invoke.return_value = {
            "parsed": SampleModel(campo="x"),
            "raw": raw,
            "parsing_error": None,
        }

        with _patch_call_langchain(structured_llm):
            result = call_langchain("t", SampleModel, "{texto}", _make_config())

        assert result["usage"] is None

    def test_usage_metadata_vazio_retorna_usage_none(self):
        """usage_metadata=None (nao todo provider o expoe) -> usage None."""

        raw = SimpleNamespace(usage_metadata=None)
        structured_llm = MagicMock()
        structured_llm.invoke.return_value = {
            "parsed": SampleModel(campo="x"),
            "raw": raw,
            "parsing_error": None,
        }

        with _patch_call_langchain(structured_llm):
            result = call_langchain("t", SampleModel, "{texto}", _make_config())

        assert result["usage"] is None


class ModeloQueSerializaPeloAlias(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)
    campo: str = Field(alias="Campo")


def test_call_langchain_devolve_o_campo_pelo_nome_com_serialize_by_alias():
    """A coluna do campo tem o nome dele, e não o alias com que o dump o traz."""
    structured_llm = MagicMock()
    structured_llm.invoke.return_value = {
        "parsed": ModeloQueSerializaPeloAlias(Campo="valor"),
        "raw": None,
        "parsing_error": None,
    }

    with _patch_call_langchain(structured_llm):
        result = call_langchain("texto", ModeloQueSerializaPeloAlias, "{texto}", _make_config())

    assert result["data"] == {"campo": "valor"}
