"""Testes para inferência de provider em dataframeit.errors."""

import linecache
import warnings
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel, ValidationError, create_model
from typing_extensions import override

from dataframeit import dataframeit
from dataframeit.claude_code import _raise_for_result_error
from dataframeit.errors import (
    MAX_REJECTED_RULES,
    ProviderError,
    ProviderOutputError,
    ProviderRejectedOutputError,
    ProviderTransientError,
    _infer_provider_info,
    get_friendly_error_message,
    is_rate_limit_error,
    retry_with_backoff,
    validation_error_summary,
)


class TestInferProviderInfoOverrides:
    """Overrides para providers cloud (Vertex AI, Bedrock, Azure OpenAI)."""

    def test_google_vertexai(self):
        info = _infer_provider_info("google_vertexai")
        assert info["package"] == "langchain_google_vertexai"
        assert info["install"] == "langchain-google-vertexai"
        assert info["env_var"] is None
        assert info["name"] == "Google Vertex AI"
        assert "gcloud" in info["auth_hint"]

    def test_bedrock(self):
        info = _infer_provider_info("bedrock")
        assert info["package"] == "langchain_aws"
        assert info["install"] == "langchain-aws"
        assert info["env_var"] is None
        assert info["name"] == "AWS Bedrock"
        assert "aws" in info["auth_hint"].lower()

    def test_bedrock_converse(self):
        info = _infer_provider_info("bedrock_converse")
        assert info["package"] == "langchain_aws"
        assert info["install"] == "langchain-aws"
        assert info["env_var"] is None
        assert info["name"] == "AWS Bedrock (Converse)"

    def test_azure_openai(self):
        info = _infer_provider_info("azure_openai")
        assert info["package"] == "langchain_openai"
        assert info["install"] == "langchain-openai"
        assert info["env_var"] == "AZURE_OPENAI_API_KEY"
        assert info["name"] == "Azure OpenAI"

    def test_azure_ai(self):
        info = _infer_provider_info("azure_ai")
        assert info["package"] == "langchain_azure_ai"
        assert info["install"] == "langchain-azure-ai"
        # O langchain-azure-ai não lê chave de variável de ambiente própria.
        assert info["env_var"] is None
        assert info["name"] == "Microsoft Foundry (azure_ai)"


class TestInferProviderInfoHeuristic:
    """A heurística genérica continua valendo para providers sem override."""

    def test_google_genai(self):
        info = _infer_provider_info("google_genai")
        assert info["package"] == "langchain_google_genai"
        assert info["install"] == "langchain-google-genai"
        assert info["env_var"] == "GOOGLE_API_KEY"
        assert info["name"] == "Google Gemini"

    def test_openai(self):
        info = _infer_provider_info("openai")
        assert info["package"] == "langchain_openai"
        assert info["env_var"] == "OPENAI_API_KEY"

    def test_anthropic(self):
        info = _infer_provider_info("anthropic")
        assert info["package"] == "langchain_anthropic"
        assert info["env_var"] == "ANTHROPIC_API_KEY"

    def test_unknown_provider_falls_back(self):
        info = _infer_provider_info("foo_bar")
        assert info["package"] == "langchain_foo_bar"
        assert info["install"] == "langchain-foo-bar"
        assert info["env_var"] == "FOO_BAR_API_KEY"
        assert info["name"] == "Foo Bar"

    def test_empty_provider(self):
        info = _infer_provider_info("")
        assert info["package"] is None
        assert info["name"] == "LLM"


class TestFriendlyAuthErrorWithoutEnvVar:
    """Mensagem de auth deve adaptar quando provider usa credenciais SDK."""

    def test_vertexai_auth_error_uses_sdk_message(self):

        msg = get_friendly_error_message(
            Exception("AuthenticationError: invalid credentials"),
            provider="google_vertexai",
        )
        assert "Google Vertex AI" in msg
        assert "gcloud auth application-default login" in msg
        # Não deve sugerir export de API key inexistente
        assert "GOOGLE_VERTEXAI_API_KEY" not in msg

    def test_bedrock_auth_error_uses_sdk_message(self):

        msg = get_friendly_error_message(
            Exception("AuthenticationError: 401"),
            provider="bedrock_converse",
        )
        assert "aws configure" in msg.lower() or "AWS_ACCESS_KEY_ID" in msg
        assert "BEDROCK_CONVERSE_API_KEY" not in msg

    def test_azure_ai_auth_error_pede_endpoint_e_credencial(self):
        # O erro do ChatOpenAI sem chave, com que o langchain-azure-ai falha.
        msg = get_friendly_error_message(
            Exception("The api_key client option must be set"), provider="azure_ai"
        )
        assert "Microsoft Foundry (azure_ai)" in msg
        assert "services.ai.azure.com/openai/v1" in msg
        assert "DefaultAzureCredential()" in msg
        assert "AZURE_API_KEY" not in msg
        assert "OPENAI_API_KEY" in msg
        # A dica cabe na caixa.
        assert all(len(linha) == 80 for linha in msg.splitlines() if linha.startswith("║"))

    def test_openai_auth_error_keeps_api_key_message(self):

        msg = get_friendly_error_message(
            Exception("AuthenticationError: bad key"),
            provider="openai",
        )
        assert "OPENAI_API_KEY" in msg
        assert "export OPENAI_API_KEY" in msg


class _ResultadoQueFalhaAoAnotar(dict[str, Any]):
    """Dict cuja gravação de chave levanta um erro transitório."""

    @override
    def __setitem__(self, chave, valor):
        msg = "falha ao anotar o resultado"
        raise ProviderTransientError(msg)


def test_falha_ao_anotar_o_resultado_ganha_nova_tentativa():
    chamadas = []

    def funcao():
        # Só o resultado da primeira tentativa falha ao ser anotado. A contagem
        # fica na lista do teste, que nasce vazia a cada execução, e o teste
        # passa também quando roda de novo no mesmo processo.
        chamadas.append(1)
        return _ResultadoQueFalhaAoAnotar() if len(chamadas) == 1 else {}

    with pytest.warns(UserWarning, match="Tentativa 1/2 falhou"):
        resultado = retry_with_backoff(funcao, max_retries=2, base_delay=0, max_delay=0)

    assert len(chamadas) == 2
    assert resultado["_retry_info"]["retries"] == 1


def test_backoff_acima_de_1024_tentativas_fica_no_teto_e_devolve_o_erro_original():
    def funcao():
        msg = "falha transitória"
        raise ProviderTransientError(msg)

    esperas = []
    with (
        patch("dataframeit.errors.time.sleep", side_effect=esperas.append),
        pytest.warns(UserWarning, match="Tentativa"),
        pytest.raises(ProviderTransientError, match="falha transitória"),
    ):
        retry_with_backoff(funcao, max_retries=1100, base_delay=1.0, max_delay=2.0)

    assert len(esperas) == 1099
    assert 2.0 <= min(esperas[1:]) <= max(esperas) <= 2.2


class _Modelo(BaseModel):
    campo: str


@pytest.mark.parametrize(
    ("erro", "aviso"),
    [
        (ProviderTransientError("instável"), "Tentativa 1/2 falhou"),
        (ProviderError("recusado"), "Erro não-recuperável detectado"),
    ],
)
def test_aviso_do_retry_aponta_a_chamada_do_usuario(erro, aviso):
    modelo = MagicMock()
    modelo.invoke.side_effect = erro
    with (
        patch("dataframeit.core.validate_provider_dependencies"),
        patch("dataframeit.core.build_structured_llm", return_value=modelo),
        patch("dataframeit.llm.chat_model"),
        pytest.warns(UserWarning, match="Falha ao processar linha 0"),
        pytest.warns(UserWarning, match=aviso) as avisos,
    ):
        dataframeit(["a"], _Modelo, "{texto}", max_retries=2, base_delay=0, max_delay=0)

    (registro,) = [a for a in avisos if aviso in str(a.message)]
    assert registro.filename == __file__
    assert "dataframeit([" in linecache.getline(registro.filename, registro.lineno)


def test_defaults_publicos_de_backoff_controlam_esperas():
    """Os defaults da API, e não só os de retry_with_backoff, decidem as pausas."""
    modelo = MagicMock()
    modelo.invoke.side_effect = TimeoutError("provider indisponível")
    esperas = []
    with (
        patch("dataframeit.core.validate_provider_dependencies"),
        patch("dataframeit.core.build_structured_llm", return_value=modelo),
        patch("dataframeit.llm.chat_model"),
        patch("dataframeit.errors.time.sleep", side_effect=esperas.append),
        patch("dataframeit.errors.random.uniform", return_value=0),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        dataframeit(["a"], _Modelo, "{texto}", max_retries=7)

    assert modelo.invoke.call_count == 7
    assert esperas == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0]


# O resumo de um erro de validação pode trazer texto da resposta, como a
# mensagem de um validador próprio; um número nele não pode decidir a categoria
# do erro.
_RESUMO_COM_NUMERO = (
    "Resposta do Codex não corresponde ao schema: 1 erro(s): "
    "fundamento: Value error, art. {numero} da CLT não consta da lista"
)


def test_resposta_fora_do_contrato_nao_vira_erro_de_credencial():
    erro = ProviderOutputError(_RESUMO_COM_NUMERO.format(numero=401))

    amigavel = get_friendly_error_message(erro, "codex")

    assert amigavel.startswith("RESPOSTA FORA DO CONTRATO DE SAÍDA")
    assert "login" not in amigavel


def test_mensagem_da_resposta_fora_do_contrato_traz_o_detalhe_do_erro():
    erro = ProviderOutputError(_RESUMO_COM_NUMERO.format(numero=401))
    amigavel = get_friendly_error_message(erro, "codex")

    assert str(erro) in amigavel
    assert "não é tentada de novo" in amigavel


def test_resumo_da_validacao_conta_todos_os_erros_e_lista_ate_o_teto():
    campos = {f"campo_{i}": (int, ...) for i in range(MAX_REJECTED_RULES + 5)}
    # Campos por **kwargs, que o ty não casa com as sobrecargas de create_model.
    modelo = create_model("MuitosCampos", **campos)  # ty: ignore[no-matching-overload]
    with pytest.raises(ValidationError) as recusa:
        modelo.model_validate({})

    resumo = validation_error_summary(recusa.value)

    assert resumo.startswith(f"{MAX_REJECTED_RULES + 5} erro(s): ")
    assert resumo.count("Field required") == MAX_REJECTED_RULES


# Só os providers do LangChain levam o erro de volta ao modelo; o claude_code
# repete o pedido, e a mensagem da classe vale para os dois caminhos.
def test_mensagem_da_resposta_recusada_nao_promete_retorno_ao_modelo():
    erro = ProviderRejectedOutputError("Falha na validação da resposta: 1 erro(s): campo: regra")

    amigavel = get_friendly_error_message(erro, "claude_code")

    assert str(erro) in amigavel
    assert "ao modelo" not in amigavel.lower()


def test_numero_no_resumo_da_validacao_nao_conta_como_rate_limit():
    erro = ProviderOutputError(_RESUMO_COM_NUMERO.format(numero=429))

    assert is_rate_limit_error(erro) is False


# Rate limit do pacote é só ProviderOverloadedError. O ProviderError do
# claude_code leva na mensagem o campo result do SDK, que pode trazer texto do
# modelo, e um "429" ali não pode reduzir os workers.
def test_429_no_result_do_claude_code_nao_conta_como_rate_limit():
    resultado = SimpleNamespace(
        is_error=True,
        subtype="error_max_turns",
        api_error_status=None,
        errors=None,
        result="Fundamento: art. 429 do CPC",
    )
    with pytest.raises(ProviderError) as falha:
        _raise_for_result_error(resultado)

    assert type(falha.value) is ProviderError
    assert "art. 429 do CPC" in str(falha.value)
    assert is_rate_limit_error(falha.value) is False


# Nenhum ProviderError é lido pelo texto, nem o turno do codex que falha só com
# "429 Too Many Requests" na mensagem, sem código classificável.
@pytest.mark.parametrize(
    "mensagem",
    ["Turno Codex falhou: 429 Too Many Requests", "Claude Code falhou: art. 429 do CPC"],
)
def test_provider_error_com_429_na_mensagem_nao_conta_como_rate_limit(mensagem):
    assert is_rate_limit_error(ProviderError(mensagem)) is False


# === Azure: configuração, credencial, permissão e deployment ===

_ESCOPO_AZURE_OPENAI = "https://cognitiveservices.azure.com/.default"
_ESCOPO_V1 = "https://ai.azure.com/.default"
_AZURE_OPENAI = {
    "azure_endpoint": "https://meu-recurso.openai.azure.com/",
    "azure_deployment": "meu-deployment",
    "api_version": "2025-03-01-preview",
}
_V1 = "https://meu-recurso.openai.azure.com/openai/v1/"
_CORPO_401 = {
    "error": {
        "code": "401",
        "message": "Access denied due to invalid subscription key or wrong API endpoint.",
    }
}
_CORPO_403 = {
    "error": {"code": "403", "message": "Access denied due to Virtual Network/Firewall rules."}
}
_CORPO_404 = {
    "error": {
        "code": "DeploymentNotFound",
        "message": "The API deployment for this resource does not exist.",
    }
}


def _modelo_openai(provider: str, **model_kwargs: Any) -> Any:
    pytest.importorskip("langchain_openai")
    from langchain.chat_models import init_chat_model  # noqa: PLC0415

    return init_chat_model("gpt-6-luna", model_provider=provider, **model_kwargs)


def _erro_ao_criar(**model_kwargs: Any) -> Exception:
    """A exceção real com que o AzureChatOpenAI recusa a configuração."""
    with pytest.raises(Exception) as falha:  # noqa: PT011 (ValidationError ou OpenAIError)
        _modelo_openai("azure_openai", **model_kwargs)
    return falha.value


def _erro_da_chamada(
    provider: str, status: int, corpo: dict[str, Any], **model_kwargs: Any
) -> Exception:
    """A exceção real do SDK da OpenAI para a resposta HTTP dada, sem rede."""
    pytest.importorskip("langchain_openai")
    import importlib  # noqa: PLC0415

    import openai  # noqa: PLC0415

    sdk = importlib.import_module("openai._base_client")
    http = getattr(sdk, "httpx2", None) or importlib.import_module("httpx")
    cliente = http.Client(
        transport=http.MockTransport(lambda _pedido: http.Response(status, json=corpo))
    )
    modelo = _modelo_openai(provider, http_client=cliente, max_retries=0, **model_kwargs)
    with pytest.raises(openai.APIStatusError) as falha:
        modelo.invoke("oi")
    return falha.value


def _moldura_de_80(msg: str) -> bool:
    return all(len(linha) == 80 for linha in msg.splitlines())


@pytest.mark.usefixtures("sem_ambiente_do_azure")
class TestMensagensDoAzure:
    """Caixas do azure_openai, do endpoint v1 (provider openai) e do azure_ai."""

    def test_endpoint_ausente_diz_o_que_passar(self):
        erro = _erro_ao_criar(api_key="k", api_version="2025-03-01-preview")
        assert "azure_endpoint" in str(erro)
        msg = get_friendly_error_message(erro, provider="azure_openai")
        assert "CONFIGURAÇÃO DO AZURE OPENAI INCOMPLETA" in msg
        assert "Falta o endpoint do recurso." in msg
        assert "'azure_endpoint': 'https://<recurso>.openai.azure.com/'" in msg
        assert 'export AZURE_OPENAI_ENDPOINT="https://<recurso>.openai.azure.com/"' in msg
        assert "ERRO NO PROCESSAMENTO" not in msg
        assert _moldura_de_80(msg)

    def test_api_version_ausente_diz_o_que_passar(self):
        erro = _erro_ao_criar(api_key="k", azure_endpoint=_AZURE_OPENAI["azure_endpoint"])
        msg = get_friendly_error_message(erro, provider="azure_openai")
        assert "Falta a versão da API." in msg
        assert "'api_version': '<versão-da-api>'" in msg
        assert 'export OPENAI_API_VERSION="<versão-da-api>"' in msg
        assert "https://aka.ms/azure-openai-api-versions" in msg
        assert _moldura_de_80(msg)

    def test_parametros_recebidos_no_texto_nao_viram_erro_de_chave(self):
        # O ValidationError repete os parâmetros, e o api_key ali não decide a caixa.
        erro = _erro_ao_criar(api_key="k", api_version="v", azure_deployment="api_key")
        msg = get_friendly_error_message(erro, provider="azure_openai")
        assert "CONFIGURAÇÃO DO AZURE OPENAI INCOMPLETA" in msg

    def test_credencial_ausente_cobre_a_chave_e_o_entra_id(self):
        erro = _erro_ao_criar(**_AZURE_OPENAI)
        msg = get_friendly_error_message(erro, provider="azure_openai")
        assert "Credencial do Azure ausente ou não aceita" in msg
        assert "Missing credentials" in msg
        assert 'export AZURE_OPENAI_API_KEY="sua-chave-aqui"' in msg
        assert "model_kwargs['azure_ad_token_provider']" in msg
        assert _moldura_de_80(msg)

    def test_401_do_azure_openai_cobre_a_chave_e_o_entra_id(self):
        erro = _erro_da_chamada(
            "azure_openai", 401, _CORPO_401, azure_ad_token_provider=lambda: "t", **_AZURE_OPENAI
        )
        msg = get_friendly_error_message(erro, provider="azure_openai")
        assert "Provider: Azure OpenAI" in msg
        assert "invalid subscription key" in msg
        # A chave continua orientada.
        assert 'export AZURE_OPENAI_API_KEY="sua-chave-aqui"' in msg
        assert 'dataframeit(..., api_key="sua-chave-aqui")' in msg
        # E o Entra ID: o parâmetro, o escopo e o subdomínio do recurso.
        assert "model_kwargs['azure_ad_token_provider']" in msg
        assert _ESCOPO_AZURE_OPENAI in msg
        assert "subdomínio próprio" in msg
        assert _moldura_de_80(msg)

    @pytest.mark.parametrize(
        "base_url",
        [
            "https://meu-recurso.openai.azure.com/openai/v1/",
            "https://meu-recurso.services.ai.azure.com/openai/v1/",
        ],
    )
    def test_401_do_endpoint_v1_aponta_a_chave_e_o_token_em_api_key(self, base_url):
        erro = _erro_da_chamada("openai", 401, _CORPO_401, base_url=base_url, api_key="k")
        msg = get_friendly_error_message(erro, provider="openai")
        assert "Credencial do Azure ausente ou não aceita" in msg
        assert 'export OPENAI_API_KEY="sua-chave-aqui"' in msg
        assert "model_kwargs['api_key']" in msg
        assert _ESCOPO_V1 in msg
        assert "2. A credencial que não obtém o token pede login: az login," in msg
        assert "azure_ad_token_provider" not in msg
        assert "subdomínio" not in msg
        assert _moldura_de_80(msg)

    def test_401_da_openai_fica_na_caixa_da_chave(self):
        erro = _erro_da_chamada("openai", 401, _CORPO_401, api_key="k")
        msg = get_friendly_error_message(erro, provider="openai")
        assert "Chave de API inválida ou não configurada" in msg
        assert "Entra ID" not in msg

    def test_host_do_azure_so_muda_a_caixa_do_provider_openai(self):
        # O Claude no Foundry vai pelo provider anthropic, com a caixa dele.
        erro = _ErroHttp(401, host="x.services.ai.azure.com")
        msg = get_friendly_error_message(erro, provider="anthropic")
        assert "export ANTHROPIC_API_KEY" in msg
        assert "Entra ID" not in msg

    @pytest.mark.parametrize(
        ("provider", "model_kwargs"),
        [
            ("azure_openai", {**_AZURE_OPENAI, "api_key": "k"}),
            ("azure_ai", {**_AZURE_OPENAI, "api_key": "k"}),
            ("openai", {"base_url": "https://meu-recurso.openai.azure.com/openai/v1/"}),
        ],
    )
    def test_403_do_azure_aponta_o_papel_e_as_regras_de_rede(self, provider, model_kwargs):
        # O azure_ai é um ChatOpenAI e falha com o mesmo erro do SDK da OpenAI.
        modelo_provider = "azure_openai" if provider == "azure_ai" else provider
        erro = _erro_da_chamada(
            modelo_provider, 403, _CORPO_403, **{"api_key": "k", **model_kwargs}
        )
        msg = get_friendly_error_message(erro, provider=provider)
        assert "O Azure recusou o acesso ao recurso" in msg
        assert "Cognitive Services OpenAI User" in msg
        assert "cinco minutos" in msg
        assert "Virtual Network/Firewall rules" in msg
        assert "AuthenticationTypeDisabled" in msg
        assert "plano pago" not in msg
        assert _moldura_de_80(msg)

    def test_403_da_openai_fica_na_caixa_de_permissao_da_chave(self):
        erro = _erro_da_chamada("openai", 403, _CORPO_403, api_key="k")
        msg = get_friendly_error_message(erro, provider="openai")
        assert "Sua chave não tem acesso a este recurso" in msg
        assert _moldura_de_80(msg)

    @pytest.mark.parametrize(
        ("provider", "model_kwargs", "presente", "ausente"),
        [
            ("azure_openai", _AZURE_OPENAI, "model_kwargs['azure_deployment']", "base_url"),
            ("openai", {"base_url": _V1}, "A base_url não termina em /openai/v1/", "azure_dep"),
            ("azure_ai", _AZURE_OPENAI, "O model não é o nome do deployment", "base_url"),
        ],
    )
    def test_404_do_azure_aponta_o_deployment(self, provider, model_kwargs, presente, ausente):
        # O azure_ai é um ChatOpenAI e falha com o mesmo erro do SDK da OpenAI.
        modelo_provider = "azure_openai" if provider == "azure_ai" else provider
        erro = _erro_da_chamada(modelo_provider, 404, _CORPO_404, api_key="k", **model_kwargs)
        msg = get_friendly_error_message(erro, provider=provider)
        assert "DEPLOYMENT OU ROTA NÃO ENCONTRADOS NO AZURE" in msg
        assert "The API deployment for this resource" in msg
        assert presente in msg
        assert ausente not in msg
        assert "criado há poucos minutos" in msg
        assert _moldura_de_80(msg)

    def test_404_da_openai_fica_na_caixa_generica(self):
        erro = _erro_da_chamada("openai", 404, _CORPO_404, api_key="k")
        msg = get_friendly_error_message(erro, provider="openai")
        assert "ERRO NO PROCESSAMENTO" in msg

    @pytest.mark.parametrize(
        "erro",
        [
            ModuleNotFoundError("No module named 'azure.ai.projects'"),
            FileNotFoundError("cert.pem"),
        ],
    )
    def test_not_found_sem_status_404_nao_e_deployment_ausente(self, erro):
        msg = get_friendly_error_message(erro, provider="azure_ai")
        assert "DEPLOYMENT" not in msg
        assert "ERRO NO PROCESSAMENTO" in msg

    def test_outro_servico_em_azure_com_nao_e_endpoint_v1(self):
        # Endpoint do Azure Machine Learning compatível com a API da OpenAI.
        erro = _erro_da_chamada(
            "openai",
            401,
            _CORPO_401,
            base_url="https://ep.eastus.inference.ml.azure.com/v1",
            api_key="k",
        )
        msg = get_friendly_error_message(erro, provider="openai")
        assert "Chave de API inválida ou não configurada" in msg
        assert "Entra ID" not in msg

    def test_credencial_do_entra_id_sem_token_pede_login(self):
        # O azure-identity não é dependência: a classe tem o nome e o texto da dele.
        class CredentialUnavailableError(Exception):
            pass

        texto = "AzureCliCredential.get_token failed: Please run 'az login' to set up an account"

        def sem_token() -> str:
            raise CredentialUnavailableError(texto)

        modelo = _modelo_openai(
            "azure_openai", max_retries=0, azure_ad_token_provider=sem_token, **_AZURE_OPENAI
        )
        with pytest.raises(CredentialUnavailableError) as falha:
            modelo.invoke("oi")
        msg = get_friendly_error_message(falha.value, provider="azure_openai")
        assert "Credencial do Azure ausente ou não aceita" in msg
        assert "3. A credencial que não obtém o token pede login: az login," in msg
        assert "--tenant <id-do-tenant>" in msg
        assert _moldura_de_80(msg)

    @pytest.mark.parametrize("provider", ["openai", "anthropic"])
    def test_credencial_do_entra_id_fora_do_azure_mostra_o_texto(self, provider):
        # Sem o pedido, o erro não diz o provider: a caixa genérica mostra o login.
        class CredentialUnavailableError(Exception):
            pass

        erro = CredentialUnavailableError("Please run 'az login' to set up an account")
        msg = get_friendly_error_message(erro, provider=provider)
        assert "ERRO NO PROCESSAMENTO" in msg
        assert "az login" in msg

    def test_erro_da_busca_com_azure_fica_na_caixa_da_busca(self):
        from dataframeit.search import SearchToolError  # noqa: PLC0415

        erro = SearchToolError("exa", Exception("Error 403"), status_code=403)
        msg = get_friendly_error_message(erro, provider="azure_openai")
        assert "O Azure recusou" not in msg
        assert "Exa" in msg

    def test_erro_do_httpx_sem_pedido_nao_e_do_azure(self):
        # O `request` do erro do httpx levanta quando não há pedido.
        import httpx  # noqa: PLC0415

        msg = get_friendly_error_message(httpx.ConnectError("network down"), provider="openai")
        assert "ERRO DE CONEXÃO" in msg


class _ErroHttp(Exception):
    """Erro de SDK com status e, com host, o pedido HTTP, como os do SDK da Anthropic."""

    def __init__(self, status: int | None, texto: str = "", host: str | None = None) -> None:
        super().__init__(texto or f"Error code: {status}")
        self.status_code = status
        if host is not None:
            self.request = SimpleNamespace(url=SimpleNamespace(host=host))


@pytest.mark.parametrize(
    "provider", ["azure_ai", "um_provider_de_nome_comprido_demais_para_uma_linha_da_caixa"]
)
@pytest.mark.parametrize(
    "erro",
    [
        _ErroHttp(401),
        _ErroHttp(429),
        _ErroHttp(403),
        _ErroHttp(504),
        _ErroHttp(None, "ConnectionError: network down"),
    ],
    ids=["autenticacao", "rate-limit", "permissao", "timeout", "conexao"],
)
def test_caixa_com_o_nome_do_provider_tem_80_colunas(erro, provider):
    msg = get_friendly_error_message(erro, provider=provider)
    assert _moldura_de_80(msg)
    # O nome comprido quebra a linha, mas aparece inteiro.
    nome = _infer_provider_info(provider)["name"]
    assert nome.split()[0] in msg
