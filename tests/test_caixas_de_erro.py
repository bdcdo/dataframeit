"""Moldura de 80 colunas de todas as caixas de errors.py, e a caixa do 403 por provider.

A varredura percorre cada provider de _PROVIDER_OVERRIDES, provedores
desconhecidos de nome comprido ou com quebra de linha, cada categoria de erro e
mensagens com CJK, acento decomposto e 500 caracteres: toda linha de toda caixa
tem 80 colunas exibidas no terminal.
"""

import unicodedata

import pytest
from auxiliares_de_caixa import ErroHttp, assert_moldura_de_80, largura_exibida
from pydantic import BaseModel, ValidationError, model_validator

from dataframeit import errors
from dataframeit.errors import (
    ProviderError,
    ProviderOverloadedError,
    ProviderTransientError,
    ProviderUsageLimitError,
    _get_missing_package_message,
    _get_missing_search_api_key_message,
    get_friendly_error_message,
    validate_provider_dependencies,
)
from dataframeit.search import SearchToolError, get_provider

_NOME_COMPRIDO = "um_provider_de_nome_comprido_demais_para_caber_numa_linha_da_caixa_de_erro"

PROVIDERS = [
    *errors._PROVIDER_OVERRIDES,
    "openai",
    "google_genai",
    None,
    _NOME_COMPRIDO,
    "provedor_com\nquebra\tde_linha",
]

MENSAGENS = {
    "cjk": "接続がタイムアウトしました。" * 40,
    "acento": unicodedata.normalize("NFD", "a operação não foi concluída, tente outra vez " * 12),
    "500-caracteres": "x" * 500,
}


def _texto(caixa):
    """O texto da caixa numa linha só, sem a moldura."""
    return " ".join(linha.strip("║ ") for linha in caixa.splitlines())


def _erros(mensagem):
    """Um erro de cada categoria das caixas, com a mensagem dada."""
    status = [ErroHttp(codigo, mensagem) for codigo in (401, 403, 404, 429, 504)]
    azure = [ErroHttp(codigo, mensagem, "r.openai.azure.com") for codigo in (401, 403, 404)]
    return [
        *status,
        *azure,
        ConnectionError(f"ConnectionError: {mensagem}"),
        RuntimeError(mensagem),
        Exception(f"api_key {mensagem}"),
        Exception(f"tavily invalid {mensagem}"),
        Exception(f"exa unauthorized {mensagem}"),
        *(ProviderError(mensagem, status_code=codigo) for codigo in (None, 401, 403)),
        ProviderTransientError(mensagem, status_code=504),
        ProviderOverloadedError(mensagem),
        ProviderUsageLimitError(mensagem),
        *(
            SearchToolError(servico, Exception(mensagem), status_code=codigo)
            for servico in ("tavily", "exa")
            for codigo in (401, 403, 429, 500)
        ),
    ]


@pytest.mark.parametrize("mensagem", MENSAGENS.values(), ids=MENSAGENS.keys())
@pytest.mark.parametrize("provider", PROVIDERS)
def test_toda_caixa_de_erro_tem_80_colunas(provider, mensagem):
    for erro in _erros(mensagem):
        assert_moldura_de_80(get_friendly_error_message(erro, provider))


@pytest.mark.parametrize("provider", PROVIDERS)
def test_caixa_de_pacote_ausente_tem_80_colunas(provider):
    dados = errors._infer_provider_info(provider)
    pacote = dados["package"] or "pacote_" + "x" * 80
    install = dados["install"] or "pacote-" + "x" * 80

    for alternativa in (None, "dataframeit[all]"):
        assert_moldura_de_80(
            _get_missing_package_message(pacote, install, dados["name"], alternativa)
        )


@pytest.mark.parametrize("servico", ["tavily", "exa"])
def test_caixa_de_chave_de_busca_ausente_tem_80_colunas(servico):
    caixa = _get_missing_search_api_key_message(get_provider(servico))

    assert_moldura_de_80(caixa)
    assert f'export {get_provider(servico).env_var}="sua-chave-aqui"' in caixa


def test_nome_que_nao_cabe_quebra_e_aparece_inteiro():
    caixa = get_friendly_error_message(ErroHttp(504, "lento"), _NOME_COMPRIDO)
    nome = errors._infer_provider_info(_NOME_COMPRIDO)["name"]

    assert nome in _texto(caixa)


# =============================================================================
# 403 dos providers que decidem o acesso pela IAM da nuvem
# =============================================================================

_NEGADO_NA_AWS = (
    "An error occurred (AccessDeniedException) when calling the Converse operation: "
    "User: arn:aws:iam::1:user/x is not authorized to perform: bedrock:InvokeModel"
)
_NEGADO_NO_GOOGLE = "403 Permission 'aiplatform.endpoints.predict' denied on resource"


@pytest.mark.parametrize(
    "provider", ["bedrock", "bedrock_converse", "anthropic_bedrock", "bedrock_mantle_anthropic"]
)
def test_403_do_bedrock_aponta_a_iam_e_a_liberacao_do_modelo(provider):
    caixa = get_friendly_error_message(ErroHttp(403, _NEGADO_NA_AWS), provider)

    assert "A AWS recusou o acesso ao modelo" in caixa
    assert "AccessDeniedException" in caixa
    assert "política IAM" in caixa
    assert "aws-marketplace:Subscribe" in caixa
    # O endpoint bedrock-mantle dispensa o formulário de primeiro uso.
    assert ("First Time Use" in caixa) is (provider != "bedrock_mantle_anthropic")
    assert "plano pago" not in caixa
    assert "conta gratuita" not in caixa
    assert_moldura_de_80(caixa)


@pytest.mark.parametrize(
    "texto",
    [
        (
            "An error occurred (ExpiredTokenException) when calling the Converse operation: "
            "The security token included in the request is expired"
        ),
        "The request signature we calculated does not match the signature you provided.",
    ],
)
@pytest.mark.parametrize("provider", ["bedrock_converse", "anthropic_bedrock"])
def test_403_de_credencial_da_aws_aponta_as_credenciais(provider, texto):
    """O token vencido e a chave secreta errada vêm como 403, mas não são da IAM."""
    caixa = get_friendly_error_message(ErroHttp(403, texto), provider)

    assert "Credenciais não configuradas" in caixa
    assert "aws configure" in caixa
    assert "política IAM" not in caixa
    assert_moldura_de_80(caixa)


@pytest.mark.parametrize("provider", ["google_vertexai", "google_anthropic_vertex"])
def test_403_do_vertex_ai_aponta_o_papel_e_a_api(provider):
    caixa = get_friendly_error_message(ErroHttp(403, _NEGADO_NO_GOOGLE), provider)

    assert "O Google Cloud recusou o acesso ao modelo" in caixa
    assert "aiplatform.endpoints.predict" in caixa
    assert "roles/aiplatform.user" in caixa
    assert "Vertex AI API" in caixa
    assert "plano pago" not in caixa
    assert "conta gratuita" not in caixa
    assert ("Model Garden" in caixa) is (provider == "google_anthropic_vertex")
    assert_moldura_de_80(caixa)


def test_403_do_gemini_no_vertex_ai_aponta_o_papel_e_a_api(erro_do_google):
    """O 403 que o ChatGoogleGenerativeAI levanta no Vertex AI, com o corpo do Google."""

    def negado(http, request):
        corpo = {
            "error": {"code": 403, "message": _NEGADO_NO_GOOGLE, "status": "PERMISSION_DENIED"}
        }
        return http.Response(403, json=corpo, request=request)

    erro = erro_do_google(negado, provider="google_vertexai")

    caixa = get_friendly_error_message(erro, "google_vertexai")

    assert "O Google Cloud recusou o acesso ao modelo" in caixa
    assert "roles/aiplatform.user" in caixa
    assert_moldura_de_80(caixa)


@pytest.mark.parametrize("instalada", ["2.1.12", "3.2.0"])
def test_vertex_ai_recusa_o_langchain_google_genai_anterior_ao_4(instalada, monkeypatch):
    """Antes do 4.0, o ChatGoogleGenerativeAI não tem `vertexai` e chamaria a API do Gemini."""
    pytest.importorskip("langchain_google_genai")
    versao_real = errors.importlib.metadata.version
    monkeypatch.setattr(
        errors.importlib.metadata,
        "version",
        lambda nome: instalada if nome == "langchain-google-genai" else versao_real(nome),
    )

    with pytest.raises(ImportError) as falha:
        validate_provider_dependencies("google_vertexai")

    caixa = str(falha.value)
    assert "BIBLIOTECA DESATUALIZADA" in caixa
    assert f"a versão instalada é a {instalada}" in caixa
    assert 'pip install -U "langchain-google-genai>=4.0"' in caixa
    assert_moldura_de_80(caixa)


def test_vertex_ai_aceita_o_langchain_google_genai_4():
    pytest.importorskip("langchain_google_genai")

    validate_provider_dependencies("google_vertexai")


def test_403_pelo_texto_tambem_usa_a_caixa_do_provider():
    caixa = get_friendly_error_message(Exception("PermissionDenied: 403"), "google_vertexai")

    assert "O Google Cloud recusou o acesso ao modelo" in caixa


# =============================================================================
# 403 dos backends que se autenticam pelo login local do CLI
# =============================================================================


@pytest.mark.parametrize(
    ("provider", "titulo", "trechos"),
    [
        (
            "claude_code",
            "A Anthropic recusou o acesso ao Claude Code",
            ["claude.ai/settings", "papel Claude Code ou Developer", "/login"],
        ),
        (
            "codex",
            "A OpenAI recusou o acesso ao Codex",
            ["workspace", "usar o Codex localmente", errors.CODEX_FILE_AUTH_LOGIN_COMMAND],
        ),
        (
            "antigravity",
            "O Google recusou o acesso ao Antigravity",
            ["Gemini Enterprise", "agy login", "Google AI Studio"],
        ),
    ],
)
def test_403_do_cli_aponta_a_conta_e_nao_a_chave(provider, titulo, trechos):
    """O backend converte o 403 em ProviderError com status_code, cuja mensagem é do CLI."""
    caixa = get_friendly_error_message(
        ProviderError("API Error: 403 Request not allowed", status_code=403), provider
    )

    assert f"ERRO DE PERMISSÃO - {titulo}" in caixa
    assert "Request not allowed" in _texto(caixa)
    for trecho in trechos:
        assert trecho in _texto(caixa)
    assert "Sua chave não tem acesso" not in caixa
    assert "Gere uma nova chave" not in caixa
    assert_moldura_de_80(caixa)


def test_403_de_provider_por_chave_continua_na_caixa_da_chave():
    caixa = get_friendly_error_message(ErroHttp(403, "forbidden"), "anthropic")

    assert "Sua chave não tem acesso a este recurso" in caixa
    assert "Sua chave de API do Anthropic Claude não tem permissão" in caixa


# =============================================================================
# ValidationError: os parâmetros recebidos não decidem a caixa
# =============================================================================


class _ModeloQueRecusa(BaseModel):
    api_key: str
    endpoint: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _exige_o_endpoint(cls, dados):
        if not dados.get("endpoint"):
            msg = "Must provide the `endpoint` argument"
            raise ValueError(msg)
        return dados


class _ModeloSemChave(BaseModel):
    api_key: str | None = None

    @model_validator(mode="after")
    def _exige_a_chave(self):
        if self.api_key is None:
            msg = "API key required. Provide api_key parameter"
            raise ValueError(msg)
        return self


def _validation_error(modelo, **dados):
    with pytest.raises(ValidationError) as falha:
        modelo(**dados)
    return falha.value


def test_api_key_repetido_nos_parametros_nao_vira_erro_de_chave():
    erro = _validation_error(_ModeloQueRecusa, api_key="k")
    assert "'api_key'" in str(erro)

    caixa = get_friendly_error_message(erro, "openai")

    assert "ERRO NO PROCESSAMENTO" in caixa
    assert "Must provide the `endpoint` argument" in _texto(caixa)


@pytest.mark.parametrize("provider", ["openai", "google_genai"])
def test_caixa_do_validation_error_nao_mostra_os_parametros_recebidos(provider):
    """O input_value do ValidationError repete o api_key passado ao modelo."""
    erro = _validation_error(_ModeloQueRecusa, api_key="sk-segredo-123")
    assert "sk-segredo-123" in str(erro)

    caixa = _texto(get_friendly_error_message(erro, provider))

    assert "sk-segredo-123" not in caixa
    assert "input_value" not in caixa
    assert "_ModeloQueRecusa: Value error, Must provide the `endpoint` argument" in caixa


def test_regra_do_validation_error_que_pede_a_chave_vira_erro_de_chave():
    caixa = get_friendly_error_message(_validation_error(_ModeloSemChave), "google_genai")

    assert "Chave de API inválida ou não configurada" in caixa
    assert 'export GOOGLE_API_KEY="sua-chave-aqui"' in caixa


def test_linhas_fixas_do_403_cabem_sem_quebra():
    """A linha fixa que passasse de 76 colunas seria quebrada e, na quarta linha, cortada."""
    permissoes = [errors._AZURE_PERMISSION]
    for dados in errors._PROVIDER_OVERRIDES.values():
        permissao = dados.get("permission")
        if isinstance(permissao, errors._Permission):
            permissoes.append(permissao)

    assert len(permissoes) == 10
    for permissao in permissoes:
        for linha in (permissao.title, *permissao.causes, *permissao.fixes):
            assert largura_exibida(linha) <= 76, linha
