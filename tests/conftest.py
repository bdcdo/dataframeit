"""Configuração comum da suíte."""

import gc
import importlib
import signal
import sys
from collections.abc import Callable, Generator
from types import SimpleNamespace
from typing import Any

import pytest

from dataframeit.errors import retry_with_backoff
from dataframeit.llm import LLMConfig, _FailedCallUsage, _take_failed_usage, chat_model


def pytest_configure() -> None:
    """Devolve ao SIGINT o handler padrão do Python quando o processo o ignora.

    O forkserver do mutmut ignora o SIGINT, e os processos em que ele roda os
    testes herdam isso. Sem o handler padrão, o Ctrl-C simulado dos testes de
    interrupção não vira `KeyboardInterrupt`: o teste sequencial falha antes de
    começar, e o paralelo espera para sempre a interrupção que não chega. O
    mutante sairia morto ou em timeout por causa do ambiente, e não do código.
    """
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)


def pytest_collection_finish() -> None:
    """Tira do coletor de lixo o que a coleta deixou na memória, vivo até o fim da sessão.

    Os itens dos testes e os módulos importados na coleta somam centenas de
    milhares de objetos, que cada coleta completa percorreria de novo. O
    `gc.freeze` só alcança o que existe antes do primeiro teste: o que os testes
    criam segue sendo coletado.
    """
    gc.collect()
    gc.freeze()


@pytest.fixture(autouse=True)
def _sem_validacao_de_dependencias(monkeypatch: pytest.MonkeyPatch) -> None:
    """Desliga o preflight de dependências em `core.dataframeit`.

    Os testes que exercitam a validação chamam `dataframeit.errors.validate_*`
    direto; os que conferem a chamada pelo core (`test_codex_core`,
    `test_default_provider`) instalam o próprio mock sobre este.
    """
    monkeypatch.setattr("dataframeit.core.validate_provider_dependencies", lambda _provider: None)
    monkeypatch.setattr(
        "dataframeit.core.validate_search_dependencies", lambda _search_provider="tavily": None
    )


@pytest.fixture
def sem_ambiente_do_azure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nada do ambiente decide o endpoint, a versão ou a credencial do Azure."""
    for nome in (
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_AD_TOKEN",
        "AZURE_OPENAI_ENDPOINT",
        "OPENAI_API_VERSION",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
    ):
        monkeypatch.delenv(nome, raising=False)


@pytest.fixture
def registro_da_falha() -> Callable[[BaseException], _FailedCallUsage]:
    """Lê e limpa o registro que o backend gravou para a exceção da linha que falhou."""

    def ler(erro: BaseException) -> _FailedCallUsage:
        registro = _take_failed_usage(erro)
        assert registro is not None, "a falha não deixou registro desta exceção"
        return registro

    return ler


def resposta_429(http, request):
    """O 429 com o corpo de erro que os SDKs da OpenAI, da Anthropic e do Groq leem."""
    return http.Response(
        429,
        headers={"retry-after-ms": "1", "content-type": "application/json"},
        json={"error": {"message": "slow down", "type": "rate_limit_error", "code": 429}},
        request=request,
    )


@pytest.fixture
def pedidos_http(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Conta os pedidos que chegam ao transporte do httpx e do httpx2, sem rede e sem esperas.

    O ``HTTPTransport.handle_request`` fica abaixo do laço de tentativas dos
    SDKs (os da OpenAI e da Anthropic usam o httpx2): cada pedido contado é
    uma chamada do SDK. A resposta sai de ``falha``, ``resposta_429`` por
    padrão, e ``feitos`` também recebe as chamadas que os testes contam em
    outras camadas.
    """
    estado = SimpleNamespace(feitos=[], falha=resposta_429)
    for nome in ("httpx", "httpx2"):
        try:
            http = importlib.import_module(nome)
        except ImportError:
            continue

        def handle_request(self, request, http=http):
            estado.feitos.append(request.url)
            return estado.falha(http, request)

        monkeypatch.setattr(http.HTTPTransport, "handle_request", handle_request)
    # As esperas do laço do SDK, quando ele repete, não alongam o teste.
    monkeypatch.setattr("time.sleep", lambda _segundos: None)
    return estado


@pytest.fixture
def primeira_espera(monkeypatch: pytest.MonkeyPatch) -> Callable[[BaseException], float]:
    """A espera de ``retry_with_backoff`` antes da segunda tentativa, quando a primeira levanta o erro.

    O backoff da primeira espera é 1 s, e o teto (``max_delay``), 20 s. O
    ``time.sleep`` é trocado na medição, depois das demais fixtures, como
    ``pedidos_http``, que também o trocam.
    """

    def medir(erro: BaseException) -> float:
        esperas: list[float] = []
        monkeypatch.setattr("dataframeit.errors.time.sleep", esperas.append)
        monkeypatch.setattr("dataframeit.errors.random.uniform", lambda *_: 0)

        def falha() -> dict[str, Any]:
            raise erro

        with pytest.warns(UserWarning, match="Tentativa 1/2"), pytest.raises(type(erro)):
            retry_with_backoff(falha, max_retries=2, base_delay=1.0, max_delay=20.0)
        (espera,) = esperas
        return espera

    return medir


@pytest.fixture
def corpo_429_do_google() -> Callable[..., dict[str, Any]]:
    """O corpo JSON do 429 do Gemini e do Vertex AI, com os detalhes do erro.

    ``retry_info`` monta o detalhe ``google.rpc.RetryInfo``; os demais
    detalhes vão como vierem.
    """

    def corpo(*detalhes: object, retry_info: object = None) -> dict[str, Any]:
        if retry_info is not None:
            retry = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_info}
            detalhes = (*detalhes, retry)
        return {
            "error": {
                "code": 429,
                "message": "Resource exhausted. Please try again later.",
                "status": "RESOURCE_EXHAUSTED",
                "details": list(detalhes),
            }
        }

    return corpo


@pytest.fixture
def sem_ambiente_do_google(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Nada do ambiente decide a chave, o projeto, a região ou o backend do google-genai."""
    for nome in (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "GOOGLE_GENAI_USE_VERTEXAI",
    ):
        monkeypatch.delenv(nome, raising=False)
    return monkeypatch


@pytest.fixture
def erro_do_google(
    pedidos_http: SimpleNamespace, sem_ambiente_do_google: pytest.MonkeyPatch
) -> Callable[..., BaseException]:
    """A exceção que o ChatGoogleGenerativeAI levanta quando a API responde ``resposta``.

    ``resposta`` faz o papel de ``pedidos_http.falha``. No ``google_vertexai``,
    o modelo vai com projeto e credenciais do Google Cloud com token, que o
    google-genai usa sem renovar.
    """
    pytest.importorskip("langchain_google_genai")
    from google.oauth2.credentials import Credentials  # noqa: PLC0415

    def levantada(resposta: Callable[..., Any], provider: str = "google_genai") -> BaseException:
        pedidos_http.falha = resposta
        vertex = provider == "google_vertexai"
        token = Credentials(token="token-falso")  # noqa: S106 (sem rede)
        config = LLMConfig(
            model="gemini-3.8-flash",
            provider=provider,
            api_key=None if vertex else "chave-falsa",
            max_retries=1,
            base_delay=0.0,
            max_delay=0.0,
            rate_limit_delay=0.0,
            model_kwargs={"project": "projeto", "credentials": token} if vertex else {},
        )
        with pytest.raises(Exception) as falha:  # noqa: PT011 (a classe muda com a versão da integração)
            chat_model(config).invoke("oi")
        return falha.value

    return levantada


def _sigint_com_restart(reinicia: bool) -> Generator[None, None, None]:
    """Liga ou desliga o SA_RESTART do SIGINT durante o teste.

    Na volta, o SA_RESTART fica como o processo o tinha: ligado com o polars
    importado, que instala um handler com ele, e desligado sem o polars.
    """
    com_polars = "polars" in sys.modules
    signal.siginterrupt(signal.SIGINT, not reinicia)
    yield
    signal.siginterrupt(signal.SIGINT, not com_polars)


@pytest.fixture
def sigint_reinicia_a_espera():
    """Põe SA_RESTART no SIGINT, como o handler que o polars instala ao ser importado.

    Com SA_RESTART, o kernel reinicia a espera sem prazo de um lock quando o
    SIGINT chega, e o thread principal só levanta o `KeyboardInterrupt` quando a
    espera termina. Sem isso, o SIGINT interromperia também a espera sem prazo,
    e o teste não a distinguiria da espera em fatias.
    """
    yield from _sigint_com_restart(reinicia=True)


@pytest.fixture
def sigint_interrompe_a_espera():
    """Tira o SA_RESTART do SIGINT, como fica o processo sem o polars importado.

    Sem SA_RESTART, o SIGINT interrompe também a espera sem prazo do
    `Thread.start()` pelo início da thread nova, e o `KeyboardInterrupt` sai de
    dentro dele.
    """
    yield from _sigint_com_restart(reinicia=False)
