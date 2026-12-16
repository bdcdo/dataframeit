"""Configuração comum da suíte."""

import importlib
import signal
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from dataframeit.errors import retry_with_backoff
from dataframeit.llm import _FailedCallUsage, _take_failed_usage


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
            detalhes = (*detalhes, {"@type": RETRY_INFO, "retryDelay": retry_info})
        return {
            "error": {
                "code": 429,
                "message": "Resource exhausted. Please try again later.",
                "status": "RESOURCE_EXHAUSTED",
                "details": list(detalhes),
            }
        }

    return corpo


RETRY_INFO = "type.googleapis.com/google.rpc.RetryInfo"
