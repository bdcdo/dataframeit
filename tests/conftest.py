"""Configuração comum da suíte."""

import signal
from collections.abc import Callable

import pytest

from dataframeit.llm import _failed_call_usage, _FailedCallUsage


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
    ):
        monkeypatch.delenv(nome, raising=False)


@pytest.fixture
def registro_da_falha() -> Callable[[BaseException], _FailedCallUsage]:
    """Lê, sem limpar, o registro que o backend gravou para a exceção da linha que falhou."""

    def ler(erro: BaseException) -> _FailedCallUsage:
        registro = getattr(_failed_call_usage, "value", None)
        assert registro is not None, "a falha não deixou registro"
        assert registro.error is erro, "o registro é de outra exceção"
        return registro

    return ler
