"""Ctrl-C simulado nos testes de interrupção.

`ctrl_c` e `ctrl_c_depois` mandam o SIGINT ao thread principal, como o terminal.
`ctrl_c_em_cada_passo_da_espera` injeta o Ctrl-C em cada passo em Python de uma
espera, para achar lock deixado preso. O `KeyboardInterrupt` sai do passo em Python em que o interpretador o levanta. Se
esse passo já tomou um lock que o worker precisa para gravar o resultado e ainda
não o soltou, o worker trava, e a saída que espera por ele também. O SIGINT de
verdade cai num passo qualquer; aqui o `sys.settrace` levanta o
`KeyboardInterrupt` no k-ésimo passo da espera, para cada k, e o teste vê todos.
"""

from __future__ import annotations

import signal
import sys
import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from types import CodeType, FrameType

requer_pthread_kill = pytest.mark.skipif(
    not hasattr(signal, "pthread_kill"), reason="Ctrl-C simulado com signal.pthread_kill"
)


def ctrl_c() -> None:
    """Manda SIGINT ao thread principal, como o Ctrl-C do terminal.

    No modo sequencial a chamada roda no thread principal, e o
    `KeyboardInterrupt` sai do próprio `pthread_kill`, antes de a chamada
    terminar. No paralelo, ele chega ao thread principal enquanto este espera as
    linhas, e a chamada do worker termina e é paga.
    """
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    principal = threading.main_thread().ident
    assert principal is not None
    signal.pthread_kill(principal, signal.SIGINT)


@contextmanager
def ctrl_c_depois(gatilho: threading.Event, *folgas: float) -> Generator[None, None, None]:
    """Manda um Ctrl-C a cada folga, contada desde `gatilho`, enquanto o bloco roda.

    Na saída do bloco, o Ctrl-C que falta é cancelado e o envio em curso é
    esperado: o `KeyboardInterrupt` cai dentro do teste, nunca num teste adiante.
    """
    saiu = threading.Event()
    trava = threading.Lock()

    def envia() -> None:
        while not gatilho.wait(0.05):
            if saiu.is_set():
                return
        inicio = time.monotonic()
        for folga in folgas:
            if saiu.wait(max(0.0, inicio + folga - time.monotonic())):
                return
            with trava:
                if saiu.is_set():
                    return
                ctrl_c()

    remetente = threading.Thread(target=envia, daemon=True)
    remetente.start()
    try:
        yield
    finally:
        # `saiu` vem antes da trava: um KeyboardInterrupt que chegue enquanto o
        # thread principal espera a trava já não deixa outro envio para depois.
        saiu.set()
        with trava:
            pass
        remetente.join()


def _dentro_da_espera(frame: FrameType, chamador: CodeType) -> bool:
    """O frame roda dentro da função `wait` chamada direto por `chamador`."""
    filho = frame
    while filho.f_back is not None and filho.f_back.f_code is not chamador:
        filho = filho.f_back
    return filho.f_back is not None and filho.f_code.co_name == "wait"


def _ctrl_c_no_passo(
    executa: Callable[[threading.Event], object], chamador: CodeType, passo: int, prazo: float
) -> None:
    """Com o Ctrl-C no `passo`-ésimo passo da espera, ele sai de `executa` sem prender thread."""
    liberar = threading.Event()
    contados = 0

    def rastreia(frame: FrameType, evento: str, _arg: Any) -> Any:
        nonlocal contados
        if evento == "call":
            return rastreia if _dentro_da_espera(frame, chamador) else None
        contados += 1
        if contados == passo:
            liberar.set()
            raise KeyboardInterrupt
        return rastreia

    excecoes: list[BaseException] = []

    def alvo() -> None:
        # O rastreador do coverage volta no fim, para o resto do thread.
        anterior = sys.gettrace()
        sys.settrace(rastreia)
        try:
            executa(liberar)
        except BaseException as e:  # noqa: BLE001 (o teste confere o que saiu)
            excecoes.append(e)
        finally:
            sys.settrace(anterior)

    antes = set(threading.enumerate())
    thread = threading.Thread(target=alvo)
    thread.start()
    thread.join(prazo)
    assert liberar.is_set(), f"a espera não chegou ao passo {passo}"
    # `join` recusa a thread que ainda não marcou o início.
    novos = [t for t in set(threading.enumerate()) - antes if not t.daemon and t.is_alive()]
    for novo in novos:
        novo.join(prazo)
    presos = sorted(t.name for t in novos if t.is_alive())
    assert presos == [], f"Ctrl-C no passo {passo} deixou presos os threads {presos}"
    assert [type(e) for e in excecoes] == [KeyboardInterrupt], (passo, excecoes)


def ctrl_c_em_cada_passo_da_espera(
    executa: Callable[[threading.Event], object],
    chamador: CodeType,
    passos: int = 15,
    prazo: float = 3.0,
) -> None:
    """Para cada passo da espera, o Ctrl-C sai de `executa` e nenhum thread fica preso.

    `executa` roda num thread próprio e recebe o evento que libera a chamada
    lenta, acionado junto com o Ctrl-C. Os threads que ele abre herdam dele o
    `daemon=False`; só os não daemon seguram a saída do interpretador, e o
    monitor do tqdm, daemon, vive além da execução que o abriu.
    """
    for passo in range(1, passos + 1):
        _ctrl_c_no_passo(executa, chamador, passo, prazo)
