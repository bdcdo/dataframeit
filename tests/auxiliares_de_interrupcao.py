"""Ctrl-C injetado em cada passo em Python de uma espera, para achar lock deixado preso.

O `KeyboardInterrupt` sai do passo em Python em que o interpretador o levanta. Se
esse passo já tomou um lock que o worker precisa para gravar o resultado e ainda
não o soltou, o worker trava, e a saída que espera por ele também. O SIGINT de
verdade cai num passo qualquer; aqui o `sys.settrace` levanta o
`KeyboardInterrupt` no k-ésimo passo da espera, para cada k, e o teste vê todos.
"""

from __future__ import annotations

import sys
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import CodeType, FrameType


def _dentro_da_espera(frame: FrameType, chamador: CodeType) -> bool:
    """O frame roda dentro da função `wait` chamada direto por `chamador`."""
    filho = frame
    while filho.f_back is not None and filho.f_back.f_code is not chamador:
        filho = filho.f_back
    return filho.f_back is not None and filho.f_code.co_name == "wait"


def _ctrl_c_no_passo(
    executa: Callable[[threading.Event], object],
    chamador: CodeType,
    passo: int,
    prazo: float,
) -> tuple[bool, list[BaseException], list[str]]:
    """Roda `executa` num thread, com o Ctrl-C no `passo`-ésimo passo da espera.

    `executa` recebe o evento que libera a chamada lenta, acionado junto com o
    Ctrl-C. Devolve se o Ctrl-C saiu, as exceções que saíram de `executa` e os
    threads, o de `executa` e os que ele abriu, que não terminaram em `prazo`
    segundos depois dele.
    """
    liberar = threading.Event()
    passos = 0
    disparou = False

    def rastreia(frame: FrameType, evento: str, _arg: Any) -> Any:
        nonlocal passos, disparou
        if evento == "call":
            return rastreia if _dentro_da_espera(frame, chamador) else None
        passos += 1
        if passos == passo:
            disparou = True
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
    thread = threading.Thread(target=alvo, daemon=True)
    thread.start()
    thread.join(prazo)
    liberar.set()
    # O monitor do tqdm vive além da execução que o abriu; `join` recusa a
    # thread que ainda não marcou o início.
    novos = [
        t for t in set(threading.enumerate()) - antes if t.name != "tqdm_monitor" and t.is_alive()
    ]
    for novo in novos:
        novo.join(prazo)
    return disparou, excecoes, sorted(t.name for t in novos if t.is_alive())


def ctrl_c_em_cada_passo_da_espera(
    executa: Callable[[threading.Event], object],
    chamador: CodeType,
    passos: int = 40,
    prazo: float = 3.0,
) -> None:
    """Para cada passo da espera, o Ctrl-C sai de `executa` e nenhum thread fica preso."""
    for passo in range(1, passos + 1):
        disparou, excecoes, presos = _ctrl_c_no_passo(executa, chamador, passo, prazo)
        assert disparou, f"a espera não chegou ao passo {passo}"
        assert presos == [], f"Ctrl-C no passo {passo} deixou presos os threads {presos}"
        assert [type(e) for e in excecoes] == [KeyboardInterrupt], (passo, excecoes)
