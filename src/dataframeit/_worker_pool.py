"""Pool de threads que o thread principal alimenta e espera em fatias, para o Ctrl-C sair na hora."""

from __future__ import annotations

import queue
import threading
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, Self, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

# Prazo de cada espera do thread principal pelo trabalho de outro thread; ver o
# wait_rows de core._process_rows_parallel.
_WAIT_SLICE_SECONDS = 0.1

_T = TypeVar("_T")


class _WorkerPool:
    """Threads de trabalho que o thread principal alimenta e espera sem tomar lock delas.

    As `workers` threads abrem de uma vez em `start`, antes de qualquer tarefa.
    As tarefas entram numa `queue.SimpleQueue` e saem, terminadas, por outra:
    `submit` e `wait` são o `put` e o `get` com prazo dessas filas, feitos
    inteiros em C. O futuro de cada tarefa é dela, e o worker não o toca mais
    depois de pô-lo na fila de saída; o thread principal só o lê depois. Assim
    o Ctrl-C que sai de qualquer passo do thread principal não deixa tomado um
    lock de que o worker ainda precise, e o despacho não abre thread: o
    `Thread.start`, cuja espera em Python tem esse risco, fica só em `start`.

    `close` cancela as tarefas que ainda não começaram, e nenhuma thread começa
    outra depois dele. O fechamento é a primeira atribuição dele, que um Ctrl-C
    não deixa pela metade; as sentinelas que vêm depois só acordam as threads
    ociosas na hora. Sem elas, a thread ociosa relê o fechamento a cada fatia
    de espera pela fila. Ela sai também quando o thread principal
    termina, na saída do interpretador, depois de rodar o que ainda estiver na
    fila, como as threads do `concurrent.futures`; assim o pool que um Ctrl-C
    impediu de fechar não segura a saída. `join` espera as threads em fatias de
    `_WAIT_SLICE_SECONDS`, com prazo em cada espera, para que um segundo Ctrl-C
    a corte. A espera é pelas threads, e não pelos futuros: a tarefa que uma
    thread já começou termina antes de `join` voltar, ainda que o Ctrl-C
    tenha saído do `submit` antes de o chamador guardar o futuro dela,
    e o mesmo vale para o que a tarefa chama depois de pronta, como o
    `on_row_done`. `is_alive` deixa de fora a thread que ainda não marcou o
    início, que `join` recusaria: ela começa depois de `close` e sai sem rodar
    tarefa. A lista se refaz a cada fatia e pega também essa thread, se ela
    começar durante a espera.
    """

    def __init__(self, workers: int, name: str) -> None:
        self._workers = workers
        self._name = name
        self._tasks: queue.SimpleQueue[
            tuple[Future[Any], Callable[..., Any], tuple[Any, ...]] | None
        ] = queue.SimpleQueue()
        self._done: queue.SimpleQueue[Future[Any]] = queue.SimpleQueue()
        self._threads: list[threading.Thread] = []
        self._closed = False

    def start(self) -> None:
        """Abre as threads; a que já abriu entra na lista que `join` percorre."""
        for number in range(self._workers):
            thread = threading.Thread(
                target=self._work, name=f"{self._name}_{number}", daemon=False
            )
            self._threads.append(thread)
            thread.start()

    def _work(self) -> None:
        while True:
            try:
                task = self._tasks.get(timeout=_WAIT_SLICE_SECONDS)
            except queue.Empty:
                if self._closed or not threading.main_thread().is_alive():
                    return
                continue
            if task is None or self._closed:
                return
            outcome, fn, args = task
            try:
                outcome.set_result(fn(*args))
            except BaseException as e:  # noqa: BLE001 (vai ao futuro, como no executor)
                outcome.set_exception(e)
            self._done.put(outcome)

    def submit(self, fn: Callable[..., Any], *args: Any) -> Future[Any]:
        """Agenda `fn(*args)` e devolve o futuro que `wait` entrega quando ela termina."""
        outcome: Future[Any] = Future()
        self._tasks.put((outcome, fn, args))
        return outcome

    def wait(self, timeout: float) -> Future[Any] | None:
        """Devolve a próxima tarefa terminada, ou None se nenhuma terminar em `timeout` s."""
        try:
            return self._done.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        """Cancela as tarefas que não começaram e manda cada thread sair, sem esperá-las."""
        self._closed = True
        for _thread in self._threads:
            self._tasks.put(None)

    def join(self) -> None:
        """Espera, em fatias, as threads que começaram."""
        while alive := [thread for thread in self._threads if thread.is_alive()]:
            alive[0].join(_WAIT_SLICE_SECONDS)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        """Na saída, com ou sem exceção, fecha o pool e espera as threads dele."""
        self.close()
        self.join()


def _wait_in_slices(name: str, fn: Callable[..., _T], *args: Any) -> _T:
    """Roda `fn(*args)` num thread próprio, chamado `name`, e espera o resultado (`_wait_for`).

    O pool fecha sem esperar o thread: o `KeyboardInterrupt` sai para o
    chamador, e a chamada em curso segue no outro thread até terminar.
    """
    pool = _WorkerPool(1, name)
    try:
        pool.start()
        return _wait_for(pool, pool.submit(fn, *args))
    finally:
        pool.close()


def _wait_for(pool: _WorkerPool, future: Future[_T]) -> _T:
    """Espera `future` sair do pool em fatias de `_WAIT_SLICE_SECONDS` e devolve o resultado.

    É para a tarefa que espera sem prazo dentro de uma biblioteca, como o `get`
    de uma fila ou o `wait` de uma `Condition`. Com o SA_RESTART que o polars
    põe no SIGINT, o kernel reinicia essa espera quando o Ctrl-C chega, e o
    thread que a faz só levantaria o `KeyboardInterrupt` quando ela terminasse.
    Esperada em fatias noutro thread, o Ctrl-C pendente sai a cada fatia.
    Outras tarefas que saem do pool antes, como a abandonada por um Ctrl-C
    anterior, são descartadas.

    O laço fica numa função sem `try`. No CPython 3.13 e 3.14, o
    `KeyboardInterrupt` que o interpretador levanta na volta de um laço às
    vezes pula o `except` e o `finally` da própria função. Levantado aqui, ele
    sobe ao chamador pela chamada, e o `finally` de lá roda.
    """
    while pool.wait(_WAIT_SLICE_SECONDS) is not future:
        pass
    return future.result()
