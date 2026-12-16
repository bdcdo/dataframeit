"""EXPERIMENTO (sai antes do merge): o Ctrl-C chega durante as esperas sem prazo do SDK do Codex?"""

import queue
import signal
import sys
import threading
import time

import pytest

pytest.importorskip("openai_codex")
from openai_codex._message_router import MessageRouter  # noqa: E402


def _mede(espera, libera, reinicia):
    com_polars = "polars" in sys.modules
    signal.siginterrupt(signal.SIGINT, not reinicia)
    principal = threading.main_thread().ident
    inicio = time.monotonic()

    def envia():
        time.sleep(0.3)
        signal.pthread_kill(principal, signal.SIGINT)
        time.sleep(3.0)
        libera()

    t = threading.Thread(target=envia)
    t.start()
    try:
        espera()
        chegou = None
    except KeyboardInterrupt:
        chegou = round(time.monotonic() - inicio, 2)
    finally:
        t.join()
        signal.siginterrupt(signal.SIGINT, not com_polars)
    return chegou


def test_mede_ctrl_c_nas_esperas_do_sdk():
    resultados = {}
    for reinicia in (True, False):
        router = MessageRouter()
        sub = router.subscribe_turn("t1")
        resultados[f"turn.next restart={reinicia}"] = _mede(sub.next, sub.close, reinicia)
        fila = queue.Queue(maxsize=1)
        resultados[f"response.get restart={reinicia}"] = _mede(fila.get, lambda: fila.put(1), reinicia)
    pytest.fail(f"{sys.platform} polars={'polars' in sys.modules}: {resultados}")
