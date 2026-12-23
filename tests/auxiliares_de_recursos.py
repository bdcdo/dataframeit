"""Guarda dos recursos por tentativa: o uso não cresce com o total de linhas.

`confere_recursos_por_lote` roda lotes iguais de linhas e mede, depois de cada
um, as threads vivas, os descritores abertos, os processos que a execução abriu
e a memória alocada desde o primeiro lote, mais as medidas próprias do backend.
O último lote não pode passar do primeiro além de uma folga constante: o que uma
tentativa abre e não libera cresce lote a lote, e o que depende só do
paralelismo fica igual.
"""

import gc
import os
import subprocess
import sys
import threading
import time
import tracemalloc
from collections.abc import Callable, Mapping
from pathlib import Path

# Folga de cada medida entre o primeiro e o último lote. As threads e os
# descritores admitem os de uma ou duas tentativas ainda no fechamento; a
# memória, os caches que só enchem aos poucos, como o de regex e o do Pydantic.
FOLGAS_PADRAO = {"threads": 2, "descritores": 4, "processos": 0, "memoria": 96 * 1024}
_PASTAS_DE_DESCRITORES = ("/proc/self/fd", "/dev/fd")
# Tempo que o último lote tem para devolver o que ainda está fechando em
# segundo plano, como a descarga de uma thread do Codex.
_PRAZO_DE_ACOMODACAO = 10.0


def _descritores() -> int | None:
    for pasta in map(Path, _PASTAS_DE_DESCRITORES):
        if pasta.is_dir():
            return sum(1 for _ in pasta.iterdir())
    return None


def _processos(marcador: str) -> int | None:
    """Processos descendentes deste, e os que citam `marcador` no comando.

    O neto que fica órfão quando o filho morre passa a ser filho do init e sai
    da árvore; o comando dele, que cita a pasta do teste, ainda o acha. O
    próprio `ps` não conta.
    """
    if sys.platform == "win32":
        return None
    ps = subprocess.Popen(
        ["ps", "-A", "-o", "pid=", "-o", "ppid=", "-o", "command="],  # noqa: S607 (ps do sistema)
        stdout=subprocess.PIPE,
        text=True,
    )
    saida, _ = ps.communicate()
    filhos: dict[int, list[int]] = {}
    marcados = set()
    for linha in saida.splitlines():
        pid, ppid, *comando = linha.split(None, 2)
        filhos.setdefault(int(ppid), []).append(int(pid))
        if comando and marcador in comando[0]:
            marcados.add(int(pid))
    descendentes = set()
    pendentes = [os.getpid()]
    while pendentes:
        for filho in filhos.get(pendentes.pop(), []):
            descendentes.add(filho)
            pendentes.append(filho)
    return len((descendentes | marcados) - {ps.pid, os.getpid()})


def _mede(marcador: str, extras: Callable[[], Mapping[str, int]] | None) -> dict[str, int | None]:
    gc.collect()
    return {
        "threads": threading.active_count(),
        "descritores": _descritores(),
        "processos": _processos(marcador),
        "memoria": tracemalloc.get_traced_memory()[0],
        **(extras() if extras is not None else {}),
    }


def _excessos(
    primeiro: Mapping[str, int | None], ultimo: Mapping[str, int | None], folgas: Mapping[str, int]
) -> dict[str, tuple[int, int]]:
    return {
        nome: (inicial, final)
        for nome, final in ultimo.items()
        if final is not None
        and (inicial := primeiro[nome]) is not None
        and final > inicial + folgas.get(nome, 0)
    }


def confere_recursos_por_lote(
    rodar_lote: Callable[[int], None],
    *,
    marcador: str,
    extras: Callable[[], Mapping[str, int]] | None = None,
    folgas: Mapping[str, int] | None = None,
    lotes: int = 3,
) -> list[dict[str, int | None]]:
    """Roda `lotes` lotes e reprova a medida que cresce do primeiro ao último.

    `rodar_lote(i)` processa o lote `i`, todos do mesmo tamanho e com os mesmos
    caminhos (sucesso, erro, nova tentativa, prazo). `marcador` é um trecho do
    comando dos processos que o lote abre, como a pasta do CLI falso. `extras`
    devolve medidas do backend, como o tamanho de uma fila interna, com folga
    zero salvo se `folgas` disser outra. Medidas que o sistema não tem, como os
    descritores no Windows, ficam de fora. Devolve as medidas de cada lote.
    """
    folgas = {**FOLGAS_PADRAO, **(folgas or {})}
    ja_rastreava = tracemalloc.is_tracing()
    if not ja_rastreava:
        tracemalloc.start()
    try:
        medidas = []
        for lote in range(lotes):
            rodar_lote(lote)
            medidas.append(_mede(marcador, extras))
        fim = time.monotonic() + _PRAZO_DE_ACOMODACAO
        while _excessos(medidas[0], medidas[-1], folgas) and time.monotonic() < fim:
            time.sleep(0.1)
            medidas[-1] = _mede(marcador, extras)
    finally:
        if not ja_rastreava:
            tracemalloc.stop()
    excessos = _excessos(medidas[0], medidas[-1], folgas)
    assert not excessos, f"recursos que crescem com as linhas: {excessos}; medidas: {medidas}"
    return medidas
