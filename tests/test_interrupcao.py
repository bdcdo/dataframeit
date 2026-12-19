"""Falha que impede as linhas seguintes interrompe a execução sem gastá-las."""

import _thread
import dis
import linecache
import re
import threading
import time
import warnings
from contextlib import nullcontext
from functools import partial
from types import CodeType
from unittest.mock import patch

import pandas as pd
import pytest
from auxiliares_de_interrupcao import (
    ctrl_c,
    ctrl_c_depois,
    ctrl_c_em_cada_passo_da_espera,
    ctrl_c_em_cada_passo_do_despacho,
    espera_os_threads_novos,
    requer_pthread_kill,
)
from pydantic import BaseModel
from typing_extensions import override

from dataframeit import ProviderAbortError, ProviderUsageLimitError, core, dataframeit
from dataframeit.errors import retry_with_backoff


class Modelo(BaseModel):
    campo1: str


def _llm_que_esgota(limite: int, erro: Exception):
    chamadas = []

    def llm(*args, **kwargs):
        chamadas.append(1)
        if len(chamadas) > limite:
            raise erro
        return {
            "data": {"campo1": f"v{len(chamadas)}"},
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }

    return chamadas, llm


def _roda(df, llm, **kwargs):
    with (
        patch("dataframeit.core.call_langchain", side_effect=llm),
        patch("dataframeit.core.validate_provider_dependencies"),
    ):
        return dataframeit(df, questions=Modelo, prompt="{texto}", **kwargs)


def _aponta_a_chamada_do_usuario(avisos: list[warnings.WarningMessage], mensagem: str) -> None:
    """O único aviso com `mensagem` aponta a linha de `_roda` que chama dataframeit."""
    (aviso,) = [a for a in avisos if mensagem in str(a.message)]
    assert aviso.filename == __file__
    assert "return dataframeit(df" in linecache.getline(aviso.filename, aviso.lineno)


@pytest.mark.parametrize("paralelo", [1, 2])
def test_limite_de_uso_interrompe_e_deixa_as_linhas_sem_status(paralelo):
    df = pd.DataFrame({"texto": [f"linha{i}" for i in range(8)]})
    chamadas, llm = _llm_que_esgota(2, ProviderUsageLimitError("usage limit"))

    with pytest.warns(UserWarning, match=r"interrompida.*usage limit.*resume=True"):
        saida = _roda(df, llm, parallel_requests=paralelo)

    status = saida["_dataframeit_status"]
    assert (status == "processed").sum() == 2
    assert status.isna().sum() == 6
    assert "error" not in status.tolist()
    # Depois da interrupção nenhuma linha nova é despachada: no paralelo, só as
    # que já estavam em voo quando o limite chegou.
    assert len(chamadas) <= 2 + paralelo


def test_retomada_depois_da_interrupcao_processa_so_o_que_faltou():
    df = pd.DataFrame({"texto": [f"linha{i}" for i in range(5)]})
    _, llm = _llm_que_esgota(3, ProviderAbortError("app-server encerrou"))
    with pytest.warns(UserWarning, match="interrompida"):
        parcial = _roda(df, llm)

    chamadas, llm_ok = _llm_que_esgota(100, ProviderAbortError("nunca"))
    final = _roda(parcial, llm_ok, resume=True)

    assert len(chamadas) == 2
    assert final["campo1"].tolist()[:3] == ["v1", "v2", "v3"]
    assert final["campo1"].notna().all()


@pytest.mark.parametrize("paralelo", [1, 2])
def test_interrupcao_grava_o_checkpoint(tmp_path, paralelo):
    df = pd.DataFrame({"texto": [f"linha{i}" for i in range(6)]})
    ckpt = tmp_path / "ckpt.csv"
    _, llm = _llm_que_esgota(1, ProviderUsageLimitError("usage limit"))

    with pytest.warns(UserWarning, match="interrompida"):
        _roda(df, llm, parallel_requests=paralelo, batch_size=100, checkpoint_path=ckpt)

    gravado = pd.read_csv(ckpt)
    assert (gravado["_dataframeit_status"] == "processed").sum() >= 1
    assert gravado["_dataframeit_status"].isna().sum() >= 6 - paralelo


@pytest.mark.parametrize("paralelo", [1, 2])
def test_interrupcao_no_reprocessamento_marca_as_linhas_que_ficaram_com_valor_antigo(paralelo):
    df = pd.DataFrame(
        {
            "texto": [f"t{i}" for i in range(6)],
            "campo1": ["antigo"] * 6,
            "_dataframeit_status": ["processed"] * 6,
        }
    )
    _, llm = _llm_que_esgota(2, ProviderUsageLimitError("usage limit"))

    with pytest.warns(
        UserWarning, match=r"0 linha\(s\) ficaram sem status, e \d+ não foram reprocessadas"
    ):
        saida = _roda(df, llm, reprocess_columns=["campo1"], parallel_requests=paralelo)

    detalhes = saida["_error_details"]
    antigas = saida["campo1"].eq("antigo")
    assert (saida["_dataframeit_status"] == "processed").all()
    assert antigas.sum() >= 1
    assert detalhes[antigas].str.startswith("Reprocessamento interrompido").all()
    assert detalhes[~antigas].isna().all()


def test_aviso_do_reprocessamento_interrompido_diz_que_a_repeticao_refaz_todas_as_linhas():
    """Numa execução de 4 linhas interrompida depois de 2, a repetição faz as 4 chamadas."""
    df = pd.DataFrame(
        {
            "texto": [f"t{i}" for i in range(4)],
            "campo1": ["antigo"] * 4,
            "_dataframeit_status": ["processed"] * 4,
        }
    )
    _, llm = _llm_que_esgota(2, ProviderUsageLimitError("usage limit"))
    with pytest.warns(UserWarning, match="refaz todas as linhas, inclusive as já reprocessadas"):
        parcial = _roda(df, llm, reprocess_columns=["campo1"])

    chamadas, llm = _llm_que_esgota(100, ProviderUsageLimitError("nunca"))
    _roda(parcial, llm, reprocess_columns=["campo1"])

    assert len(chamadas) == 4


@pytest.mark.parametrize("paralelo", [1, 2])
def test_interrupcao_no_reprocessamento_de_dict_com_chaves_tupla(paralelo):
    entrada = {("sp", ano): f"t{ano}" for ano in range(2020, 2026)}
    _, llm = _llm_que_esgota(2, ProviderUsageLimitError("usage limit"))

    with pytest.warns(UserWarning, match="interrompida"):
        saida = _roda(entrada, llm, reprocess_columns=["campo1"], parallel_requests=paralelo)

    assert list(saida.index) == list(entrada)
    assert (saida["_dataframeit_status"] == "processed").sum() == 2
    assert saida["_dataframeit_status"].isna().sum() == 4


def test_linha_com_erro_que_ia_ser_refeita_volta_a_ficar_pendente():
    df = pd.DataFrame(
        {
            "texto": ["a", "b", "c"],
            "_dataframeit_status": ["error", "error", "error"],
            "_error_details": ["x", "x", "x"],
        }
    )
    _, llm = _llm_que_esgota(1, ProviderUsageLimitError("usage limit"))

    with pytest.warns(UserWarning, match=r"2 linha\(s\) ficaram sem status"):
        saida = _roda(df, llm, resume=False)

    assert saida["_dataframeit_status"].tolist()[0] == "processed"
    assert saida["_dataframeit_status"].isna().tolist()[1:] == [True, True]
    assert saida["_error_details"].isna().tolist()[1:] == [True, True]


_SO_CHECKPOINT = "rode de novo com o mesmo checkpoint_path."
_CHECKPOINT_OU_RESUME = (
    "rode de novo com o mesmo checkpoint_path, ou com resume=True sobre esta saída."
)
_SO_RESUME = "rode de novo com resume=True sobre esta saída."
_SEM_VIA = (
    "a entrada não é um DataFrame e a saída não traz o texto, então só um "
    "checkpoint_path permite retomar."
)


@pytest.mark.parametrize(
    ("entrada", "com_checkpoint", "via"),
    [
        (lambda: ["a", "b", "c"], True, _SO_CHECKPOINT),
        (lambda: {"k1": "a", "k2": "b", "k3": "c"}, True, _SO_CHECKPOINT),
        (lambda: pd.DataFrame({"texto": ["a", "b", "c"]}), True, _CHECKPOINT_OU_RESUME),
        (lambda: ["a", "b", "c"], False, _SEM_VIA),
        (lambda: {"k1": "a", "k2": "b", "k3": "c"}, False, _SEM_VIA),
        (lambda: pd.DataFrame({"texto": ["a", "b", "c"]}), False, _SO_RESUME),
    ],
    ids=[
        "lista-com-checkpoint",
        "dict-com-checkpoint",
        "dataframe-com-checkpoint",
        "lista-sem-checkpoint",
        "dict-sem-checkpoint",
        "dataframe-sem-checkpoint",
    ],
)
def test_aviso_so_oferece_resume_sobre_a_saida_quando_ela_traz_o_texto(
    entrada, com_checkpoint, via, tmp_path
):
    # O texto inteiro da via de retomada é fixado, ancorado no fim da mensagem,
    # para que nenhuma via a mais apareça.
    _, llm = _llm_que_esgota(1, ProviderUsageLimitError("usage limit"))
    extra = {"checkpoint_path": tmp_path / "c.csv", "batch_size": 1} if com_checkpoint else {}

    with pytest.warns(UserWarning, match=re.escape(f"Para retomar, {via}") + "$"):
        _roda(entrada(), llm, **extra)


def test_falha_ao_abrir_as_threads_interrompe_e_grava_o_checkpoint(tmp_path):
    """A terceira thread do pool não abre: nenhuma linha roda, e todas ficam sem status."""
    df = pd.DataFrame({"texto": [f"linha{i}" for i in range(6)]})
    ckpt = tmp_path / "ckpt.csv"
    pagas, llm = _llm_com_ctrl_c()
    inicia = threading.Thread.start
    abertas = []

    def inicia_que_esgota(self):
        if self.name.startswith("dataframeit-paralelo"):
            abertas.append(self)
            if len(abertas) > 2:
                msg = "can't start new thread"
                raise RuntimeError(msg)
        inicia(self)

    with (
        patch.object(threading.Thread, "start", inicia_que_esgota),
        pytest.warns(
            UserWarning,
            match=r"interrompida: RuntimeError: can't start new thread\. 6 linha\(s\) ficaram sem status",
        ),
    ):
        saida = _roda(df, llm, parallel_requests=3, batch_size=100, checkpoint_path=ckpt)

    assert pagas == []
    assert saida["_dataframeit_status"].isna().all()
    assert pd.read_csv(ckpt)["_dataframeit_status"].isna().all()
    assert [t.is_alive() for t in abertas] == [False] * 3


class _InterrupcaoIlegivel(ProviderAbortError):
    @override
    def __str__(self):
        msg = "sem texto"
        raise RuntimeError(msg)


@pytest.mark.parametrize("paralelo", [1, 2])
def test_interrupcao_com_texto_ilegivel_ainda_interrompe(paralelo):
    df = pd.DataFrame({"texto": [f"linha{i}" for i in range(4)]})
    _, llm = _llm_que_esgota(0, _InterrupcaoIlegivel())

    with pytest.warns(
        UserWarning, match=r"interrompida: _InterrupcaoIlegivel: _InterrupcaoIlegivel\(\)\. 4 linha"
    ):
        saida = _roda(df, llm, parallel_requests=paralelo)

    assert saida["_dataframeit_status"].isna().all()


# =============================================================================
# Ctrl-C
# =============================================================================


def _llm_com_ctrl_c(na_chamada: int | None = None):
    """Devolve a lista dos textos cujas chamadas terminaram (pagas) e o falso LLM."""
    trava = threading.Lock()
    iniciadas: list[str] = []
    pagas: list[str] = []

    def llm(texto, *args, **kwargs):
        with trava:
            iniciadas.append(texto)
            vez = len(iniciadas)
        if vez == na_chamada:
            ctrl_c()
        with trava:
            pagas.append(texto)
        return {"data": {"campo1": f"r-{texto}"}, "usage": {}}

    return pagas, llm


def _entrada(biblioteca: str, textos: list[str]):
    if biblioteca == "polars":
        pl = pytest.importorskip("polars")
        return pl.DataFrame({"texto": textos})
    return pd.DataFrame({"texto": textos})


@requer_pthread_kill
@pytest.mark.parametrize("paralelo", [1, 3])
@pytest.mark.parametrize("biblioteca", ["pandas", "polars"])
def test_ctrl_c_grava_as_linhas_pagas_e_a_retomada_nao_as_chama_de_novo(
    tmp_path, biblioteca, paralelo
):
    """12 linhas, batch_size=5 e Ctrl-C durante a 9ª chamada.

    No sequencial, a 9ª chamada não termina, e 8 linhas estão pagas. Com 3
    workers, a 9ª chamada começa com a 7ª e a 8ª em voo, presas até o pool
    ser encerrado: as três terminam enquanto a interrupção espera as threads, e
    as linhas 10 a 12, que nenhuma thread começou, ficam pendentes. A gravação
    a cada 5 linhas deixaria as últimas 3 ou 4 de fora.
    """
    textos = [f"t{i:02d}" for i in range(1, 13)]
    entrada = _entrada(biblioteca, textos)
    ckpt = tmp_path / "ckpt.csv"
    pagas, llm_base = _llm_com_ctrl_c()
    trava = threading.Lock()
    comecadas: list[str] = []
    encerrando = threading.Event()
    encerra = core._WorkerPool.close

    def encerra_observado(self, *args, **kwargs):
        encerrando.set()
        return encerra(self, *args, **kwargs)

    def llm(texto, *args, **kwargs):
        # A 7ª e a 8ª chamadas seguram as threads delas até o encerramento, e
        # com as três em voo o laço não despacha a 10ª linha antes do Ctrl-C.
        with trava:
            comecadas.append(texto)
            vez = len(comecadas)
        if vez == 9:
            ctrl_c()
        elif paralelo > 1 and vez in {7, 8}:
            assert encerrando.wait(timeout=10)
        return llm_base(texto, *args, **kwargs)

    with (
        patch.object(core._WorkerPool, "close", encerra_observado),
        pytest.raises(KeyboardInterrupt),
    ):
        _roda(
            entrada,
            llm,
            parallel_requests=paralelo,
            batch_size=5,
            checkpoint_path=ckpt,
        )

    assert sorted(pagas) == textos[: 8 if paralelo == 1 else 9]
    gravado = pd.read_csv(ckpt)
    processadas = gravado.loc[gravado["_dataframeit_status"].eq("processed"), "texto"]
    assert sorted(processadas) == sorted(pagas)

    retomada, llm_ok = _llm_com_ctrl_c()
    saida = _roda(
        _entrada(biblioteca, textos),
        llm_ok,
        parallel_requests=paralelo,
        batch_size=5,
        checkpoint_path=ckpt,
    )

    assert sorted(retomada) == sorted(set(textos) - set(pagas))
    assert list(saida["campo1"]) == [f"r-{texto}" for texto in textos]


@requer_pthread_kill
@pytest.mark.parametrize("paralelo", [1, 3])
def test_falha_ao_gravar_no_ctrl_c_avisa_e_mantem_o_keyboard_interrupt(tmp_path, paralelo):
    """A falha vira aviso, como nas gravações a cada batch_size."""
    _, llm = _llm_com_ctrl_c(na_chamada=5)

    with (
        patch("dataframeit.core._save_checkpoint", side_effect=OSError("disco cheio")) as grava,
        pytest.warns(
            UserWarning, match="Falha ao gravar o checkpoint.*OSError: disco cheio"
        ) as avisos,
        pytest.raises(KeyboardInterrupt),
    ):
        _roda(
            pd.DataFrame({"texto": [f"t{i}" for i in range(9)]}),
            llm,
            parallel_requests=paralelo,
            batch_size=100,
            checkpoint_path=tmp_path / "ckpt.csv",
        )

    assert grava.call_count == 1
    _aponta_a_chamada_do_usuario(avisos.list, "Falha ao gravar o checkpoint")


@requer_pthread_kill
@pytest.mark.parametrize("paralelo", [1, 3])
def test_ctrl_c_na_gravacao_final_refaz_a_gravacao_e_a_retomada_nao_paga_a_cauda(
    tmp_path, paralelo
):
    """7 linhas e batch_size=5: o Ctrl-C chega na gravação final, que leva t6 e t7.

    A gravação interrompida é refeita antes de a interrupção ser relançada, e o
    arquivo fica com as 7 linhas pagas.
    """
    textos = [f"t{i}" for i in range(1, 8)]
    ckpt = tmp_path / "ckpt.csv"
    grava = core._save_checkpoint
    gravacoes: list[int] = []

    def grava_e_interrompe(df, *args, **kwargs):
        gravacoes.append(int(df["_dataframeit_status"].eq("processed").sum()))
        if len(gravacoes) == 2:
            ctrl_c()
        return grava(df, *args, **kwargs)

    pagas, llm = _llm_com_ctrl_c()
    with (
        patch.object(core, "_save_checkpoint", grava_e_interrompe),
        pytest.raises(KeyboardInterrupt),
    ):
        _roda(
            pd.DataFrame({"texto": textos}),
            llm,
            parallel_requests=paralelo,
            batch_size=5,
            checkpoint_path=ckpt,
        )

    assert gravacoes == [5, 7, 7]
    assert sorted(pagas) == textos
    gravado = pd.read_csv(ckpt)
    assert sorted(gravado.loc[gravado["_dataframeit_status"].eq("processed"), "texto"]) == textos

    retomada, llm_ok = _llm_com_ctrl_c()
    saida = _roda(
        pd.DataFrame({"texto": textos}),
        llm_ok,
        parallel_requests=paralelo,
        batch_size=5,
        checkpoint_path=ckpt,
    )

    assert retomada == []
    assert list(saida["campo1"]) == [f"r-{texto}" for texto in textos]


@requer_pthread_kill
@pytest.mark.parametrize("paralelo", [1, 3])
@pytest.mark.parametrize("falha_na_assinatura", [False, True])
def test_ctrl_c_na_gravacao_final_e_falha_ao_regravar_avisam_na_chamada_do_usuario(
    tmp_path, paralelo, falha_na_assinatura
):
    """7 linhas e batch_size=5: o Ctrl-C chega na gravação final, e a regravação falha.

    A falha é do arquivo do checkpoint ou da assinatura gravada ao lado dele. O
    Ctrl-C sai do hash da assinatura, depois de o arquivo ser gravado. Os duplos
    levantam antes de o aviso ser emitido, e nenhum deles fica na pilha dele.
    """
    aviso_esperado = (
        "Falha ao gravar a assinatura do checkpoint"
        if falha_na_assinatura
        else "Falha ao gravar o checkpoint"
    )
    grava, hash_do_arquivo = core._save_checkpoint, core._file_hash
    falha = OSError("disco cheio")
    hashes: list[None] = []

    def hash_interrompe_ou_falha(*args, **kwargs):
        hashes.append(None)
        if len(hashes) == 2:
            ctrl_c()
        if len(hashes) == 3:
            raise falha
        return hash_do_arquivo(*args, **kwargs)

    def grava_ou_falha(df, *args, **kwargs):
        if len(hashes) == 2:
            raise falha
        return grava(df, *args, **kwargs)

    _, llm = _llm_com_ctrl_c()
    with (
        patch.object(core, "_file_hash", hash_interrompe_ou_falha),
        nullcontext()
        if falha_na_assinatura
        else patch.object(core, "_save_checkpoint", grava_ou_falha),
        pytest.warns(UserWarning, match=f"{aviso_esperado}.*disco cheio") as avisos,
        pytest.raises(KeyboardInterrupt),
    ):
        _roda(
            pd.DataFrame({"texto": [f"t{i}" for i in range(1, 8)]}),
            llm,
            parallel_requests=paralelo,
            batch_size=5,
            checkpoint_path=tmp_path / "ckpt.csv",
        )

    assert len(hashes) == (3 if falha_na_assinatura else 2)
    _aponta_a_chamada_do_usuario(avisos.list, aviso_esperado)


def test_falha_ao_gravar_na_thread_do_executor_avisa_de_dentro_do_dataframeit(tmp_path):
    """Sem a chamada do usuário na pilha da thread, o aviso aponta o dataframeit.

    As gravações a cada batch_size saem das threads do executor, e a final, que
    tenta de novo, sai da thread do usuário.
    """
    _, llm = _llm_que_esgota(100, ProviderAbortError("nunca"))
    with (
        patch("dataframeit.core._save_checkpoint", side_effect=OSError("disco cheio")),
        pytest.warns(UserWarning, match="Falha ao gravar o checkpoint") as avisos,
    ):
        _roda(
            pd.DataFrame({"texto": [f"t{i}" for i in range(6)]}),
            llm,
            parallel_requests=3,
            batch_size=2,
            checkpoint_path=tmp_path / "ckpt.csv",
        )

    *nas_threads, final = [
        a.filename for a in avisos if "Falha ao gravar o checkpoint" in str(a.message)
    ]
    assert nas_threads
    assert set(nas_threads) == {core.__file__}
    assert final == __file__


@requer_pthread_kill
@pytest.mark.parametrize("paralelo", [1, 3])
def test_ctrl_c_ao_marcar_as_linhas_de_uma_interrupcao_grava_a_cauda(tmp_path, paralelo):
    """A cota acaba na 8ª chamada, e o Ctrl-C chega enquanto as linhas restantes são marcadas.

    Com batch_size=5, o arquivo só tem 5 das 7 linhas pagas até a gravação do
    Ctrl-C, que leva as outras duas.
    """
    ckpt = tmp_path / "ckpt.csv"
    marca = core._mark_unreached

    def interrompe_e_marca(*args, **kwargs):
        ctrl_c()
        return marca(*args, **kwargs)

    _, llm = _llm_que_esgota(7, ProviderUsageLimitError("usage limit"))
    with (
        patch.object(core, "_mark_unreached", interrompe_e_marca),
        pytest.raises(KeyboardInterrupt),
    ):
        _roda(
            pd.DataFrame({"texto": [f"t{i}" for i in range(12)]}),
            llm,
            parallel_requests=paralelo,
            batch_size=5,
            checkpoint_path=ckpt,
        )

    gravado = pd.read_csv(ckpt)
    assert gravado["_dataframeit_status"].eq("processed").sum() == 7


@requer_pthread_kill
@pytest.mark.usefixtures("sigint_reinicia_a_espera")
def test_segundo_ctrl_c_corta_a_espera_e_a_chamada_lenta_fica_pendente(tmp_path):
    """O segundo Ctrl-C chega enquanto a interrupção espera a chamada lenta.

    A espera acaba sem a chamada terminar, o checkpoint leva só a linha
    concluída, e a retomada chama a lenta de novo.
    """
    textos = ["lenta", "ctrl-c"]
    ckpt = tmp_path / "ckpt.csv"
    encerrando = threading.Event()
    liberada = threading.Event()
    terminou = threading.Event()
    encerra = core._WorkerPool.close

    def encerra_observado(self, *args, **kwargs):
        encerrando.set()
        return encerra(self, *args, **kwargs)

    def llm(texto, *args, **kwargs):
        if texto == "lenta":
            liberada.wait(timeout=10)
            terminou.set()
        else:
            ctrl_c()
        return {"data": {"campo1": f"r-{texto}"}, "usage": {}}

    try:
        # O primeiro Ctrl-C encerra o pool antes de esperar a chamada
        # lenta; a folga deixa a espera começar antes do segundo.
        with (
            patch.object(core._WorkerPool, "close", encerra_observado),
            ctrl_c_depois(encerrando, 0.2),
            pytest.raises(KeyboardInterrupt),
        ):
            _roda(
                pd.DataFrame({"texto": textos}),
                llm,
                parallel_requests=2,
                batch_size=100,
                checkpoint_path=ckpt,
            )
        cortada = not terminou.is_set()
        gravado = pd.read_csv(ckpt)
    finally:
        liberada.set()

    assert cortada
    status = dict(zip(gravado["texto"], gravado["_dataframeit_status"], strict=True))
    assert status["ctrl-c"] == "processed"
    assert pd.isna(status["lenta"])

    retomada, llm_ok = _llm_com_ctrl_c()
    _roda(
        pd.DataFrame({"texto": textos}),
        llm_ok,
        parallel_requests=2,
        batch_size=100,
        checkpoint_path=ckpt,
    )
    assert retomada == ["lenta"]


@requer_pthread_kill
@pytest.mark.usefixtures("sigint_reinicia_a_espera")
def test_ctrl_c_com_todas_as_linhas_lentas_sai_sem_esperar_uma_terminar(tmp_path):
    """Os dois Ctrl-C chegam com as três linhas em andamento e nenhuma termina.

    O primeiro vira `KeyboardInterrupt` sem esperar uma linha terminar, e o
    segundo corta a espera da saída: a execução sai antes da duração das linhas.
    """
    duracao = 5.0
    textos = ["a", "b", "c"]
    trava = threading.Lock()
    comecadas: list[str] = []
    terminadas: list[str] = []
    todas_comecaram = threading.Event()
    liberada = threading.Event()

    def llm(texto, *args, **kwargs):
        with trava:
            comecadas.append(texto)
            if len(comecadas) == len(textos):
                todas_comecaram.set()
        liberada.wait(timeout=duracao)
        with trava:
            terminadas.append(texto)
        return {"data": {"campo1": f"r-{texto}"}, "usage": {}}

    inicio = time.monotonic()
    try:
        # A folga do primeiro Ctrl-C deixa o thread principal entrar na espera
        # das linhas: o que chega antes dela vira KeyboardInterrupt em qualquer
        # espera, e o teste não distinguiria a espera sem prazo.
        with ctrl_c_depois(todas_comecaram, 0.1, 0.4), pytest.raises(KeyboardInterrupt):
            _roda(
                pd.DataFrame({"texto": textos}),
                llm,
                parallel_requests=3,
                batch_size=100,
                checkpoint_path=tmp_path / "ckpt.csv",
            )
        saida = time.monotonic() - inicio
        with trava:
            terminadas_na_saida = list(terminadas)
    finally:
        liberada.set()

    assert saida < duracao
    assert terminadas_na_saida == []


@requer_pthread_kill
def test_ctrl_c_espera_a_linha_em_andamento_e_nao_deixa_thread_do_pool(tmp_path):
    """As linhas lentas em andamento no Ctrl-C terminam na espera e entram no checkpoint.

    Elas só terminam depois de o pool ser encerrado, e nenhuma thread do
    pool sobrevive à interrupção.
    """
    textos = ["lenta1", "ctrl-c", "lenta2"]
    ckpt = tmp_path / "ckpt.csv"
    antes = set(threading.enumerate())
    trava = threading.Lock()
    comecadas: list[str] = []
    todas_comecaram = threading.Event()
    encerrando = threading.Event()
    encerra = core._WorkerPool.close

    def encerra_observado(self, *args, **kwargs):
        encerrando.set()
        return encerra(self, *args, **kwargs)

    def llm(texto, *args, **kwargs):
        with trava:
            comecadas.append(texto)
            if len(comecadas) == len(textos):
                todas_comecaram.set()
        if texto == "ctrl-c":
            todas_comecaram.wait(timeout=10)
            ctrl_c()
        else:
            encerrando.wait(timeout=10)
            time.sleep(0.2)
        return {"data": {"campo1": f"r-{texto}"}, "usage": {}}

    with (
        patch.object(core._WorkerPool, "close", encerra_observado),
        pytest.raises(KeyboardInterrupt),
    ):
        _roda(
            pd.DataFrame({"texto": textos}),
            llm,
            parallel_requests=3,
            batch_size=100,
            checkpoint_path=ckpt,
        )
    sobreviventes = [t for t in set(threading.enumerate()) - antes if not t.daemon]

    gravado = pd.read_csv(ckpt)
    status = dict(zip(gravado["texto"], gravado["_dataframeit_status"], strict=True))
    assert status == dict.fromkeys(textos, "processed")
    assert sobreviventes == []

    retomada, llm_ok = _llm_com_ctrl_c()
    _roda(
        pd.DataFrame({"texto": textos}),
        llm_ok,
        parallel_requests=3,
        batch_size=100,
        checkpoint_path=ckpt,
    )
    assert retomada == []


@requer_pthread_kill
def test_ctrl_c_dentro_do_submit_espera_a_linha_que_a_thread_ja_comecou(tmp_path):
    """O Ctrl-C chega dentro do `submit` da última linha, que a thread já começou.

    A linha roda e é paga, embora o laço não tenha guardado o futuro dela. A
    interrupção espera as threads do pool, e a linha entra no checkpoint.
    """
    textos = ["a", "b", "lenta"]
    ckpt = tmp_path / "ckpt.csv"
    pagas, llm_rapido = _llm_com_ctrl_c()
    trava = threading.Lock()
    comecadas: list[str] = []
    todas_comecaram = threading.Event()

    def llm(texto, *args, **kwargs):
        with trava:
            comecadas.append(texto)
            if len(comecadas) == len(textos):
                todas_comecaram.set()
        if texto == "lenta":
            # Termina depois da gravação que esperasse só os futuros guardados.
            time.sleep(0.5)
        return llm_rapido(texto, *args, **kwargs)

    despacha = core._WorkerPool.submit
    despachos: list[int] = []

    def despacha_e_interrompe(self, *args):
        # O KeyboardInterrupt do pthread_kill sai do submit depois de a linha
        # entrar na fila e antes de o laço guardar o futuro. O Ctrl-C espera
        # as três linhas começarem: a que ainda não tivesse começado seria
        # cancelada.
        futuro = despacha(self, *args)
        despachos.append(1)
        if len(despachos) == len(textos):
            assert todas_comecaram.wait(timeout=10)
            ctrl_c()
        return futuro

    with (
        patch.object(core._WorkerPool, "submit", despacha_e_interrompe),
        pytest.raises(KeyboardInterrupt),
    ):
        _roda(
            pd.DataFrame({"texto": textos}),
            llm,
            parallel_requests=3,
            batch_size=100,
            checkpoint_path=ckpt,
        )

    gravado = pd.read_csv(ckpt)
    status = dict(zip(gravado["texto"], gravado["_dataframeit_status"], strict=True))
    assert status == dict.fromkeys(textos, "processed")
    assert sorted(pagas) == sorted(textos)

    retomada, llm_ok = _llm_com_ctrl_c()
    _roda(
        pd.DataFrame({"texto": textos}),
        llm_ok,
        parallel_requests=3,
        batch_size=100,
        checkpoint_path=ckpt,
    )
    assert retomada == []


@requer_pthread_kill
@pytest.mark.usefixtures("sigint_interrompe_a_espera")
def test_ctrl_c_dentro_do_start_da_thread_deixa_as_linhas_pendentes(tmp_path):
    """O Ctrl-C sai do `Thread.start()` da primeira thread do pool, antes de ela começar.

    A thread já foi lançada, mas ainda não marcou o início, e nenhuma linha foi
    despachada. O encerramento manda a thread sair, e ela, ao começar, não roda
    linha: nenhuma é paga e a retomada chama todas.
    """
    textos = ["a", "b", "c"]
    ckpt = tmp_path / "ckpt.csv"
    pagas, llm = _llm_com_ctrl_c()
    inicia = threading.Thread._bootstrap_inner  # ty: ignore[missing-attribute]
    lancadas: list[threading.Thread] = []
    saiu = threading.Event()

    def inicia_depois_do_ctrl_c(self):
        # Roda na thread nova, antes de ela marcar o início: o thread principal
        # está no `_started.wait()` do `start()`, e o Ctrl-C o interrompe ali.
        if not self.name.startswith("dataframeit-paralelo") or lancadas:
            inicia(self)
            return
        lancadas.append(self)
        ctrl_c()
        time.sleep(0.2)
        try:
            inicia(self)
        finally:
            saiu.set()

    with (
        patch.object(threading.Thread, "_bootstrap_inner", inicia_depois_do_ctrl_c),
        pytest.raises(KeyboardInterrupt),
    ):
        _roda(
            pd.DataFrame({"texto": textos}),
            llm,
            parallel_requests=3,
            batch_size=100,
            checkpoint_path=ckpt,
        )
    assert len(lancadas) == 1
    # A thread ainda não começou, e `join` a recusaria.
    assert saiu.wait(timeout=10)
    assert pagas == []

    retomada, llm_ok = _llm_com_ctrl_c()
    _roda(
        pd.DataFrame({"texto": textos}),
        llm_ok,
        parallel_requests=3,
        batch_size=100,
        checkpoint_path=ckpt,
    )
    assert sorted(retomada) == textos


def test_execucao_nao_espera_as_threads_de_outra_chamada_concorrente():
    """Duas chamadas ao mesmo tempo: a curta termina com a longa em andamento.

    A saída de cada execução espera só as threads do próprio pool. A longa roda
    num thread do usuário, com as linhas presas até a curta voltar.
    """
    prazo = 10.0
    trava = threading.Lock()
    longas = [f"longa{i}" for i in range(3)]
    comecadas: list[str] = []
    terminadas: list[str] = []
    longas_comecaram = threading.Event()
    liberada = threading.Event()

    def llm(texto, *args, **kwargs):
        if texto in longas:
            with trava:
                comecadas.append(texto)
                if len(comecadas) == len(longas):
                    longas_comecaram.set()
            liberada.wait(timeout=prazo)
            with trava:
                terminadas.append(texto)
        return {"data": {"campo1": f"r-{texto}"}, "usage": {}}

    saidas: list[pd.DataFrame] = []

    def roda_longa() -> None:
        saidas.append(
            dataframeit(
                pd.DataFrame({"texto": longas}),
                questions=Modelo,
                prompt="{texto}",
                parallel_requests=3,
            )
        )

    longa = threading.Thread(target=roda_longa)
    with (
        patch("dataframeit.core.call_langchain", side_effect=llm),
        patch("dataframeit.core.validate_provider_dependencies"),
    ):
        try:
            longa.start()
            assert longas_comecaram.wait(timeout=prazo)
            inicio = time.monotonic()
            curta = dataframeit(
                pd.DataFrame({"texto": ["a", "b"]}),
                questions=Modelo,
                prompt="{texto}",
                parallel_requests=2,
            )
            duracao = time.monotonic() - inicio
            with trava:
                terminadas_na_volta = list(terminadas)
        finally:
            liberada.set()
            longa.join(timeout=prazo)

    assert duracao < 2.0
    assert terminadas_na_volta == []
    assert list(curta["campo1"]) == ["r-a", "r-b"]
    assert [list(saida["campo1"]) for saida in saidas] == [[f"r-{t}" for t in longas]]


@pytest.mark.parametrize("paralelo", [1, 3])
def test_ctrl_c_antes_de_terminar_uma_linha_nao_reescreve_o_checkpoint(tmp_path, paralelo):
    """Sem linha registrada desde a última gravação, o arquivo fica como estava."""
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b", "c"]})
    _roda(
        df.copy(),
        _llm_com_ctrl_c()[1],
        model_kwargs={"temperature": 0.5},
        batch_size=10,
        checkpoint_path=ckpt,
    )
    anterior = ckpt.read_bytes()

    def interrompe(*args, **kwargs):
        raise KeyboardInterrupt

    with pytest.warns(UserWarning, match="outra configuração"), pytest.raises(KeyboardInterrupt):
        _roda(
            df.copy(),
            interrompe,
            parallel_requests=paralelo,
            batch_size=10,
            checkpoint_path=ckpt,
        )

    assert ckpt.read_bytes() == anterior


@requer_pthread_kill
@pytest.mark.parametrize("paralelo", [1, 3])
def test_ctrl_c_sem_checkpoint_deixa_as_linhas_pagas_na_entrada_pandas(paralelo):
    df = pd.DataFrame({"texto": [f"t{i}" for i in range(9)]})
    pagas, llm = _llm_com_ctrl_c(na_chamada=5)

    with pytest.raises(KeyboardInterrupt):
        _roda(df, llm, parallel_requests=paralelo)

    assert sorted(df.loc[df["_dataframeit_status"].eq("processed"), "texto"]) == sorted(pagas)


@requer_pthread_kill
def test_ctrl_c_espera_o_on_row_done_em_andamento_e_grava_a_linha(tmp_path):
    """O Ctrl-C chega com o `on_row_done` de uma linha ainda rodando na thread do worker.

    O callback não recebe o KeyboardInterrupt, e a linha já está contada quando
    ele começa: a interrupção espera a thread dele, o callback termina antes de
    a interrupção sair da chamada, e a linha entra no checkpoint. A linha que
    não foi despachada fica pendente.
    """
    textos = ["callback", "ctrl-c", "fila"]
    ckpt = tmp_path / "ckpt.csv"
    callback_comecou = threading.Event()
    encerrando = threading.Event()
    trava = threading.Lock()
    entregues: list[str] = []
    encerra = core._WorkerPool.close

    def encerra_observado(self, *args, **kwargs):
        encerrando.set()
        return encerra(self, *args, **kwargs)

    def llm(texto, *args, **kwargs):
        if texto == "ctrl-c":
            assert callback_comecou.wait(timeout=10)
            ctrl_c()
            # Termina só depois do encerramento, como a linha em andamento.
            assert encerrando.wait(timeout=10)
            time.sleep(0.2)
        return {"data": {"campo1": f"r-{texto}"}, "usage": {}}

    def ao_terminar(resultado):
        if resultado.index == 0:
            callback_comecou.set()
            # Termina depois de a interrupção começar a esperar as threads.
            encerrando.wait(timeout=10)
            time.sleep(0.2)
        with trava:
            entregues.append(textos[resultado.index])

    with (
        patch.object(core._WorkerPool, "close", encerra_observado),
        pytest.raises(KeyboardInterrupt),
    ):
        _roda(
            pd.DataFrame({"texto": textos}),
            llm,
            parallel_requests=2,
            batch_size=100,
            checkpoint_path=ckpt,
            on_row_done=ao_terminar,
        )
    with trava:
        entregues_na_saida = sorted(entregues)

    assert entregues_na_saida == ["callback", "ctrl-c"]
    gravado = pd.read_csv(ckpt)
    status = dict(zip(gravado["texto"], gravado["_dataframeit_status"], strict=True))
    assert status["callback"] == "processed"
    assert status["ctrl-c"] == "processed"
    assert pd.isna(status["fila"])

    retomada, llm_ok = _llm_com_ctrl_c()
    _roda(
        pd.DataFrame({"texto": textos}),
        llm_ok,
        parallel_requests=2,
        batch_size=100,
        checkpoint_path=ckpt,
    )
    assert retomada == ["fila"]


def test_ctrl_c_dentro_do_on_row_done_no_sequencial_grava_a_linha_entregue(tmp_path):
    """No sequencial, o callback roda no thread principal e pode receber o Ctrl-C.

    A linha entregue ao callback já está gravada no DataFrame e contada, e a
    gravação do Ctrl-C a leva, também quando é a primeira linha da execução. A
    retomada não a chama de novo.
    """
    textos = ["a", "b", "c"]
    ckpt = tmp_path / "ckpt.csv"
    pagas, llm = _llm_com_ctrl_c()

    def interrompe(resultado):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _roda(
            pd.DataFrame({"texto": textos}),
            llm,
            batch_size=100,
            checkpoint_path=ckpt,
            on_row_done=interrompe,
        )

    assert pagas == ["a"]
    gravado = pd.read_csv(ckpt)
    assert gravado["_dataframeit_status"].tolist()[0] == "processed"
    assert gravado["_dataframeit_status"].isna().tolist()[1:] == [True, True]

    retomada, llm_ok = _llm_com_ctrl_c()
    _roda(pd.DataFrame({"texto": textos}), llm_ok, batch_size=100, checkpoint_path=ckpt)
    assert retomada == ["b", "c"]


@requer_pthread_kill
@pytest.mark.parametrize("paralelo", [1, 3])
def test_ctrl_c_no_reprocessamento_marca_as_linhas_que_ficaram_com_valor_antigo(tmp_path, paralelo):
    """7 linhas processadas e uma com erro, reprocess_columns e Ctrl-C durante a 3ª chamada.

    Como na interrupção por limite de uso, a linha processada que não foi
    alcançada mantém o valor antigo e ganha a marca em `_error_details`, e a
    linha com erro que ia ser refeita volta a ficar sem status, no DataFrame do
    usuário e no checkpoint. Com batch_size=2, as duas primeiras linhas já
    estão gravadas quando o Ctrl-C chega no sequencial, e só as marcas mudaram
    desde então. No paralelo, as duas linhas que já estavam com os outros
    workers quando o Ctrl-C chegou também terminam: com a 3ª, são até 5
    alcançadas, e as 7 processadas deixam ao menos duas com o valor antigo.
    """
    df = pd.DataFrame(
        {
            "texto": [f"t{i}" for i in range(8)],
            "campo1": ["antigo"] * 7 + [None],
            "_dataframeit_status": ["processed"] * 7 + ["error"],
            "_error_details": [None] * 7 + ["falha"],
        }
    )
    ckpt = tmp_path / "ckpt.csv"
    pagas, llm = _llm_com_ctrl_c(na_chamada=3)

    with pytest.raises(KeyboardInterrupt):
        _roda(
            df,
            llm,
            reprocess_columns=["campo1"],
            parallel_requests=paralelo,
            batch_size=2,
            checkpoint_path=ckpt,
        )

    for saida in (df, pd.read_csv(ckpt)):
        alcancadas = saida["texto"].isin(pagas)
        com_erro = saida["texto"].eq("t7") & ~alcancadas
        antigas = ~alcancadas & ~com_erro
        assert antigas.sum() >= 2
        assert list(saida.loc[alcancadas, "campo1"]) == [
            f"r-{texto}" for texto in saida.loc[alcancadas, "texto"]
        ]
        assert saida.loc[alcancadas, "_error_details"].isna().all()
        assert saida.loc[antigas, "campo1"].eq("antigo").all()
        assert saida.loc[antigas, "_error_details"].eq(core._INTERRUPTED_REPROCESS_DETAIL).all()
        assert saida.loc[~com_erro, "_dataframeit_status"].eq("processed").all()
        assert saida.loc[com_erro, ["_dataframeit_status", "_error_details"]].isna().all(axis=None)
    if paralelo == 1:
        assert pagas == ["t0", "t1"]


@requer_pthread_kill
@pytest.mark.parametrize("paralelo", [1, 3])
def test_ctrl_c_ao_marcar_um_reprocessamento_interrompido_completa_as_marcas(paralelo):
    """A cota acaba na 3ª chamada, e o Ctrl-C chega quando as marcas da interrupção começam."""
    df = pd.DataFrame(
        {
            "texto": [f"t{i}" for i in range(6)],
            "campo1": ["antigo"] * 6,
            "_dataframeit_status": ["processed"] * 6,
        }
    )
    marca = core._mark_unreached
    marcas = []

    def interrompe_a_primeira_e_marca(*args, **kwargs):
        marcas.append(1)
        if len(marcas) == 1:
            ctrl_c()
        return marca(*args, **kwargs)

    _, llm = _llm_que_esgota(2, ProviderUsageLimitError("usage limit"))
    with (
        patch.object(core, "_mark_unreached", interrompe_a_primeira_e_marca),
        pytest.raises(KeyboardInterrupt),
    ):
        _roda(df, llm, reprocess_columns=["campo1"], parallel_requests=paralelo)

    antigas = df["campo1"].eq("antigo")
    assert antigas.sum() >= 1
    assert df.loc[antigas, "_error_details"].eq(core._INTERRUPTED_REPROCESS_DETAIL).all()
    assert df.loc[~antigas, "_error_details"].isna().all()
    assert df["_dataframeit_status"].eq("processed").all()


@requer_pthread_kill
@pytest.mark.parametrize("paralelo", [1, 3])
def test_ctrl_c_deixa_sem_status_a_linha_com_erro_que_ia_ser_refeita(tmp_path, paralelo):
    """resume=False refaz as linhas com erro, e o Ctrl-C chega durante a 3ª chamada.

    Como na interrupção por limite de uso, a linha com erro que não foi
    alcançada volta a ficar sem status, no DataFrame do usuário e no
    checkpoint, e a retomada a refaz.
    """
    textos = [f"t{i}" for i in range(6)]
    df = pd.DataFrame(
        {
            "texto": textos,
            "_dataframeit_status": ["error"] * 6,
            "_error_details": ["falha"] * 6,
        }
    )
    ckpt = tmp_path / "ckpt.csv"
    pagas, llm = _llm_com_ctrl_c(na_chamada=3)

    with pytest.raises(KeyboardInterrupt):
        _roda(
            df, llm, resume=False, parallel_requests=paralelo, batch_size=100, checkpoint_path=ckpt
        )

    for saida in (df, pd.read_csv(ckpt)):
        alcancadas = saida["texto"].isin(pagas)
        assert (~alcancadas).sum() >= 1
        assert saida.loc[alcancadas, "_dataframeit_status"].eq("processed").all()
        assert (
            saida.loc[~alcancadas, ["_dataframeit_status", "_error_details"]].isna().all(axis=None)
        )

    retomada, llm_ok = _llm_com_ctrl_c()
    saida = _roda(pd.DataFrame({"texto": textos}), llm_ok, batch_size=100, checkpoint_path=ckpt)
    assert sorted(retomada) == sorted(set(textos) - set(pagas))
    assert list(saida["campo1"]) == [f"r-{texto}" for texto in textos]


def test_marcas_da_interrupcao_sem_reprocessamento_poupam_a_linha_gravada_pela_execucao():
    """A linha 'processed' que o Ctrl-C alcança antes do registro fica como está.

    Sem reprocess_columns, a linha pendente que aparece 'processed' foi gravada
    por esta execução. A com erro e valor também fica; só a com erro sem valor
    volta a ficar sem status. Sem nada a mudar, as marcas dizem que não mudaram.
    """
    df = pd.DataFrame(
        {
            "campo1": ["novo", "antigo", None, None],
            "_dataframeit_status": ["processed", "error", "error", None],
            "_error_details": [None, "falha", "falha", None],
        },
        dtype=object,
    )
    marca = partial(
        core._mark_unreached,
        df,
        set(),
        to_process=[True] * 4,
        status_col="_dataframeit_status",
        reprocess_columns=None,
        value_columns=["campo1"],
        nan_columns=set(),
    )

    assert marca() is True
    assert df["_dataframeit_status"].tolist() == ["processed", "error", None, None]
    assert df["_error_details"].tolist() == [None, "falha", None, None]
    assert marca() is False


@pytest.mark.parametrize("reprocess_columns", [None, ["campo1"]], ids=["retomada", "reprocesso"])
@pytest.mark.parametrize("paralelo", [1, 3])
def test_interrupcao_marca_as_linhas_com_status_pd_na(paralelo, reprocess_columns):
    """A marca das linhas não alcançadas lê o pd.NA de convert_dtypes como ausente.

    Vale para as duas colunas de controle, o status e o detalhe do erro.
    """
    df = pd.DataFrame(
        {
            "texto": [f"linha{i}" for i in range(6)],
            "campo1": ["antigo"] + [None] * 5,
            "_dataframeit_status": ["processed", "error"] + [None] * 4,
            "_error_details": [None, "falha antiga"] + [None] * 4,
        }
    ).convert_dtypes()
    _, llm = _llm_que_esgota(0, ProviderUsageLimitError("usage limit"))

    with pytest.warns(UserWarning, match=r"interrompida.*usage limit"):
        saida = _roda(
            df, llm, resume=True, reprocess_columns=reprocess_columns, parallel_requests=paralelo
        )

    status = saida["_dataframeit_status"]
    detalhes = saida["_error_details"]
    assert saida["campo1"].iloc[0] == "antigo"
    assert status.iloc[2:].isna().all()
    if reprocess_columns is None:
        # A linha 'error' não estava pendente e fica como estava.
        assert status.iloc[:2].tolist() == ["processed", "error"]
    else:
        # A processada mantém o valor anterior com a marca; a 'error' sem valor
        # volta a ficar sem status.
        assert status.iloc[0] == "processed"
        assert detalhes.iloc[0] == core._INTERRUPTED_REPROCESS_DETAIL
        assert pd.isna(status.iloc[1])


def _laco_paralelo() -> CodeType:
    """O código do laço que despacha as linhas e espera as terminadas no modo paralelo."""
    return next(
        codigo
        for codigo in core._process_rows_parallel.__code__.co_consts
        if isinstance(codigo, CodeType) and codigo.co_name == "wait_rows"
    )


def test_ctrl_c_em_qualquer_passo_da_espera_das_linhas_nao_prende_o_worker(monkeypatch):
    """O Ctrl-C que cai em qualquer passo da espera do laço paralelo sai sem travar o worker.

    Um passo que tomasse o lock do futuro e não o soltasse travaria o worker ao
    gravar o resultado, e a saída esperaria por ele para sempre.
    """
    monkeypatch.setattr(core, "_WAIT_SLICE_SECONDS", 0.001)

    def executa(liberar):
        def llm(texto, *args, **kwargs):
            liberar.wait(timeout=10)
            return {"data": {"campo1": f"r-{texto}"}, "usage": {}}

        _roda(pd.DataFrame({"texto": ["a", "b"]}), llm, parallel_requests=2)

    ctrl_c_em_cada_passo_da_espera(executa, _laco_paralelo())


def test_ctrl_c_em_qualquer_passo_do_despacho_nao_prende_thread():
    """O Ctrl-C que cai em qualquer passo do despacho de uma linha sai sem prender thread.

    O despacho não abre thread. Um `Thread.start` nele, interrompido dentro da
    espera em Python pelo início da thread nova, deixaria tomado o lock que ela
    precisa para marcar o início, e a saída do interpretador a esperaria para
    sempre.
    """

    def executa(_liberar):
        _roda(pd.DataFrame({"texto": ["a", "b"]}), _llm_com_ctrl_c()[1], parallel_requests=2)

    passos = ctrl_c_em_cada_passo_do_despacho(executa, _laco_paralelo())

    assert passos > 0


def test_tarefa_ainda_na_fila_no_fechamento_do_pool_nao_roda():
    """O `close` cancela a tarefa que nenhuma thread tirou da fila; a que já roda termina."""
    comecou = threading.Event()
    liberar = threading.Event()
    chamadas: list[str] = []

    def lenta():
        comecou.set()
        return liberar.wait(timeout=10)

    pool = core._WorkerPool(1, "teste-do-pool")
    pool.start()
    primeira = pool.submit(lenta)
    segunda = pool.submit(chamadas.append, "segunda")
    assert comecou.wait(timeout=10)
    pool.close()
    liberar.set()
    pool.join()

    assert primeira.result(timeout=0) is True
    assert not segunda.done()
    assert chamadas == []


def test_pool_que_nao_fechou_sai_quando_o_thread_principal_termina(monkeypatch):
    """Sem `close`, como depois de um Ctrl-C que o impediu, as threads saem com o thread principal.

    Na saída do interpretador, o thread principal já terminou quando a espera
    pelas threads não daemon começa; a tarefa que ainda estava na fila roda antes.
    Enquanto ele vive, a thread ociosa continua esperando tarefa.
    """
    terminado = threading.Thread(target=lambda: None)
    terminado.start()
    terminado.join()
    principal = threading.main_thread()
    releu = threading.Event()
    vivo = True

    def thread_principal():
        releu.set()
        return principal if vivo else terminado

    monkeypatch.setattr(core.threading, "main_thread", thread_principal)
    liberar = threading.Event()
    chamadas: list[str] = []
    pool = core._WorkerPool(2, "teste-do-pool")
    pool.start()
    primeira = pool.submit(liberar.wait, 10)
    # Uma thread ociosa releu o thread principal, vivo, e segue esperando.
    assert releu.wait(timeout=10)
    vivo = False
    segunda = pool.submit(chamadas.append, "segunda")
    liberar.set()
    pool.join()

    assert primeira.result(timeout=0) is True
    assert segunda.done()
    assert chamadas == ["segunda"]


def test_ctrl_c_na_espera_do_wait_in_slices_fecha_o_pool(monkeypatch):
    """O Ctrl-C que cai na espera em fatias fecha o pool, e o thread dele termina.

    Com o SA_RESTART do polars, o SIGINT não interrompe o `get` com prazo, e o
    interpretador levanta o `KeyboardInterrupt` num passo depois dele. No
    CPython 3.13 e 3.14, levantado na volta de um laço dentro do `try`, ele às
    vezes pula o `finally` da função. O `interrupt_main` faz o mesmo que esse
    SIGINT: marca o Ctrl-C sem interromper a espera em C. A tarefa o dispara
    depois de começar, em momentos que variam para cair em passos diferentes
    da espera.
    """
    monkeypatch.setattr(core, "_WAIT_SLICE_SECONDS", 0.005)
    presos = 0
    for rodada in range(30):
        liberar = threading.Event()

        def tarefa(folga: float, liberar: threading.Event = liberar) -> None:
            time.sleep(folga)
            _thread.interrupt_main()
            liberar.wait(5)

        antes = set(threading.enumerate())
        try:
            with pytest.raises(KeyboardInterrupt):
                core._wait_in_slices("teste-da-espera", tarefa, (rodada % 9) * 0.002)
        finally:
            liberar.set()
        presos += bool(espera_os_threads_novos(antes, 1))

    assert presos == 0


def test_ctrl_c_na_espera_do_laco_paralelo_fecha_o_pool_e_grava_o_checkpoint(tmp_path, monkeypatch):
    """O Ctrl-C que cai na espera do laço paralelo fecha o pool e grava o checkpoint.

    O `interrupt_main` faz o mesmo que o SIGINT com o SA_RESTART do polars:
    marca o Ctrl-C sem interromper a espera com prazo, e o interpretador o
    levanta num passo do laço depois dela. A linha o dispara em momentos que
    variam para cair em passos diferentes do laço. Quase sempre ele cai no
    início de uma função chamada pelo laço, e não no salto de volta: o defeito
    do salto quem pega é `test_salto_de_volta_dos_lacos_do_thread_principal_fica_no_try`.
    """
    monkeypatch.setattr(core, "_WAIT_SLICE_SECONDS", 0.005)
    falhas = []
    for rodada in range(9):
        ckpt = tmp_path / f"ckpt{rodada}.csv"

        def llm(texto, *args, folga=rodada * 0.002, **kwargs):
            if texto == "ctrl-c":
                time.sleep(folga)
                _thread.interrupt_main()
                time.sleep(0.02)
            return {"data": {"campo1": f"r-{texto}"}, "usage": {}}

        antes = set(threading.enumerate())
        with pytest.raises(KeyboardInterrupt):
            _roda(
                pd.DataFrame({"texto": ["a", "ctrl-c"]}),
                llm,
                parallel_requests=2,
                batch_size=100,
                checkpoint_path=ckpt,
            )
        presos = espera_os_threads_novos(antes, 1)
        gravado = pd.read_csv(ckpt) if ckpt.exists() else None
        if presos or gravado is None or gravado["_dataframeit_status"].isna().all():
            falhas.append((rodada, presos, gravado is not None))

    assert falhas == []


def _saltos_de_volta_fora_do_try(codigo: CodeType) -> list[int | None]:
    """Linhas dos saltos de volta de laço que ficam fora do `try` que cobre o início do laço.

    O interpretador levanta o Ctrl-C pendente no salto de volta do laço e procura
    o `except` ou o `finally` na tabela de exceções pelo endereço do salto. No
    CPython 3.13 e 3.14, o compilador às vezes deixa o salto fora de toda faixa
    da tabela, e o Ctrl-C sai da função sem passar pelo `try` que cobre o resto
    do laço. Uma compreensão dentro do laço também conta: a faixa dela cobre o
    início do laço dela e às vezes não o salto, e fora de `try` isso não pula
    nada, mas o teste a acusa.
    """
    bytecode = dis.Bytecode(codigo)
    # A tabela de exceções do `dis` não está no typeshed.
    faixas = bytecode.exception_entries  # ty: ignore[missing-attribute]

    def tratador(endereco: int) -> int | None:
        return next(
            (e.target for e in faixas if e.start <= endereco < e.end),
            None,
        )

    linhas = [
        instrucao.positions.lineno if instrucao.positions else None
        for instrucao in bytecode
        if instrucao.opname == "JUMP_BACKWARD"
        and tratador(instrucao.offset) is None
        and tratador(instrucao.argval) is not None
    ]
    for interno in codigo.co_consts:
        if isinstance(interno, CodeType):
            linhas += _saltos_de_volta_fora_do_try(interno)
    return linhas


@pytest.mark.parametrize(
    "funcao",
    [
        core._process_rows,
        core._process_rows_parallel,
        core._wait_in_slices,
        core._wait_for,
        retry_with_backoff,
    ],
)
def test_salto_de_volta_dos_lacos_do_thread_principal_fica_no_try(funcao):
    """Os laços que o thread principal roda dentro de um `try` têm o salto de volta coberto.

    Sem isso, o Ctrl-C levantado no salto pularia o fechamento do pool e a
    gravação do checkpoint (ver `_saltos_de_volta_fora_do_try`).
    """
    assert _saltos_de_volta_fora_do_try(funcao.__code__) == []
