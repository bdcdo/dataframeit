"""O checkpoint CSV regravado por blocos sai byte a byte igual ao do `to_csv`."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from decimal import Decimal
from enum import Enum
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from dataframeit import _checkpoint_csv, core, dataframeit
from dataframeit._checkpoint_csv import _BLOCK_ROWS, CsvPatcher

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_N = 9 * _BLOCK_ROWS + 7


class _Cor(Enum):
    AZUL = "azul"


def _entrada(n: int = _N) -> pd.DataFrame:
    """Colunas de entrada de tipos variados e três de resposta, ainda vazias."""
    df = pd.DataFrame(
        {
            "texto": [f'linha {i}, com "aspas"\ne quebra é' for i in range(n)],
            "n": range(n),
            "x": [None if i % 3 else i / 7 for i in range(n)],
            "quando": pd.date_range("2020-01-01", periods=n, freq="h"),
            "fuso": pd.date_range("2020-01-01", periods=n, freq="h", tz="UTC"),
            "grupo": pd.Categorical(["a" if i % 2 else "b" for i in range(n)]),
            "nulavel": pd.array([None if i % 4 == 0 else i for i in range(n)], dtype="Int64"),
        }
    )
    for coluna in ("a", "b", "c"):
        df[coluna] = pd.Series([None] * n, dtype=object)
    return df


class _Gravador:
    """Grava pelo `CsvPatcher` e confere o arquivo e o hash com os da gravação inteira."""

    def __init__(self, pasta: Path) -> None:
        self.path = pasta / "ckpt.csv"
        self.inteiro = pasta / "inteiro.csv"
        self.patcher = CsvPatcher()

    def grava(self, df: pd.DataFrame) -> bool:
        """Devolve se a gravação reaproveitou o arquivo anterior."""
        meta: dict[str, Any] = {"signature": "s"}
        with patch.object(core, "_file_hash", wraps=core._file_hash) as hash_do_arquivo:
            core._save_checkpoint(df, self.path, meta, csv_patcher=self.patcher)
        core._save_checkpoint(df, self.inteiro)
        conteudo = self.path.read_bytes()
        assert conteudo == self.inteiro.read_bytes()
        assinatura = json.loads((self.path.parent / "ckpt.csv.dataframeit.json").read_bytes())
        assert assinatura["checkpoint"] == hashlib.sha256(conteudo).hexdigest()
        return hash_do_arquivo.call_count == 0

    def prepara(self, df: pd.DataFrame) -> None:
        """As duas gravações inteiras que vêm antes da primeira por blocos."""
        assert [self.grava(df), self.grava(df)] == [False, False]


@pytest.mark.parametrize("em_ordem", [True, False])
def test_gravacoes_seguidas_saem_iguais_a_do_pandas(tmp_path: Path, *, em_ordem: bool) -> None:
    sorteio = np.random.default_rng(7)
    df = _entrada()
    linhas = list(range(_N))
    if not em_ordem:
        sorteio.shuffle(linhas)
    valores: list[Any] = [
        "texto",
        'a "b", c\r\nd',
        "",
        1,
        2**70,
        1.5,
        1e300,
        float("nan"),
        float("inf"),
        True,
        None,
        ["ação", 1],
        {"k": [None]},
        ("t",),
        _Cor.AZUL,
        dt.date(2026, 1, 2),
        Decimal("1.10"),
        Decimal("NaN"),
    ]
    gravador = _Gravador(tmp_path)
    reusos = []
    lote = 20 if em_ordem else 3
    for inicio in range(0, _N, lote):
        for linha in linhas[inicio : inicio + lote]:
            for coluna in ("a", "b", "c"):
                df.at[linha, coluna] = valores[sorteio.integers(len(valores))]  # noqa: PD008
        reusos.append(gravador.grava(df))

    assert reusos == [False, False] + [True] * (len(reusos) - 2)


@pytest.mark.parametrize("coluna", ["texto", "n", "x", "grupo", "nulavel"])
def test_celula_de_entrada_trocada_durante_a_execucao_chega_ao_arquivo(
    tmp_path: Path, coluna: str
) -> None:
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.prepara(df)
    posicao = df.columns.get_loc(coluna)
    df.iloc[_N - 1, posicao] = df.iloc[4, posicao]
    df.iloc[5, posicao] = df.iloc[1, posicao]

    assert gravador.grava(df)


@pytest.mark.parametrize("coluna", ["quando", "fuso"])
def test_data_de_entrada_trocada_volta_a_gravacao_do_pandas(tmp_path: Path, coluna: str) -> None:
    """Uma hora com microssegundos muda o texto das outras datas da coluna."""
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.prepara(df)
    df.loc[5, coluna] += pd.Timedelta(microseconds=7)

    assert not any(gravador.grava(df) for _ in range(3))


def test_gravacao_sem_mudanca_copia_o_arquivo(tmp_path: Path) -> None:
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.prepara(df)

    assert gravador.grava(df)


def test_arquivo_maior_que_o_pedaco_da_copia(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dataframeit._checkpoint_csv._COPY_BYTES", 100)
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.prepara(df)
    df.loc[70, "a"] = "novo"

    assert gravador.grava(df)


def _edita(path: Path) -> None:
    path.write_text("outra coisa\n")


def _apaga(path: Path) -> None:
    path.unlink()


@pytest.mark.parametrize("mexe", [_edita, _apaga])
def test_arquivo_mexido_por_fora_e_regravado_inteiro(
    tmp_path: Path, mexe: Callable[[Path], None]
) -> None:
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.prepara(df)
    mexe(gravador.path)

    assert not any(gravador.grava(df) for _ in range(3))


@pytest.mark.parametrize("falha", ["encolhe", "leitura"])
def test_arquivo_anterior_que_falha_no_meio_da_copia_e_regravado_inteiro(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, falha: str
) -> None:
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.prepara(df)
    abre = _checkpoint_csv._open_previous

    def abre_e_estraga(path: Path, identity: tuple[int, int, int]) -> object:
        arquivo = abre(path, identity)
        if falha == "encolhe":
            os.truncate(path, 10)
            return arquivo
        leitura = MagicMock(wraps=arquivo)
        leitura.__enter__.return_value = leitura
        leitura.__exit__.side_effect = lambda *_: arquivo.close()
        leitura.read.side_effect = OSError("disco com defeito")
        return leitura

    monkeypatch.setattr(_checkpoint_csv, "_open_previous", abre_e_estraga)

    assert not any(gravador.grava(df) for _ in range(3))


def test_maioria_dos_blocos_trocada_volta_a_gravacao_do_pandas(tmp_path: Path) -> None:
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.prepara(df)
    df.loc[: _N // 2 + _BLOCK_ROWS, "a"] = "novo"

    assert not any(gravador.grava(df) for _ in range(3))


def test_coluna_que_deixa_de_ser_so_de_datas_muda_o_texto_das_ja_gravadas(tmp_path: Path) -> None:
    """Só com meia-noite, o pandas grava a data sem a hora; com um texto ao lado, com ela."""
    df = _entrada()
    meia_noite = pd.Timestamp("2026-01-02").to_pydatetime()
    gravador = _Gravador(tmp_path)
    for inicio, celula in enumerate([meia_noite, meia_noite, "texto", "texto"]):
        celulas = df["a"].tolist()
        celulas[inicio * _BLOCK_ROWS : (inicio + 1) * _BLOCK_ROWS] = [celula] * _BLOCK_ROWS
        df["a"] = pd.Series(celulas, dtype=object)
        assert not gravador.grava(df)


def _coluna_nova(df: pd.DataFrame) -> None:
    df["_trace_a"] = None


def _outro_tipo(df: pd.DataFrame) -> None:
    df["n"] = df["n"].astype(float)


@pytest.mark.parametrize("muda", [_coluna_nova, _outro_tipo])
def test_coluna_nova_ou_de_outro_tipo_volta_a_gravacao_do_pandas(
    tmp_path: Path, muda: Callable[[pd.DataFrame], None]
) -> None:
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.prepara(df)
    muda(df)

    assert not any(gravador.grava(df) for _ in range(3))


@pytest.mark.parametrize(
    "celulas",
    [
        [
            pd.Timestamp("2026-01-02").to_pydatetime(),
            pd.Timestamp("2026-01-02 03:04:05.000006").to_pydatetime(),
        ],
        [pd.Timestamp("2026-01-02").to_pydatetime(), "texto"],
    ],
)
def test_datetime_na_resposta_mantem_a_gravacao_do_pandas(
    tmp_path: Path, celulas: list[object]
) -> None:
    """O pandas formata a coluna de datetime inteira junto, e uma célula muda as outras."""
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.prepara(df)
    reusos = []
    for linha, celula in enumerate(celulas * 2):
        df["a"] = pd.Series(
            [*df["a"].tolist()[:linha], celula, *[None] * (_N - linha - 1)], dtype=object
        )
        reusos.append(gravador.grava(df))

    assert not any(reusos)


def test_coluna_que_a_comparacao_nao_cobre_mantem_a_gravacao_do_pandas(tmp_path: Path) -> None:
    df = _entrada().assign(periodo=pd.period_range("2020-01", periods=_N, freq="M"))
    gravador = _Gravador(tmp_path)

    assert not any(gravador.grava(df) for _ in range(4))


def test_blocos_que_nao_remontam_o_arquivo_mantem_a_gravacao_do_pandas(tmp_path: Path) -> None:
    """Num bloco só de datas sem hora o pandas omite a hora, que o arquivo inteiro traz."""
    quando = pd.Series([pd.Timestamp("2020-01-01")] * (_N - 1) + [pd.Timestamp("2020-01-01 10:00")])
    df = _entrada().assign(quando=quando)
    gravador = _Gravador(tmp_path)

    assert not any(gravador.grava(df) for _ in range(4))


def test_texto_que_o_utf8_recusa_da_o_erro_da_gravacao_inteira(tmp_path: Path) -> None:
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.prepara(df)
    antes = gravador.path.read_bytes()
    df.loc[100, "a"] = "\ud800"
    with pytest.raises(UnicodeEncodeError) as inteira:
        core._save_checkpoint(df, gravador.inteiro)

    with pytest.raises(UnicodeEncodeError) as por_blocos:
        gravador.grava(df)

    assert str(por_blocos.value) == str(inteira.value)
    assert gravador.path.read_bytes() == antes
    df.loc[100, "a"] = "ok"
    assert not gravador.grava(df)


def test_gravacao_que_nao_chegou_ao_fim_e_seguida_de_uma_inteira(tmp_path: Path) -> None:
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.prepara(df)
    df.loc[3, "a"] = "novo"
    with (
        patch.object(core, "_write_checkpoint_signature", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        core._save_checkpoint(df, gravador.path, {}, csv_patcher=gravador.patcher)

    assert [gravador.grava(df), gravador.grava(df)] == [False, True]


class _Resposta(BaseModel):
    resumo: str
    temas: list[str]
    valor: float | None


@pytest.mark.parametrize("parallel_requests", [1, 4])
def test_execucao_grava_o_mesmo_checkpoint_e_ele_e_retomado(
    tmp_path: Path, parallel_requests: int
) -> None:
    chamadas: list[str] = []

    def llm(texto: str, *_args: object, **_kwargs: object) -> dict[str, Any]:
        chamadas.append(texto)
        n = int(texto)
        dados = {"resumo": f"r{n}", "temas": ["á", texto], "valor": n / 4 if n % 2 else None}
        return {"data": dados, "usage": None}

    def roda(nome: str, batch_size: int) -> pd.DataFrame:
        with patch("dataframeit.core.call_langchain", side_effect=llm):
            return dataframeit(
                pd.DataFrame({"texto": [str(i) for i in range(100)]}),
                questions=_Resposta,
                prompt="{texto}",
                batch_size=batch_size,
                checkpoint_path=tmp_path / nome,
                parallel_requests=parallel_requests,
            )

    # Uma gravação só é sempre a do pandas.
    inteira = roda("inteira.csv", 100)
    por_blocos = roda("blocos.csv", 7)

    pd.testing.assert_frame_equal(por_blocos, inteira)
    for sufixo in ("", ".dataframeit.json"):
        assert (tmp_path / f"blocos.csv{sufixo}").read_bytes() == (
            tmp_path / f"inteira.csv{sufixo}"
        ).read_bytes()
    chamadas.clear()
    respostas = list(_Resposta.model_fields)
    retomada = roda("blocos.csv", 7)
    assert retomada[respostas].to_dict("list") == inteira[respostas].to_dict("list")
    assert chamadas == []
