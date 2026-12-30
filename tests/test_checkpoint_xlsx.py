"""O checkpoint XLSX regravado por blocos tem o mesmo conteúdo do gravado inteiro pelo pandas."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from functools import partial
from typing import TYPE_CHECKING, Any
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from dataframeit import _checkpoint_xlsx, core, dataframeit, read_df
from dataframeit._checkpoint_csv import BLOCK_ROWS
from dataframeit._checkpoint_xlsx import XlsxPatcher

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytest.importorskip("openpyxl")

_N = 6 * BLOCK_ROWS + 7


def _entrada(n: int = _N) -> pd.DataFrame:
    """Colunas de entrada de tipos variados e três de resposta, ainda vazias."""
    df = pd.DataFrame(
        {
            "texto": [f'linha {i} <row r="{i}"> & "aspas"\né' for i in range(n)],
            "formula": [f"={i}+1" for i in range(n)],
            "x": [None if i % 3 else i / 7 for i in range(n)],
            "quando": pd.date_range("2020-01-01", periods=n, freq="h"),
            "nulavel": pd.array([None if i % 4 == 0 else i for i in range(n)], dtype="Int64"),
        }
    )
    for coluna in ("a", "b", "c"):
        df[coluna] = pd.Series([None] * n, dtype=object)
    return df


def _inteiro(df: pd.DataFrame, path: Path) -> None:
    """A gravação inteira, pelo writer do pandas, com a fórmula de volta a texto."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False)
        for linha in next(iter(writer.sheets.values())).iter_rows():
            for celula in linha:
                if celula.data_type == "f":
                    celula.data_type = "s"


def _arquivos(path: Path) -> dict[str, bytes]:
    """Os arquivos do zip, menos o que traz a hora da gravação; a leitura confere o CRC de cada um."""
    with ZipFile(path) as arquivo:
        assert arquivo.testzip() is None
        return {
            nome: arquivo.read(nome) for nome in arquivo.namelist() if nome != "docProps/core.xml"
        }


class _Gravador:
    """Grava pelo `XlsxPatcher` e confere os arquivos do zip com os da gravação inteira."""

    def __init__(self, pasta: Path, **campos: Any) -> None:
        self.path = pasta / "ckpt.xlsx"
        self.inteiro = pasta / "inteiro.xlsx"
        self.patcher = XlsxPatcher()
        self.campos = campos

    def grava(self, df: pd.DataFrame) -> bool:
        """Devolve se a gravação reaproveitou os blocos da anterior."""
        with patch.object(_checkpoint_xlsx, "_pieces", wraps=_checkpoint_xlsx._pieces) as inteira:
            core._save_checkpoint(df, self.path, xlsx_patcher=self.patcher, **self.campos)
        celulas = {f"{nome[:-7]}_columns": valor for nome, valor in self.campos.items()}
        _inteiro(core._structures_as_json(df, text_file=True, **celulas), self.inteiro)
        assert _arquivos(self.path) == _arquivos(self.inteiro)
        return inteira.call_count == 0


def _preenche(df: pd.DataFrame, coluna: str, valores: dict[int, object]) -> None:
    for linha, valor in valores.items():
        df.at[linha, coluna] = valor  # noqa: PD008


@pytest.mark.parametrize("em_ordem", [True, False])
def test_gravacoes_seguidas_tem_o_xml_da_gravacao_inteira(
    tmp_path: Path, *, em_ordem: bool
) -> None:
    sorteio = np.random.default_rng(7)
    df = _entrada()
    linhas = list(range(_N))
    if not em_ordem:
        sorteio.shuffle(linhas)
    valores: list[Any] = [
        "texto",
        "=1+1",
        " espaço <row r='3'> ]]> ",
        "",
        1,
        2**70,
        1.5,
        float("nan"),
        True,
        None,
        ["ação", 1],
        {"k": [None]},
        dt.date(2026, 1, 2),
    ]
    # Uma data na primeira gravação, para o formato dela já estar na planilha.
    _preenche(df, "a", {linhas[0]: dt.date(2026, 1, 1)})
    gravador = _Gravador(tmp_path)
    reusos = [gravador.grava(df)]
    lote = 20 if em_ordem else 2
    for inicio in range(1, _N, lote):
        for linha in linhas[inicio : inicio + lote]:
            for coluna in ("a", "b", "c"):
                _preenche(df, coluna, {linha: valores[sorteio.integers(len(valores))]})
        reusos.append(gravador.grava(df))

    assert reusos == [False] + [True] * (len(reusos) - 1)


@pytest.mark.parametrize("coluna", ["texto", "formula", "x", "nulavel"])
def test_celula_de_entrada_trocada_durante_a_execucao_chega_ao_arquivo(
    tmp_path: Path, coluna: str
) -> None:
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.grava(df)
    posicao = df.columns.get_loc(coluna)
    df.iloc[_N - 1, posicao] = df.iloc[4, posicao]
    df.iloc[5, posicao] = df.iloc[1, posicao]

    assert gravador.grava(df)


def test_bloco_sem_data_mantem_o_numero_dos_formatos(tmp_path: Path) -> None:
    """O bloco só com datetime numeraria o formato dele como o da data, que vem antes na tabela."""
    df = _entrada()[["texto", "a", "quando", "b"]]
    df.loc[: BLOCK_ROWS + 3, "quando"] = pd.NaT
    _preenche(df, "a", {2: dt.date(2026, 1, 1)})
    gravador = _Gravador(tmp_path)
    gravador.grava(df)
    _preenche(df, "b", {_N - 1: dt.date(2026, 1, 3), BLOCK_ROWS: "sem data nenhuma no bloco"})

    assert gravador.grava(df)


def test_primeira_data_regrava_a_planilha_inteira(tmp_path: Path) -> None:
    df = _entrada()[["texto", "a"]]
    gravador = _Gravador(tmp_path)
    _preenche(df, "a", {0: "x"})
    gravador.grava(df)
    _preenche(df, "a", {40: dt.date(2026, 1, 1)})
    assert not gravador.grava(df)
    _preenche(df, "a", {41: dt.date(2026, 1, 2)})
    assert gravador.grava(df)
    _preenche(df, "a", {80: "bloco sem data"})
    assert gravador.grava(df)


@pytest.mark.parametrize(
    ("valor", "campos", "reusa"),
    [
        (Decimal("1.10"), {"decimal_fields": {"a"}}, True),
        (Decimal("NaN"), {"decimal_fields": {"a"}}, False),
        (Decimal("1.10"), {}, False),
    ],
    ids=["decimal-em-texto", "decimal-nan", "decimal-em-numero"],
)
def test_valor_que_depende_do_resto_da_coluna(
    tmp_path: Path, valor: object, campos: dict[str, Any], *, reusa: bool
) -> None:
    df = _entrada()
    gravador = _Gravador(tmp_path, **campos)
    gravador.grava(df)
    _preenche(df, "a", {3: valor})

    assert gravador.grava(df) is reusa


def test_decimal_nan_leva_a_texto_os_decimais_dos_outros_blocos(tmp_path: Path) -> None:
    df = _entrada()
    _preenche(df, "a", {0: Decimal("1.10")})
    gravador = _Gravador(tmp_path)
    gravador.grava(df)
    _preenche(df, "a", {_N - 1: Decimal("NaN")})

    assert not gravador.grava(df)


def test_saida_do_ultimo_decimal_nan_devolve_os_decimais_a_forma_de_antes(tmp_path: Path) -> None:
    df = _entrada()
    _preenche(df, "a", {0: Decimal("NaN"), _N - 1: Decimal("1.10")})
    gravador = _Gravador(tmp_path)
    gravador.grava(df)
    _preenche(df, "a", {0: 7})

    assert not gravador.grava(df)


def test_mudanca_grande_ou_de_colunas_regrava_e_volta_a_reaproveitar(tmp_path: Path) -> None:
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.grava(df)
    df["a"] = pd.Series([f"v{i}" for i in range(_N)], dtype=object)
    assert not gravador.grava(df)
    df["nova"] = None
    assert not gravador.grava(df)
    _preenche(df, "nova", {0: "x"})
    assert gravador.grava(df)


def test_coluna_que_nao_se_compara_e_sempre_regravada(tmp_path: Path) -> None:
    df = _entrada(3)
    df["periodo"] = pd.period_range("2020-01", periods=3, freq="M")
    gravador = _Gravador(tmp_path)

    assert not any(gravador.grava(df) for _ in range(3))


def test_gravacao_que_falha_nao_estraga_a_seguinte(tmp_path: Path) -> None:
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.grava(df)
    _preenche(df, "a", {3: "controle \x01"})
    with pytest.raises(Exception, match="cannot be used in worksheets"):
        gravador.grava(df)
    _preenche(df, "a", {3: "sem controle"})
    assert not gravador.grava(df)
    _preenche(df, "a", {4: "x"})
    with (
        patch.object(_checkpoint_xlsx, "_write_zip", side_effect=OSError("disco cheio")),
        pytest.raises(OSError, match="disco cheio"),
    ):
        gravador.grava(df)
    assert not gravador.grava(df)


@pytest.mark.parametrize("n", [0, 1, BLOCK_ROWS, BLOCK_ROWS + 1])
def test_tamanhos_na_borda_do_bloco(tmp_path: Path, n: int) -> None:
    df = _entrada(n)
    gravador = _Gravador(tmp_path)
    gravador.grava(df)

    assert gravador.grava(df)


@pytest.mark.parametrize(
    "valor",
    [
        dt.datetime(2026, 1, 2, 3, 4),  # noqa: DTZ001 (o XLSX não tem fuso)
        pd.Timestamp("2026-01-02 03:04"),
        dt.timedelta(hours=3),
        pd.Timedelta("3h"),
    ],
    ids=lambda valor: type(valor).__name__,
)
def test_data_com_hora_e_duracao_nas_respostas(tmp_path: Path, valor: object) -> None:
    """O formato novo pede a gravação inteira, e os blocos seguintes o reaproveitam."""
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.grava(df)

    _preenche(df, "a", {0: pd.NaT, 3: valor})
    gravador.grava(df)
    _preenche(df, "a", {80: valor, 81: pd.NaT})
    assert gravador.grava(df)


class _Resposta(BaseModel):
    tema: str
    data: dt.date | None
    itens: list[str]


@pytest.mark.parametrize("workers", [1, 4])
def test_execucao_reaproveita_os_blocos_e_a_retomada_le_o_arquivo(
    tmp_path: Path, workers: int
) -> None:
    entrada = pd.DataFrame({"texto": [f"=decisão {i}" for i in range(_N)]})
    ckpt = tmp_path / "ckpt.xlsx"

    def responde(texto: str, *_args: object, **_kwargs: object) -> dict[str, Any]:
        numero = int(texto.rsplit(" ", 1)[1])
        data = None if numero % 5 == 0 else dt.date(2026, 1, 1 + numero % 28)
        return {"data": {"tema": f"t{numero}", "data": data, "itens": [str(numero)]}, "usage": None}

    executa: Callable[[], pd.DataFrame] = partial(
        dataframeit,
        entrada,
        _Resposta,
        "Extraia",
        text_column="texto",
        batch_size=10,
        checkpoint_path=ckpt,
        parallel_requests=workers,
    )
    with (
        patch("dataframeit.core.call_langchain", side_effect=responde),
        patch.object(_checkpoint_xlsx, "_pieces", wraps=_checkpoint_xlsx._pieces) as inteira,
    ):
        saida = executa()

    # Com 4 workers, a primeira data pode chegar só na segunda gravação.
    assert inteira.call_count <= 2
    pd.testing.assert_frame_equal(executa(), saida)
    assert read_df(ckpt, _Resposta)["itens"].tolist() == saida["itens"].tolist()
