"""O checkpoint XLSX regravado por blocos tem o mesmo conteúdo do gravado inteiro pelo pandas."""

from __future__ import annotations

import datetime as dt
from contextlib import nullcontext
from decimal import Decimal
from enum import Enum
from functools import partial
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any, Literal, Union
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from auxiliares_de_execucao import roda_com_llm
from pydantic import BaseModel, Field, create_model

from dataframeit import _checkpoint_xlsx, core, dataframeit, read_df
from dataframeit._checkpoint_csv import BLOCK_ROWS
from dataframeit._checkpoint_xlsx import XlsxPatcher

if TYPE_CHECKING:
    from collections.abc import Callable

pytest.importorskip("openpyxl")

_N = 6 * BLOCK_ROWS + 7
_CONTROLES = [chr(codigo) for codigo in range(32) if chr(codigo) not in "\t\n\r"]
_ILEGAIS = [*_CONTROLES, "\ud800", "\udfff", "\ufffe", "\uffff"]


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
    """A gravação inteira, pelo writer do pandas, com a fórmula e o código de erro de volta a texto."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False)
        for linha in next(iter(writer.sheets.values())).iter_rows():
            for celula in linha:
                if celula.data_type in {"f", "e"}:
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

    @staticmethod
    def legivel(df: pd.DataFrame) -> pd.DataFrame:
        """O DataFrame sem os caracteres que o XLSX não aceita, trocados pelo teste."""
        troca = str.maketrans(dict.fromkeys(_ILEGAIS, " "))
        out = df.map(lambda valor: valor.translate(troca) if isinstance(valor, str) else valor)
        return out.set_axis([nome.translate(troca) for nome in df.columns], axis=1)

    def grava(self, df: pd.DataFrame, gravado: pd.DataFrame | None = None) -> bool:
        """Devolve se a gravação reaproveitou os blocos da anterior.

        `gravado` é o DataFrame com as células como o arquivo as guarda, quando não são as de `df`.
        """
        with patch.object(_checkpoint_xlsx, "_pieces", wraps=_checkpoint_xlsx._pieces) as inteira:
            core._save_checkpoint(df, self.path, xlsx_patcher=self.patcher, **self.campos)
        celulas = {f"{nome[:-7]}_columns": valor for nome, valor in self.campos.items()}
        esperado = core._structures_as_json(
            self.legivel(df if gravado is None else gravado), text_file=True, **celulas
        )
        _inteiro(esperado, self.inteiro)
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
    _preenche(df, "a", {3: 10**400})
    with pytest.raises(OverflowError):
        gravador.grava(df)
    _preenche(df, "a", {3: "cabe"})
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
    ],
    ids=lambda valor: type(valor).__name__,
)
def test_data_com_hora_nas_respostas(tmp_path: Path, valor: object) -> None:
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


@pytest.mark.parametrize("caractere", _ILEGAIS, ids=ascii)
def test_caractere_que_o_xlsx_nao_aceita_vira_espaco(tmp_path: Path, caractere: str) -> None:
    """Na gravação inteira e na por blocos, em coluna de objetos, de texto e no nome da coluna."""
    df = _entrada()[["texto", "a", "b"]]
    # O texto e os nomes guardados pelo pyarrow não aceitam o surrogate solto.
    df["texto"] = df["texto"].astype(pd.StringDtype("python"))
    df["nome"] = "x"
    df.columns = pd.Index([*df.columns[:-1], f"no{caractere}me"], dtype=object)
    df.loc[1, "texto"] = f"x{caractere}y"
    _preenche(df, "a", {0: f"{caractere}inteira"})
    original = df.copy()
    gravador = _Gravador(tmp_path)

    gravador.grava(df)
    pd.testing.assert_frame_equal(df, original)
    _preenche(df, "a", {40: f"bloco{caractere}"})
    assert gravador.grava(df)
    lido = pd.read_excel(gravador.path)

    assert lido.loc[1, "texto"] == "x y"
    assert lido.loc[[0, 40], "a"].tolist() == [" inteira", "bloco "]
    assert list(lido.columns) == ["texto", "a", "b", "no me"]


def test_caractere_de_controle_em_coluna_de_categoria(tmp_path: Path) -> None:
    df = _entrada()[["a"]]
    # As duas categorias viram o mesmo texto.
    df["categoria"] = pd.Categorical(["c\x02", "c\x0b", None] * (_N // 3) + ["c "] * (_N % 3))
    gravador = _Gravador(tmp_path)
    gravador.grava(df)
    _preenche(df, "a", {40: "bloco"})

    assert gravador.grava(df)
    assert pd.read_excel(gravador.path)["categoria"].dropna().unique().tolist() == ["c "]


@pytest.mark.parametrize("caractere", ["\x02", "\ufffe"], ids=ascii)
def test_caractere_dentro_de_valor_aninhado_grava_json_legivel(
    tmp_path: Path, caractere: str
) -> None:
    """O JSON escapa o caractere de controle, que volta como era; os demais viram espaço."""
    df = _entrada()
    _preenche(df, "a", {0: [f"x{caractere}y"], 1: {f"k{caractere}": 1}})
    path = tmp_path / "ckpt.xlsx"
    core._save_checkpoint(df, path)
    esperado = caractere if caractere == "\x02" else " "

    assert read_df(path)["a"].tolist()[:2] == [[f"x{esperado}y"], {f"k{esperado}": 1}]


class _Livre(BaseModel):
    tema: str
    misto: Union[int, str]
    solto: Any
    itens: list[str]


def _executa(  # noqa: PLR0913 (as opções que os testes variam)
    entrada: pd.DataFrame,
    ckpt: Path,
    responde: Callable[..., dict[str, Any]],
    *,
    modelo: type[BaseModel] = _Livre,
    workers: int = 1,
    coluna: str = "texto",
) -> tuple[pd.DataFrame, int]:
    """A saída e o número de chamadas ao LLM simulado."""
    llm = Mock(side_effect=responde)
    # A execução preenche o DataFrame do pandas no lugar, e a retomada parte do original.
    saida = roda_com_llm(
        entrada,
        llm,
        modelo,
        prompt="Extraia",
        copiar=True,
        text_column=coluna,
        batch_size=5,
        checkpoint_path=ckpt,
        parallel_requests=workers,
        max_retries=1,
    )
    return saida, llm.call_count


def _resposta(texto: str, *_args: object, **_kwargs: object) -> dict[str, Any]:
    dados = {"tema": "t", "misto": "m", "solto": "s", "itens": ["i"]}
    if texto == "decisão 3":
        dados = {
            "tema": "a\x0bb",
            "misto": "\x0b123",
            "solto": "\x0b[1, 2]",
            "itens": ["a\x0bb"],
        }
    return {"data": dados, "usage": None}


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("onde", ["entrada", "resposta"])
def test_execucao_interrompida_retoma_do_xlsx_apesar_do_caractere(
    tmp_path: Path, workers: int, onde: str
) -> None:
    textos = [f"decisão {i}" for i in range(20)]
    if onde == "entrada":
        textos[1], textos[3] = "x\x02y", "outra"
    entrada = pd.DataFrame({"texto": textos})
    ckpt = tmp_path / "ckpt.xlsx"

    def cai(texto: str, *_args: object, **_kwargs: object) -> dict[str, Any]:
        if texto == "decisão 19":
            raise KeyboardInterrupt
        return _resposta(texto)

    with (
        pytest.warns(UserWarning, match="grava um espaço no lugar") as avisos,
        pytest.raises(KeyboardInterrupt),
    ):
        _executa(entrada, ckpt, cai, workers=workers)
    assert len(avisos) == 1
    parcial = read_df(ckpt, _Livre)
    # As linhas que ainda corriam nos outros workers podem ter ficado de fora.
    pendentes = int(parcial["_dataframeit_status"].isna().sum())
    assert 1 <= pendentes <= workers

    # A resposta relida já traz o espaço, e só o texto da entrada volta a ser trocado.
    com_aviso = pytest.warns(UserWarning, match="grava um espaço no lugar")
    with com_aviso if onde == "entrada" else nullcontext():
        saida, chamadas = _executa(entrada, ckpt, _resposta, workers=workers)
    assert chamadas == pendentes
    assert saida["texto"].tolist() == textos
    if onde == "resposta":
        assert saida.loc[3, ["tema", "misto", "solto"]].tolist() == ["a b", " 123", " [1, 2]"]
        assert saida.loc[3, "itens"] == ["a\x0bb"]

    # O checkpoint relido também serve de entrada, sem refazer a linha paga.
    relida, chamadas = _executa(parcial, tmp_path / "outro.xlsx", _resposta, workers=workers)
    assert chamadas == pendentes
    assert relida["tema"].tolist() == saida["tema"].tolist()


def test_saida_da_execucao_mantem_a_resposta_original(tmp_path: Path) -> None:
    entrada = pd.DataFrame({"texto": ["decisão 3"]})
    with pytest.warns(UserWarning, match=r"nas colunas \['misto', 'solto', 'tema'\]"):
        saida, _ = _executa(entrada, tmp_path / "c.xlsx", _resposta)

    assert saida.loc[0, ["tema", "misto", "solto"]].tolist() == ["a\x0bb", "\x0b123", "\x0b[1, 2]"]


def test_erro_com_caractere_de_controle_chega_ao_arquivo(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt.xlsx"

    def falha(*_args: object, **_kwargs: object) -> dict[str, Any]:
        msg = "resposta \x02 inválida"
        raise ValueError(msg)

    with (
        pytest.warns(UserWarning, match=r"nas colunas \['_error_details'\]"),
        pytest.warns(UserWarning, match="inválida"),
    ):
        _executa(pd.DataFrame({"texto": ["a"]}), ckpt, falha)

    assert "resposta   inválida" in read_df(ckpt).loc[0, "_error_details"]


def test_retomada_reconhece_a_coluna_de_nome_trocado(tmp_path: Path) -> None:
    modelo = create_model("Modelo", **{"te\x02ma": (str, ...)})
    entrada = pd.DataFrame({"te\x02xto": ["a", "b"], "ou\x02tra": [1, 2], 7: [3, 4]})
    ckpt = tmp_path / "ckpt.xlsx"

    def responde(*_args: object, **_kwargs: object) -> dict[str, Any]:
        return {"data": {"te\x02ma": "t"}, "usage": None}

    opcoes: dict[str, Any] = {"modelo": modelo, "coluna": "te\x02xto"}
    with pytest.warns(UserWarning, match="grava um espaço no lugar"):
        saida, _ = _executa(entrada, ckpt, responde, **opcoes)
    retomada, chamadas = _executa(entrada, ckpt, responde, **opcoes)

    assert chamadas == 0
    assert list(retomada.columns) == list(saida.columns)
    assert retomada["te\x02ma"].tolist() == ["t", "t"]


def test_original_retoma_o_checkpoint_continuado_a_partir_do_relido(tmp_path: Path) -> None:
    entrada = pd.DataFrame({"texto": ["a\x02", "b", "cai", "d"]})
    ckpt = tmp_path / "ckpt.xlsx"

    def cai(texto: str, *_args: object, **_kwargs: object) -> dict[str, Any]:
        if texto == "cai":
            raise KeyboardInterrupt
        return _resposta(texto)

    with (
        pytest.warns(UserWarning, match="grava um espaço no lugar"),
        pytest.raises(KeyboardInterrupt),
    ):
        _executa(entrada, ckpt, cai)
    with pytest.raises(KeyboardInterrupt):
        _executa(read_df(ckpt, _Livre), ckpt, cai)
    with pytest.warns(UserWarning, match="grava um espaço no lugar"):
        _, chamadas = _executa(entrada, ckpt, _resposta)

    assert chamadas == 2


class _Marco(Enum):
    INICIO = dt.datetime(2026, 1, 2, tzinfo=dt.UTC)


_BRASILIA = dt.timezone(dt.timedelta(hours=-3))
# O tipo do campo, a resposta e a célula que o arquivo guarda no lugar dela.
_GUARDADOS_EM_TEXTO = [
    pytest.param(
        dt.datetime,
        dt.datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=_BRASILIA),
        "2026-01-02 03:04:05.123456-03:00",
        id="data-hora-com-fuso",
    ),
    pytest.param(
        dt.datetime,
        pd.Timestamp("2026-01-02 03:04", tz="America/Sao_Paulo"),
        "2026-01-02 03:04:00-03:00",
        id="timestamp-com-fuso",
    ),
    pytest.param(dt.time, dt.time(3, 4, 5, tzinfo=dt.UTC), "03:04:05+00:00", id="hora-com-fuso"),
    pytest.param(
        dt.timedelta, dt.timedelta(days=400, seconds=3), "400 days, 0:00:03", id="duracao"
    ),
    pytest.param(dt.timedelta, pd.Timedelta("3h"), "3:00:00", id="duracao-do-pandas"),
    pytest.param(dt.date, dt.date(1899, 12, 30), "1899-12-30", id="data-na-origem"),
    pytest.param(dt.date, dt.date(1899, 12, 31), "1899-12-31", id="data-depois-da-origem"),
    pytest.param(
        dt.datetime,
        dt.datetime(1899, 12, 31, 5),  # noqa: DTZ001
        "1899-12-31 05:00:00",
        id="data-hora-na-origem",
    ),
    pytest.param(str, "#DIV/0!", "#DIV/0!", id="codigo-de-erro"),
    pytest.param(str, "#N/A", "#N/A", id="codigo-de-ausencia"),
]


@pytest.mark.parametrize(
    ("valor", "texto"),
    [
        pytest.param(valor, texto, id=caso.id)
        for caso in _GUARDADOS_EM_TEXTO
        for _, valor, texto in [caso.values]  # noqa: PD011 (os argumentos do caso)
    ],
)
def test_valor_guardado_em_texto_na_gravacao_inteira_e_na_por_blocos(
    tmp_path: Path, valor: object, texto: str
) -> None:
    df = _entrada()
    _preenche(df, "a", {0: valor, 1: dt.date(2026, 1, 1)})
    gravado = df.copy()
    _preenche(gravado, "a", {0: texto})
    gravador = _Gravador(tmp_path)
    gravador.grava(df, gravado)
    for linha in (2, _N - 1):
        _preenche(df, "a", {linha: valor})
        _preenche(gravado, "a", {linha: texto})
        assert gravador.grava(df, gravado)

    cru = pd.read_excel(gravador.path, dtype=str, na_filter=False)
    assert cru.loc[[0, 2, _N - 1], "a"].tolist() == [texto] * 3


def _executa_e_retoma(ckpt: Path, tipo: Any, valor: object) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A saída de uma execução direta e a da retomada de outra que caiu na última linha.

    O checkpoint da que caiu tem a gravação inteira e as por blocos, e a
    retomada só pode chamar o LLM pela linha que faltou.
    """
    modelo = create_model("Modelo", c=(tipo, ...))
    entrada = pd.DataFrame({"texto": [f"linha {i}" for i in range(12)]})
    caiu = False

    def responde(texto: str, *_args: object, **_kwargs: object) -> dict[str, Any]:
        nonlocal caiu
        if texto == "linha 11" and not caiu:
            caiu = True
            raise KeyboardInterrupt
        return {"data": {"c": valor}, "usage": None}

    with pytest.raises(KeyboardInterrupt):
        _executa(entrada, ckpt, responde, modelo=modelo)
    retomada, chamadas = _executa(entrada, ckpt, responde, modelo=modelo)
    assert chamadas == 1
    direta, _ = _executa(entrada, ckpt.with_name("outro.xlsx"), responde, modelo=modelo)
    return direta, retomada


@pytest.mark.parametrize(
    ("tipo", "valor"),
    [
        *(
            pytest.param(tipo, valor, id=caso.id)
            for caso in _GUARDADOS_EM_TEXTO
            for tipo, valor, _ in [caso.values]  # noqa: PD011 (os argumentos do caso)
        ),
        pytest.param(PurePosixPath, PurePosixPath("a/b"), id="caminho"),
        pytest.param(str, "a\r\nb\rc", id="retorno-de-carro"),
        pytest.param(str, "x" * 32_767, id="texto-no-limite"),
        pytest.param(Union[int, str], "#DIV/0!", id="codigo-de-erro-em-uniao"),
        pytest.param(Any, "#DIV/0!", id="codigo-de-erro-em-any"),
        pytest.param(dt.timedelta | None, dt.timedelta(hours=3), id="duracao-opcional"),
        pytest.param(
            list[dt.datetime], [dt.datetime(2026, 1, 2, tzinfo=_BRASILIA)], id="fuso-em-lista"
        ),
        pytest.param(list[dt.timedelta], [dt.timedelta(hours=3)], id="duracao-em-lista"),
        pytest.param(list[str], ["#N/A", "a\rb", "\x02"], id="texto-em-lista"),
        pytest.param(int, 2**53, id="inteiro-no-limite"),
        pytest.param(
            Annotated[dt.datetime, Field(strict=True)],
            dt.datetime(2026, 1, 2, tzinfo=_BRASILIA),
            id="fuso-em-campo-estrito",
        ),
    ],
)
def test_retomada_devolve_a_resposta_sem_outra_chamada(
    tmp_path: Path, tipo: Any, valor: object
) -> None:
    direta, retomada = _executa_e_retoma(tmp_path / "ckpt.xlsx", tipo, valor)

    assert retomada["c"].tolist() == direta["c"].tolist() == [valor] * 12
    if isinstance(valor, dt.datetime):
        assert {lida.utcoffset() for lida in retomada["c"]} == {valor.utcoffset()}


@pytest.mark.parametrize("categoria", [False, True])
def test_colunas_de_entrada_com_fuso_e_duracao_nao_impedem_a_gravacao(
    tmp_path: Path, *, categoria: bool
) -> None:
    df = _entrada()
    df["fuso"] = pd.date_range("2026-01-01", periods=_N, tz="America/Sao_Paulo")
    df["duracao"] = pd.to_timedelta(range(_N), unit="h")
    df.loc[1, ["fuso", "duracao"]] = pd.NaT
    if categoria:
        df = df.astype({"fuso": "category", "duracao": "category"})
    original = df.copy()
    gravado = df.astype({"fuso": object, "duracao": object})
    for linha in set(range(_N)) - {1}:
        duracao = df.loc[linha, "duracao"].to_pytimedelta()
        _preenche(gravado, "fuso", {linha: str(df.loc[linha, "fuso"])})
        _preenche(gravado, "duracao", {linha: str(duracao)})
    gravador = _Gravador(tmp_path)

    gravador.grava(df, gravado)
    pd.testing.assert_frame_equal(df, original)
    _preenche(df, "a", {40: "bloco"})
    _preenche(gravado, "a", {40: "bloco"})
    assert gravador.grava(df, gravado)
    assert pd.read_excel(gravador.path).loc[0, "fuso"] == "2026-01-01 00:00:00-03:00"


def test_coluna_de_datas_com_a_origem_do_xlsx_a_guarda_em_texto(tmp_path: Path) -> None:
    df = _entrada()
    df["quando"] = df["quando"].astype("datetime64[us]")
    df.loc[[0, 40], "quando"] = pd.Timestamp("1899-12-30")
    gravado = df.astype({"quando": object})
    _preenche(gravado, "quando", dict.fromkeys([0, 40], "1899-12-30 00:00:00"))
    gravador = _Gravador(tmp_path)
    gravador.grava(df, gravado)
    for linha in (3, 80):
        _preenche(df, "a", {linha: "bloco"})
        _preenche(gravado, "a", {linha: "bloco"})
        assert gravador.grava(df, gravado)

    assert pd.read_excel(gravador.path).loc[40, "quando"] == "1899-12-30 00:00:00"


def test_objeto_que_vira_texto_perde_so_o_caractere_de_controle(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match=r"espaço no lugar .* nas colunas \['c'\]"):
        direta, retomada = _executa_e_retoma(
            tmp_path / "ckpt.xlsx", PurePosixPath, PurePosixPath("a\x0bb")
        )

    assert direta.loc[0, "c"] == PurePosixPath("a\x0bb")
    assert retomada.loc[0, "c"] == PurePosixPath("a b")


@pytest.mark.parametrize("tipo", [str, str | None, Any, PurePosixPath])
def test_texto_longo_e_cortado_com_um_aviso_so(tmp_path: Path, tipo: Any) -> None:
    longo: Any = "x" * 40_000
    if tipo is PurePosixPath:
        longo = PurePosixPath(longo)
    with pytest.warns(UserWarning, match="Excel") as avisos:
        direta, retomada = _executa_e_retoma(tmp_path / "ckpt.xlsx", tipo, longo)

    # Um por execução: a que caiu, a retomada, pela linha que faltava, e a direta.
    assert len(avisos) == 3
    for aviso in avisos:
        assert "nas colunas ['c']" in str(aviso.message)
        assert ".parquet ou .csv" in str(aviso.message)
    assert direta["c"].tolist() == [longo] * 12
    assert [str(valor) for valor in retomada["c"]] == ["x" * 32_767] * 11 + [str(longo)]


def test_texto_longo_cortado_por_blocos_e_igual_ao_da_gravacao_inteira(tmp_path: Path) -> None:
    df = _entrada()
    longos = {"a": "x" * 32_768, "b": ["y" * 20_000] * 2, "texto": "z" * 40_000}
    gravado = df.copy()
    gravador = _Gravador(tmp_path)
    gravador.grava(df)
    assert not gravador.patcher.losses.cut
    for coluna, longo in longos.items():
        _preenche(df, coluna, {40: longo})
        inteiro = str(core._structure_as_json(longo))
        _preenche(gravado, coluna, {40: inteiro[:32_767]})

    assert gravador.grava(df, gravado)
    assert gravador.patcher.losses.cut == {"a", "b", "texto"}


def test_estrutura_cortada_e_recusada_na_retomada(tmp_path: Path) -> None:
    with (
        pytest.warns(UserWarning, match="corta o texto"),
        pytest.raises(ValueError, match=r"campos incompatíveis \['c'\]"),
    ):
        _executa_e_retoma(tmp_path / "ckpt.xlsx", list[str], ["x" * 20_000] * 2)


def test_texto_longo_da_entrada_retoma_do_original_e_nao_do_relido(tmp_path: Path) -> None:
    """O hash é o do texto inteiro: o relido, cortado, é outra entrada."""
    entrada = pd.DataFrame({"texto": ["a" * 40_000, "b"]})
    ckpt = tmp_path / "ckpt.xlsx"
    with pytest.warns(UserWarning, match=r"corta o texto .* nas colunas \['texto'\]"):
        saida, _ = _executa(entrada, ckpt, _resposta)
    relida = read_df(ckpt)[["texto"]]

    retomada, chamadas = _executa(entrada, ckpt, _resposta)
    assert chamadas == 0
    assert retomada["texto"].tolist() == entrada["texto"].tolist()
    assert retomada["tema"].tolist() == saida["tema"].tolist()
    with pytest.warns(UserWarning, match="foi gravado para outra entrada"):
        _, chamadas = _executa(relida, ckpt, _resposta)
    assert chamadas == 2


def test_inteiro_acima_do_double_volta_arredondado_com_aviso(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match=r"arredonda o inteiro .* nas colunas \['c'\]"):
        direta, retomada = _executa_e_retoma(tmp_path / "ckpt.xlsx", int, 2**53 + 1)

    assert direta["c"].tolist() == [2**53 + 1] * 12
    assert retomada.loc[0, "c"] == 2**53


@pytest.mark.parametrize("valor", [2**60, 10**17, -(2**53)])
def test_inteiro_grande_que_o_arquivo_guarda_exato_nao_avisa(tmp_path: Path, valor: int) -> None:
    _, retomada = _executa_e_retoma(tmp_path / "ckpt.xlsx", int, valor)

    assert retomada["c"].tolist() == [valor] * 12


def test_inteiro_arredondado_em_coluna_de_entrada_tambem_e_acusado(tmp_path: Path) -> None:
    patcher = XlsxPatcher()
    df = pd.DataFrame({"id": [2**53 + 1], "nulavel": pd.array([2**53 + 1], dtype="Int64")})
    core._save_checkpoint(df, tmp_path / "ckpt.xlsx", xlsx_patcher=patcher)

    assert patcher.losses.rounded == {"id", "nulavel"}


def test_coluna_cortada_depois_do_primeiro_aviso_tambem_e_avisada(tmp_path: Path) -> None:
    entrada = pd.DataFrame({"texto": ["a" * 40_000, *map(str, range(11))]})

    def responde(texto: str, *_args: object, **_kwargs: object) -> dict[str, Any]:
        tema = "t" * 40_000 if texto in {"8", "10"} else "t"
        return {"data": {**_resposta(texto)["data"], "tema": tema}, "usage": None}

    with pytest.warns(UserWarning, match="corta o texto") as avisos:
        _executa(entrada, tmp_path / "ckpt.xlsx", responde)

    colunas = [str(aviso.message).split("nas colunas ")[1].split(".")[0] for aviso in avisos]
    assert colunas == ["['texto']", "['tema']"]


@pytest.mark.parametrize(
    ("valor", "relido"),
    [
        (["x" * 20_000] * 2, '["' + "x" * 20_000 + '", "' + "x" * 12_761),
        ("1" * 32_766, '"' + "1" * 32_766),
    ],
    ids=["lista-que-volta-em-texto", "aspa-de-abertura"],
)
def test_limite_do_corte_em_campo_any(tmp_path: Path, valor: object, relido: str) -> None:
    with pytest.warns(UserWarning, match="corta o texto"):
        _, retomada = _executa_e_retoma(tmp_path / "ckpt.xlsx", Any, valor)

    assert retomada.loc[0, "c"] == relido


def test_limite_do_fuso_com_segundos(tmp_path: Path) -> None:
    fuso = dt.timezone(-dt.timedelta(hours=3, minutes=6, seconds=28))
    with pytest.raises(ValueError, match=r"campos incompatíveis \['c'\]"):
        _executa_e_retoma(tmp_path / "ckpt.xlsx", dt.datetime, dt.datetime(1900, 1, 1, tzinfo=fuso))


@pytest.mark.parametrize(
    ("tipo", "valor", "relido"),
    [
        pytest.param(
            Any,
            dt.datetime(2026, 1, 2, tzinfo=dt.UTC),
            "2026-01-02 00:00:00+00:00",
            id="fuso-em-any",
        ),
        pytest.param(
            Union[dt.datetime, str],
            dt.datetime(2026, 1, 2, tzinfo=dt.UTC),
            "2026-01-02 00:00:00+00:00",
            id="fuso-em-uniao-com-str",
        ),
        pytest.param(dt.timedelta, dt.timedelta(hours=-3), "-PT3H", id="duracao-negativa"),
        pytest.param(
            dt.datetime,
            dt.datetime(2026, 1, 2, 3, 4, 5, 123456),  # noqa: DTZ001
            dt.datetime(2026, 1, 2, 3, 4, 5, 123000),  # noqa: DTZ001
            id="microssegundo",
        ),
        pytest.param(
            Union[dt.date, dt.datetime],
            dt.datetime(2026, 1, 2, tzinfo=dt.UTC),
            "2026-01-02 00:00:00+00:00",
            id="fuso-a-meia-noite-em-uniao-com-data",
        ),
        pytest.param(float, 0.1 + 0.2, 0.3, id="float-de-17-digitos"),
        pytest.param(bytes, b"abc", "b'abc'", id="bytes"),
    ],
)
def test_limite_do_valor_que_volta_diferente(
    tmp_path: Path, tipo: Any, valor: object, relido: object
) -> None:
    direta, retomada = _executa_e_retoma(tmp_path / "ckpt.xlsx", tipo, valor)

    assert direta.loc[0, "c"] == valor
    assert retomada.loc[0, "c"] == relido
    assert type(retomada.loc[0, "c"]) is type(relido)


class _ComControle(Enum):
    A = "a\x0bb"


@pytest.mark.parametrize(
    ("tipo", "valor"),
    [
        (Literal["a\x0bb"], "a\x0bb"),
        (_ComControle, _ComControle.A),
        (Annotated[str, Field(pattern=r"^\S+$")], "a\x02b"),
    ],
    ids=["literal", "enum", "pattern"],
)
def test_limite_do_campo_que_recusa_o_espaco(tmp_path: Path, tipo: Any, valor: object) -> None:
    with (
        pytest.warns(UserWarning, match="grava um espaço no lugar"),
        pytest.raises(ValueError, match=r"campos incompatíveis \['c'\]"),
    ):
        _executa_e_retoma(tmp_path / "ckpt.xlsx", tipo, valor)


def test_limite_dos_nomes_que_so_diferem_no_caractere_trocado(tmp_path: Path) -> None:
    modelo = create_model("Modelo", **{"te\x02ma": (str, ...), "te\x0bma": (str, ...)})
    entrada = pd.DataFrame({"texto": ["a"]})
    ckpt = tmp_path / "ckpt.xlsx"

    def responde(*_args: object, **_kwargs: object) -> dict[str, Any]:
        return {"data": {"te\x02ma": "1", "te\x0bma": "2"}, "usage": None}

    with pytest.warns(UserWarning, match="grava um espaço no lugar"):
        _executa(entrada, ckpt, responde, modelo=modelo)

    assert list(pd.read_excel(ckpt, header=None).iloc[0]).count("te ma") == 2


def test_limite_do_campo_de_nome_trocado_que_volta_com_as_aspas(tmp_path: Path) -> None:
    modelo = create_model("Modelo", **{"te\x02ma": (Union[int, str], ...)})
    entrada = pd.DataFrame({"texto": ["a"]})
    ckpt = tmp_path / "ckpt.xlsx"

    def responde(*_args: object, **_kwargs: object) -> dict[str, Any]:
        return {"data": {"te\x02ma": "123"}, "usage": None}

    with pytest.warns(UserWarning, match="grava um espaço no lugar"):
        _executa(entrada, ckpt, responde, modelo=modelo)
    retomada, chamadas = _executa(entrada, ckpt, responde, modelo=modelo)

    assert chamadas == 0
    assert retomada["te\x02ma"].tolist() == ['"123"']


@pytest.mark.skipif(
    int(pd.__version__.split(".")[0]) < 3,
    reason="o pandas 2 guarda o surrogate na coluna de objetos, e ele vira espaço",
)
def test_limite_do_surrogate_solto_dentro_de_lista(tmp_path: Path) -> None:
    with pytest.raises(UnicodeEncodeError):
        core._save_checkpoint(pd.DataFrame({"a": [["x\ud800"]]}), tmp_path / "c.xlsx")


def test_limite_do_enum_de_data_com_fuso(tmp_path: Path) -> None:
    df = pd.DataFrame({"a": [_Marco.INICIO]})
    with pytest.raises(ValueError, match="timezones"):
        core._save_checkpoint(df, tmp_path / "ckpt.xlsx")


def test_limite_de_linhas_da_planilha(tmp_path: Path) -> None:
    from pandas.io.formats.excel import ExcelFormatter  # noqa: PLC0415 (só este teste usa)

    with (
        patch.object(ExcelFormatter, "max_rows", 3),
        pytest.raises(ValueError, match="too large"),
    ):
        core._save_checkpoint(_entrada(4), tmp_path / "ckpt.xlsx")
