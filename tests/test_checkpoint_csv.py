"""O checkpoint CSV regravado por blocos é igual ao `to_csv` das células convertidas, e a retomada o relê."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from contextlib import nullcontext
from decimal import Decimal
from enum import Enum
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any, Union
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from auxiliares_de_execucao import executa_com_checkpoint, executa_e_retoma, responde_com
from pydantic import BaseModel, Field, create_model

from dataframeit import _checkpoint_csv, core, dataframeit, read_df
from dataframeit._checkpoint_csv import BLOCK_ROWS, CsvPatcher

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_N = 9 * BLOCK_ROWS + 7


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
    """Grava pelo `CsvPatcher` e confere o arquivo e o hash com os do `to_csv` do pandas."""

    def __init__(self, pasta: Path) -> None:
        self.path = pasta / "ckpt.csv"
        self.inteiro = pasta / "inteiro.csv"
        self.patcher = CsvPatcher()

    def grava(self, df: pd.DataFrame, gravado: pd.DataFrame | None = None) -> bool:
        """Devolve se a gravação reaproveitou o arquivo anterior.

        `gravado` é o DataFrame com as células como o arquivo as guarda, quando não são as de `df`.
        """
        meta: dict[str, Any] = {"signature": "s"}
        with patch.object(core, "_file_hash", wraps=core._file_hash) as hash_do_arquivo:
            core._save_checkpoint(df, self.path, meta, csv_patcher=self.patcher)
        esperado = core._structures_as_json(df if gravado is None else gravado, text_file=True)
        esperado.to_csv(self.inteiro, index=False)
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
    df.loc[: _N // 2 + BLOCK_ROWS, "a"] = "novo"

    assert not any(gravador.grava(df) for _ in range(3))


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


def test_hora_na_resposta_mantem_a_gravacao_do_pandas(tmp_path: Path) -> None:
    """O bloco com um tipo fora de `CELL_TYPES` não se separa do resto da coluna."""
    df = _entrada()
    gravador = _Gravador(tmp_path)
    gravador.prepara(df)
    df.loc[5, "a"] = dt.time(3, 4)

    assert not any(gravador.grava(df) for _ in range(3))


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


class _Marco(Enum):
    INICIO = dt.datetime(2026, 1, 2)  # noqa: DTZ001


class _MarcoHerdado(dt.datetime, Enum):
    INICIO = 2026, 1, 2


_BRASILIA = dt.timezone(dt.timedelta(hours=-3))
# O tipo do campo, a resposta e a célula que o arquivo guarda no lugar dela.
_GUARDADOS_EM_TEXTO = [
    pytest.param(
        dt.datetime,
        dt.datetime(1900, 1, 1),  # noqa: DTZ001
        "1900-01-01 00:00:00",
        id="data-hora-a-meia-noite",
    ),
    pytest.param(
        dt.datetime,
        dt.datetime(2026, 1, 2, 3, 4, 5, 123000),  # noqa: DTZ001
        "2026-01-02 03:04:05.123000",
        id="milissegundo-exato",
    ),
    pytest.param(
        dt.datetime,
        dt.datetime(2026, 1, 2, tzinfo=_BRASILIA),
        "2026-01-02 00:00:00-03:00",
        id="data-hora-com-fuso",
    ),
    pytest.param(
        dt.datetime, pd.Timestamp("2026-01-02"), "2026-01-02 00:00:00", id="timestamp-do-pandas"
    ),
    pytest.param(dt.timedelta, dt.timedelta(hours=3), "3:00:00", id="duracao"),
    pytest.param(dt.timedelta, dt.timedelta(days=400), "400 days, 0:00:00", id="duracao-em-dias"),
    pytest.param(dt.timedelta, pd.Timedelta("3h"), "3:00:00", id="duracao-do-pandas"),
    pytest.param(
        dt.timedelta, dt.timedelta(days=-2), "-2 days, 0:00:00", id="duracao-negativa-em-dias"
    ),
    pytest.param(
        dt.timedelta, pd.Timedelta(days=-1), "-1 day, 0:00:00", id="duracao-negativa-do-pandas"
    ),
]
# Três blocos e pouco, em lotes de um bloco e pouco: a terceira gravação é por blocos.
_LINHAS, _LOTE = 3 * BLOCK_ROWS + 4, BLOCK_ROWS + 1


@pytest.mark.parametrize(
    ("valor", "texto"),
    [
        *(
            pytest.param(valor, texto, id=caso.id)
            for caso in _GUARDADOS_EM_TEXTO
            for _, valor, texto in [caso.values]  # noqa: PD011 (os argumentos do caso)
        ),
        pytest.param(dt.timedelta(hours=-3), "-PT3H", id="duracao-negativa"),
        pytest.param(_Marco.INICIO, "2026-01-02 00:00:00", id="enum-de-data-hora"),
        pytest.param(_MarcoHerdado.INICIO, "2026-01-02 00:00:00", id="enum-que-herda-de-datetime"),
    ],
)
def test_data_e_duracao_vao_em_texto_na_gravacao_inteira_e_na_por_blocos(
    tmp_path: Path, valor: object, texto: str
) -> None:
    """O texto não depende das outras células: nem da data com microssegundo, nem do NaT."""
    outra = dt.datetime(2026, 1, 2, 3, 4, 5, 6)  # noqa: DTZ001
    df = _entrada()
    gravado = df.copy()

    def preenche(linha: int) -> None:
        df.at[linha, "a"] = valor  # noqa: PD008
        gravado.at[linha, "a"] = texto  # noqa: PD008

    preenche(0)
    gravador = _Gravador(tmp_path)
    assert [gravador.grava(df, gravado), gravador.grava(df, gravado)] == [False, False]
    preenche(40)
    df.at[41, "a"], gravado.at[41, "a"] = outra, str(outra)  # noqa: PD008
    assert gravador.grava(df, gravado)
    preenche(_N - 1)
    assert gravador.grava(df, gravado)

    cru = pd.read_csv(gravador.path, dtype=str, keep_default_na=False)
    assert cru.loc[[0, 40, _N - 1], "a"].tolist() == [texto] * 3


def test_nat_na_coluna_de_objetos_vai_como_celula_vazia(tmp_path: Path) -> None:
    df = _entrada()
    df["a"] = pd.Series([pd.NaT, dt.timedelta(hours=3)] + [None] * (_N - 2), dtype=object)
    gravado = df.copy()
    gravado["a"] = pd.Series([None, "3:00:00"] + [None] * (_N - 2), dtype=object)

    _Gravador(tmp_path).grava(df, gravado)


def _sem_igualdade_larga(valor: object) -> object:
    return valor.isoformat() if isinstance(valor, dt.datetime) else isinstance(valor, bool)


@pytest.mark.parametrize(
    ("tipo", "valores"),
    [
        *(
            pytest.param(tipo, [valor], id=caso.id)
            for caso in _GUARDADOS_EM_TEXTO
            for tipo, valor, _ in [caso.values]  # noqa: PD011 (os argumentos do caso)
        ),
        pytest.param(
            dt.datetime | None,
            [
                dt.datetime(2026, 1, 2),  # noqa: DTZ001
                dt.datetime(2026, 1, 2, 3, 4, 5, 123456),  # noqa: DTZ001
                None,
            ],
            id="data-hora-de-resolucoes-diferentes",
        ),
        pytest.param(dt.timedelta | None, [dt.timedelta(hours=3), None], id="duracao-opcional"),
        pytest.param(
            Annotated[dt.datetime, Field(strict=True)],
            [dt.datetime(2026, 1, 2)],  # noqa: DTZ001
            id="data-hora-em-campo-estrito",
        ),
        pytest.param(
            Annotated[dt.timedelta, Field(strict=True)],
            [dt.timedelta(hours=3)],
            id="duracao-em-campo-estrito",
        ),
        pytest.param(list[dt.datetime], [[dt.datetime(2026, 1, 2)]], id="data-hora-em-lista"),  # noqa: DTZ001
        pytest.param(list[dt.timedelta], [[dt.timedelta(hours=3)]], id="duracao-em-lista"),
        pytest.param(dt.date, [dt.date(1, 1, 1), dt.date(1899, 12, 30)], id="data-antiga"),
        pytest.param(dt.time, [dt.time(3, 4, 5, 6, tzinfo=dt.UTC)], id="hora-com-fuso"),
        pytest.param(int | None, [2**53 + 1, 2**70, None], id="inteiro-grande"),
        pytest.param(float, [0.1, 5e-324, float("inf")], id="float"),
        pytest.param(str, ["a\rb", "\r\n", "a\x02\x0b", "\ufeffa", "\uffff"], id="caracteres"),
        pytest.param(list[str], [["a\rb\x00\x02"]], id="caracteres-em-lista"),
        pytest.param(str, ["x" * 40_000, "=1+1", "#N/A", " a "], id="texto"),
        pytest.param(Any, ["a\rb", 2**70, "1", True], id="any"),
        pytest.param(PurePosixPath, [PurePosixPath("a\x0bb")], id="caminho"),
    ],
)
def test_retomada_devolve_a_resposta_sem_outra_chamada(
    tmp_path: Path, tipo: Any, valores: list[object]
) -> None:
    with patch.object(
        _checkpoint_csv, "_open_previous", wraps=_checkpoint_csv._open_previous
    ) as por_blocos:
        direta, retomada = executa_e_retoma(
            tmp_path / "ckpt.csv", tipo, *valores, linhas=_LINHAS, lote=_LOTE
        )

    # A hora e o objeto que o pandas não conhece ficam fora de `CELL_TYPES`.
    assert por_blocos.called is (tipo not in {dt.time, PurePosixPath})
    esperado = [valores[i % len(valores)] for i in range(_LINHAS)]
    assert retomada["c"].tolist() == direta["c"].tolist() == esperado
    # A igualdade não separa True de 1 nem um deslocamento de fuso de outro.
    assert [_sem_igualdade_larga(valor) for valor in retomada["c"]] == [
        _sem_igualdade_larga(valor) for valor in esperado
    ]


@pytest.mark.parametrize("categoria", [False, True])
def test_colunas_de_entrada_nao_impedem_a_gravacao_nem_a_retomada(
    tmp_path: Path, *, categoria: bool
) -> None:
    colunas: dict[str, Any] = {
        "quando": pd.to_datetime(["2026-01-02", None, "2026-01-03"]),
        "fuso": pd.to_datetime(["2026-01-02", None, "2026-01-03"]).tz_localize("America/Sao_Paulo"),
        "duracao": pd.to_timedelta(["3h", None, "-3h"]),
    }
    if categoria:
        colunas = {nome: pd.Categorical(valores) for nome, valores in colunas.items()}
    entrada = pd.DataFrame(
        {
            "te\r\x00xto": ["a\rb", "a\x00\x02", "\ufeffc"],
            **colunas,
            "objetos": pd.Series([dt.timedelta(hours=-3), pd.NaT, 1], dtype=object),
            "id": [2**62 + 1, 2**62 + 3, 5],
        }
    )
    ckpt = tmp_path / "ckpt.csv"
    modelo = create_model("Modelo", **{"te\rma": (str, ...)})

    llm = responde_com(**{"te\rma": "t"})
    opcoes: dict[str, Any] = {"modelo": modelo, "coluna": "te\r\x00xto", "lote": 1}
    saida, _ = executa_com_checkpoint(entrada, ckpt, llm, **opcoes)
    retomada, chamadas = executa_com_checkpoint(entrada, ckpt, llm, **opcoes)

    assert chamadas == 0
    colunas_lidas = [*entrada.columns, "te\rma"]
    pd.testing.assert_frame_equal(retomada[colunas_lidas], saida[colunas_lidas])


def test_erro_com_caractere_de_controle_volta_como_era(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt.csv"

    def falha(*_args: object, **_kwargs: object) -> dict[str, Any]:
        msg = "resposta \x02\r inválida"
        raise ValueError(msg)

    with pytest.warns(UserWarning, match="inválida"):
        executa_com_checkpoint(pd.DataFrame({"texto": ["a"]}), ckpt, falha, modelo=_Resposta)

    assert "resposta \x02\r inválida" in read_df(ckpt).loc[0, "_error_details"]


@pytest.mark.parametrize(
    ("tipo", "valor", "relido"),
    [
        (dt.datetime, dt.datetime(2026, 1, 2), "2026-01-02"),  # noqa: DTZ001
        (dt.timedelta, dt.timedelta(hours=3), "0 days 03:00:00"),
        (dt.timedelta, dt.timedelta(days=-1), "-1 days"),
    ],
    ids=["data", "duracao", "duracao-negativa-em-dias"],
)
def test_arquivo_com_a_data_no_formato_do_pandas_e_retomado(
    tmp_path: Path, tipo: Any, valor: object, relido: str
) -> None:
    """O texto que a retomada não reconhece volta como está, sem chamar o LLM de novo."""
    with patch.object(_checkpoint_csv, "_times_as_text", side_effect=lambda frame: frame):
        _, retomada = executa_e_retoma(tmp_path / "ckpt.csv", tipo, valor)

    assert retomada.loc[0, "c"] == relido


_MEIA_NOITE = dt.datetime(2026, 1, 2)  # noqa: DTZ001


@pytest.mark.parametrize(
    ("tipo", "valores", "relido"),
    [
        pytest.param(dt.timedelta, [dt.timedelta(hours=-3)], "-PT3H", id="duracao-negativa"),
        pytest.param(
            list[dt.timedelta],
            [[dt.timedelta(hours=-3)]],
            ["-1 day, 21:00:00"],
            id="duracao-negativa-em-lista",
        ),
        pytest.param(Any, [_MEIA_NOITE], "2026-01-02 00:00:00", id="data-hora-em-any"),
        pytest.param(Any, [dt.timedelta(hours=3)], "3:00:00", id="duracao-em-any"),
        pytest.param(
            Union[dt.datetime, str], [_MEIA_NOITE], "2026-01-02 00:00:00", id="uniao-com-str"
        ),
        pytest.param(
            Union[dt.date, dt.datetime],
            [_MEIA_NOITE],
            "2026-01-02 00:00:00",
            id="meia-noite-em-uniao-com-data",
        ),
        pytest.param(
            Union[dt.datetime, dt.date],
            [dt.date(2026, 1, 2)],
            "2026-01-02",
            id="data-em-uniao-com-data-hora",
        ),
        pytest.param(
            Union[int, dt.date], [4, dt.date(2026, 1, 2)], "4", id="numero-ao-lado-de-data"
        ),
        pytest.param(
            Union[bool, dt.timedelta], [True, dt.timedelta(hours=3)], "True", id="bool-e-duracao"
        ),
        pytest.param(
            Union[dt.timedelta, dt.time], [dt.time(3)], "03:00:00", id="hora-em-uniao-com-duracao"
        ),
        pytest.param(
            dt.datetime,
            [pd.Timestamp("2026-01-02 03:04:05.123456789")],
            "2026-01-02 03:04:05.123456789",
            id="nanossegundo",
        ),
        pytest.param(
            dt.timedelta,
            [pd.Timedelta(1500, "ns")],
            dt.timedelta(microseconds=2),
            id="duracao-com-nanossegundo",
        ),
        pytest.param(bytes, [b"abc"], "b'abc'", id="bytes"),
    ],
)
def test_limite_do_valor_que_volta_diferente(
    tmp_path: Path, tipo: Any, valores: list[object], relido: object
) -> None:
    direta, retomada = executa_e_retoma(tmp_path / "ckpt.csv", tipo, *valores)

    assert direta.loc[0, "c"] == valores[0]
    assert retomada.loc[0, "c"] == relido
    assert type(retomada.loc[0, "c"]) is type(relido)


class _Dia(Enum):
    INICIO = dt.date(2026, 1, 2)


@pytest.mark.parametrize(
    ("tipo", "valor"),
    [
        pytest.param(
            dt.datetime,
            dt.datetime(
                1900, 1, 1, tzinfo=dt.timezone(-dt.timedelta(hours=3, minutes=6, seconds=28))
            ),
            id="fuso-com-segundos",
        ),
        pytest.param(
            Annotated[dt.timedelta, Field(strict=True)],
            dt.timedelta(hours=-3),
            id="duracao-negativa-em-campo-estrito",
        ),
        pytest.param(_Marco, _Marco.INICIO, id="enum-de-data-hora"),
        pytest.param(_Dia, _Dia.INICIO, id="enum-de-data"),
    ],
)
def test_limite_do_valor_que_a_retomada_recusa(tmp_path: Path, tipo: Any, valor: object) -> None:
    with pytest.raises(ValueError, match=r"campos incompatíveis \['c'\]"):
        executa_e_retoma(tmp_path / "ckpt.csv", tipo, valor)


_PANDAS_ANTES_DO_3_1 = tuple(map(int, pd.__version__.split(".")[:2])) < (3, 1)


@pytest.mark.parametrize(
    ("tipo", "valor", "relido_antes"),
    [
        pytest.param(str, "a\x00b", "a", id="caractere-nulo"),
        pytest.param(float, 0.1 + 0.2, 0.3, id="float-de-17-digitos"),
    ],
)
def test_limite_do_pandas_anterior_ao_3_1_na_leitura(
    tmp_path: Path, tipo: Any, valor: object, relido_antes: object
) -> None:
    _, retomada = executa_e_retoma(tmp_path / "ckpt.csv", tipo, valor)

    assert retomada.loc[0, "c"] == (relido_antes if _PANDAS_ANTES_DO_3_1 else valor)


def test_limite_do_pandas_anterior_ao_3_1_no_inteiro_que_nao_cabe_num_double(
    tmp_path: Path,
) -> None:
    df = pd.DataFrame({"a": pd.Series([10**400], dtype=object)})
    ckpt = tmp_path / "ckpt.csv"
    with pytest.raises(OverflowError) if _PANDAS_ANTES_DO_3_1 else nullcontext():
        core._save_checkpoint(df, ckpt)

    assert ckpt.exists() is not _PANDAS_ANTES_DO_3_1


def test_limite_da_duracao_negativa_no_formato_do_pandas(tmp_path: Path) -> None:
    with (
        patch.object(_checkpoint_csv, "_times_as_text", side_effect=lambda frame: frame),
        pytest.raises(ValueError, match=r"campos incompatíveis \['c'\]"),
    ):
        executa_e_retoma(tmp_path / "ckpt.csv", dt.timedelta, dt.timedelta(hours=-3))


def test_limite_do_nome_de_coluna_repetido(tmp_path: Path) -> None:
    entrada = pd.DataFrame([["a", 1, 2]], columns=["texto", "x", "x"])
    ckpt = tmp_path / "ckpt.csv"

    with pytest.warns(UserWarning, match="Falha ao gravar o checkpoint"):
        saida, _ = executa_com_checkpoint(
            entrada, ckpt, responde_com(c="resposta"), modelo=create_model("Modelo", c=(str, ...))
        )

    assert saida["c"].tolist() == ["resposta"]
    assert not ckpt.exists()


def test_limite_da_primeira_coluna_com_a_marca_de_ordem_de_bytes(tmp_path: Path) -> None:
    """O leitor tira a marca do começo do arquivo, e a coluna de entrada toma o nome do campo."""
    entrada = pd.DataFrame({"\ufeffc": ["entrada"]})
    ckpt = tmp_path / "ckpt.csv"
    modelo = create_model("Modelo", c=(str, ...))

    opcoes: dict[str, Any] = {"modelo": modelo, "coluna": "\ufeffc"}
    executa_com_checkpoint(entrada, ckpt, responde_com(c="resposta"), **opcoes)
    retomada, _ = executa_com_checkpoint(entrada, ckpt, responde_com(c="resposta"), **opcoes)

    assert retomada["c"].tolist() == ["entrada"]
