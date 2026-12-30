"""Regravação do checkpoint XLSX que só refaz e comprime de novo os blocos de linhas que mudaram."""

from __future__ import annotations

import datetime as dt
import itertools
import re
import time
import zlib
from contextlib import suppress
from decimal import Decimal
from io import BytesIO
from operator import is_not
from tempfile import TemporaryFile
from typing import TYPE_CHECKING, NamedTuple
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype
from pydantic import TypeAdapter

from ._checkpoint_csv import (
    BLOCK_ROWS,
    CELL_TYPES,
    CannotPatchError,
    comparable,
    dirty_blocks,
    independent_cells,
    snapshot,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_SHEET = "xl/worksheets/sheet1.xml"
_STYLES = "xl/styles.xml"
# O fim do deflate: um bloco final vazio, depois dos trechos comprimidos à parte.
_DEFLATE_END = b"\x03\x00"

# O que o XML 1.0 não aceita: os caracteres de controle, que o openpyxl recusa, e
# o surrogate solto, o U+FFFE e o U+FFFF, que falham com o lxml instalado e, sem
# ele, vão a um arquivo que ninguém lê.
_ILLEGAL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")

# O tamanho máximo do texto de uma célula, que é limite do Excel.
_MAX_TEXT = 32_767
# A partir dele, o double não distingue dois inteiros vizinhos.
_EXACT_INT = 2**53

# O Decimal fora de coluna que `render` põe em texto sai como número ou como
# texto conforme haja um NaN na coluna inteira. A data com hora, ao contrário do
# CSV, é formatada célula a célula.
_CELL_TYPES = (CELL_TYPES - {Decimal}) | {dt.datetime, pd.Timestamp, type(pd.NaT)}


class _Piece(NamedTuple):
    """Um trecho do XML da planilha, comprimido sem depender dos anteriores."""

    deflated: bytes
    size: int
    # O CRC do trecho combinado com o de zeros do mesmo tamanho (ver `_sheet_crc`).
    crc: int


class _Written(NamedTuple):
    """A última planilha gravada: colunas, arquivos do zip e trechos do XML das linhas."""

    columns: list[pd.Series]
    members: dict[str, bytes]
    # O começo do XML, cada bloco de linhas e o fim.
    pieces: list[_Piece]


class Losses(NamedTuple):
    """As colunas em que o arquivo não guarda algum valor como ele é."""

    # Algum caractere virou espaço (`legal_text`).
    replaced: set[str]
    # Algum texto passou de `_MAX_TEXT` e foi cortado.
    cut: set[str]
    # O arquivo guarda algum inteiro arredondado (`_is_rounded`).
    rounded: set[str]


def legal_text(text: str) -> str:
    """O texto como o XLSX o guarda, com espaço no lugar de cada caractere que ele não aceita."""
    return _ILLEGAL.sub(" ", text)


class XlsxPatcher:
    """Grava as versões seguidas do checkpoint XLSX de uma execução.

    A primeira gravação é a do pandas com o openpyxl, e os trechos comprimidos
    dela ficam na memória. Da segunda em diante, o openpyxl só escreve os
    blocos com alguma célula trocada, e os demais vão ao arquivo como estão. O
    XML da planilha é o mesmo da gravação inteira. Ela volta a ser feita quando
    as colunas mudam, quando mais da metade dos blocos mudou, quando a célula
    pode depender do resto da coluna (`independent_cells`) e quando aparece um
    formato de data que a planilha ainda não tem.

    Como no `CsvPatcher`, a lista alterada no lugar depois de gravada não é vista.

    `losses` junta as colunas com valor que o arquivo não guarda como ele é, e
    `warned`, as colunas de que a execução já avisou.
    """

    def __init__(self) -> None:
        self._last: _Written | None = None
        self.losses = Losses(set(), set(), set())
        self.warned = Losses(set(), set(), set())

    def write(
        self, df: pd.DataFrame, tmp: Path, render: Callable[[pd.DataFrame], pd.DataFrame]
    ) -> None:
        """Grava `df` em `tmp`; `render` dá as células como o XLSX as guarda."""

        def legal(part: pd.DataFrame) -> pd.DataFrame:
            # Antes do `render`, que põe entre aspas o texto que o leitor trocaria:
            # "\x0b123" vira " 123", que se lê como número. Depois, para as
            # colunas que não são de objetos, o que o JSON não escapa e o corte,
            # que conta com as aspas e o JSON.
            frame = render(_legal_values(part, self.losses))
            return _legal_header(_legal_texts(frame, self.losses), self.losses)

        last, self._last = self._last, None
        written = None
        if last is not None:
            with suppress(CannotPatchError):
                written = _patch(last, df, legal)
        if written is None:
            columns = snapshot(df)
            members = _workbook(legal(df))
            written = _Written(columns, members, _pieces(members[_SHEET], len(df)))
            members[_SHEET] = b""
        _write_zip(tmp, written)
        if all(map(comparable, df.dtypes)):
            self._last = written


def _legal_values(frame: pd.DataFrame, losses: Losses) -> pd.DataFrame:
    """`frame` com `legal_text` nos objetos e, em texto, a data que o XLSX não guarda."""

    def legal(name: str, value: object) -> object:
        if isinstance(value, str):
            return _legal_or_same(name, value, losses)
        if isinstance(value, int) and _is_rounded(value):
            losses.rounded.add(name)
        return _date_text(value) if _needs_text(value) else value

    return _map_columns(
        frame,
        legal,
        lambda dtype: (
            is_object_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
            or getattr(dtype, "kind", None) in {"i", "u", "m", "M"}
        ),
    )


def _legal_texts(frame: pd.DataFrame, losses: Losses) -> pd.DataFrame:
    """`frame`, já como o checkpoint o grava, com todo texto dentro do que a célula aceita."""

    def legal(name: str, value: object) -> object:
        if type(value) in _CELL_TYPES and not isinstance(value, str):
            return value
        # O pandas grava o str() do objeto que não conhece, como um Path.
        text = value if isinstance(value, str) else str(value)
        stored = _legal_or_same(name, text, losses)
        if len(stored) > _MAX_TEXT:
            losses.cut.add(name)
            stored = stored[:_MAX_TEXT]
        return value if stored is text else stored

    return _map_columns(
        frame,
        legal,
        lambda dtype: (
            is_object_dtype(dtype)
            or is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ),
    )


def _map_columns(
    frame: pd.DataFrame,
    convert: Callable[[str, object], object],
    chosen: Callable[[object], bool],
) -> pd.DataFrame:
    """`frame` com `convert` em cada célula das colunas de dtype `chosen`."""
    out = frame.copy(deep=False)
    for name, dtype in frame.dtypes.items():
        if not chosen(dtype):
            continue
        values, label = frame[name].tolist(), str(name)
        converted = [convert(label, value) for value in values]
        if any(map(is_not, converted, values)):
            out[name] = pd.Series(converted, index=frame.index, dtype=object)
    return out


def _legal_or_same(name: str, text: str, losses: Losses) -> str:
    """`legal_text(text)`, ou o próprio objeto quando não há o que trocar."""
    if not _ILLEGAL.search(text):
        return text
    losses.replaced.add(name)
    return legal_text(text)


def _is_rounded(value: int) -> bool:
    """Se o inteiro muda com os 16 dígitos que o openpyxl escreve."""
    return abs(value) > _EXACT_INT and int(float(f"{value:.16g}")) != value


def _needs_text(value: object) -> bool:
    """Se o XLSX recusa a data ou a hora, ou a devolve outra coisa.

    Ele recusa o fuso, guarda a duração como fração de dia e conta os dias a
    partir de 30/12/1899: essa data e a seguinte voltam como hora.
    """
    return (
        isinstance(value, dt.timedelta)
        or getattr(value, "tzinfo", None) is not None
        or (
            isinstance(value, dt.date)
            and (value.year, value.month) == (1899, 12)
            and value.day >= 30  # noqa: PLR2004 (ver a docstring)
        )
    )


def _date_text(value: object) -> str:
    """O texto da data, da hora ou da duração que o JSON do checkpoint também usa.

    A duração negativa vai na forma ISO: o pydantic lê "-1 day, 21:00:00", que
    são 3 horas negativas, como 45.
    """
    if isinstance(value, pd.Timedelta):
        value = value.to_pytimedelta()
    if isinstance(value, dt.timedelta) and value < dt.timedelta():
        return TypeAdapter(dt.timedelta).dump_python(value, mode="json")
    return str(value)


def _legal_header(frame: pd.DataFrame, losses: Losses) -> pd.DataFrame:
    """`frame` com `legal_text` nos nomes de coluna."""
    illegal = {name for name in frame.columns if isinstance(name, str) and _ILLEGAL.search(name)}
    if not illegal:
        return frame
    losses.replaced.update(illegal)
    return frame.set_axis(
        [legal_text(name) if name in illegal else name for name in frame.columns], axis=1
    )


def _patch(
    last: _Written, df: pd.DataFrame, render: Callable[[pd.DataFrame], pd.DataFrame]
) -> _Written:
    """A planilha de `df` a partir da anterior, com os blocos trocados refeitos."""
    columns = snapshot(df)
    pieces = last.pieces.copy()
    dated = _first_dated_rows(df)
    for block in dirty_blocks(columns, last.columns):
        start = block * BLOCK_ROWS
        stop = min(start + BLOCK_ROWS, len(df))
        # As linhas de `dated`, na ordem da tabela, dão aos formatos de data o
        # número que eles têm na planilha inteira.
        before = [row for row in dated if row < start]
        after = [row for row in dated if row >= stop]
        part = df.iloc[[*before, *range(start, stop), *after]]
        frame = render(part)
        previous = [column.iloc[start:stop] for column in last.columns]
        now = [part.iloc[:, position] for position in range(part.shape[1])]
        if _holds_decimal_nan(previous + now) or not independent_cells(part, frame, _CELL_TYPES):
            raise CannotPatchError
        members = _workbook(frame, start - len(before))
        if members[_STYLES] != last.members[_STYLES]:
            raise CannotPatchError
        sheet = members[_SHEET]
        end = _row_at(sheet, stop) if after else _rows_end(sheet)
        pieces[block + 1] = _piece(sheet[_row_at(sheet, start) : end])
    return _Written(columns, last.members, pieces)


def _first_dated_rows(df: pd.DataFrame) -> list[int]:
    """As linhas que trazem a primeira data de cada coluna que o arquivo guarda como data.

    O openpyxl numera os formatos na ordem em que aparecem na planilha, e entre
    essas linhas está a primeira de cada formato.
    """
    rows = set()
    for position in range(df.shape[1]):
        column = df.iloc[:, position]
        if is_object_dtype(column.dtype):
            # Sem o isna, que no pandas 2 acusa o Decimal NaN sinalizador. O NaT é um datetime.
            kinds = set(map(type, column)) - {type(pd.NaT)}
        else:
            kinds = {type(column.iloc[row]) for row in np.flatnonzero(column.notna())[:1]}
        for kind in kinds:
            if issubclass(kind, dt.date):
                stored = (
                    row
                    for row, value in enumerate(column)
                    if type(value) is kind and not _needs_text(value)
                )
                rows.update(itertools.islice(stored, 1))
    return sorted(rows)


def _holds_decimal_nan(columns: list[pd.Series]) -> bool:
    """Se há um Decimal NaN, cuja entrada ou saída muda a forma dos Decimal da coluna inteira."""
    return any(
        isinstance(value, Decimal) and value.is_nan()
        for column in columns
        if is_object_dtype(column.dtype)
        for value in column
    )


def _workbook(frame: pd.DataFrame, start: int = 0) -> dict[str, bytes]:
    """Os arquivos do XLSX de `frame`, com a primeira linha no lugar da linha `start` da tabela.

    O openpyxl toma por fórmula todo texto que começa com "=" e por erro o texto
    igual a um código do Excel, como "#N/A", e o leitor do pandas devolve vazias
    as duas células. O checkpoint não grava fórmula nem erro: toda célula que o
    openpyxl marcou assim é texto da execução ou da entrada, e volta a ser texto.
    """
    from openpyxl.writer.excel import ExcelWriter  # noqa: PLC0415 (dependência opcional)

    # O writer do pandas só monta a planilha: fechá-lo a gravaria comprimida, e a
    # compressão é feita por trecho.
    writer = pd.ExcelWriter(BytesIO(), engine="openpyxl")
    frame.to_excel(writer, index=False, startrow=start)
    for row in next(iter(writer.sheets.values())).iter_rows(min_row=start + 1):
        for cell in row:
            if isinstance(cell.value, str):
                cell.data_type = "s"
    # Em arquivo, o XML sem compressão não fica duas vezes na memória.
    with TemporaryFile() as file:
        # O `save` fecha o zip só quando dá certo.
        with ZipFile(file, "w", ZIP_STORED) as target:
            ExcelWriter(writer.book, target).save()
        with ZipFile(file) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
    # Sem o lxml, o retorno de carro sai cru, e todo leitor de XML o troca por "\n".
    members[_SHEET] = members[_SHEET].replace(b"\r", b"&#13;")
    return members


def _row_at(sheet: bytes, row: int, begin: int = 0) -> int:
    """Onde começa a linha `row` da tabela, que vem depois do cabeçalho.

    O texto das células tem o "<" escapado, e a marca só aparece no XML.
    """
    return sheet.index(b'<row r="%d"' % (row + 2), begin)


def _rows_end(sheet: bytes) -> int:
    return sheet.rindex(b"</sheetData>")


def _pieces(sheet: bytes, rows: int) -> list[_Piece]:
    """O XML da planilha em trechos: o começo, cada bloco de linhas e o fim."""
    cuts = [0]
    for start in range(0, rows, BLOCK_ROWS):
        cuts.append(_row_at(sheet, start, cuts[-1]))
    cuts += [_rows_end(sheet), len(sheet)]
    return [_piece(sheet[begin:end]) for begin, end in itertools.pairwise(cuts)]


def _piece(xml: bytes) -> _Piece:
    compressor = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    # O FULL_FLUSH fecha o trecho num byte inteiro e zera o dicionário.
    deflated = compressor.compress(xml) + compressor.flush(zlib.Z_FULL_FLUSH)
    return _Piece(deflated, len(xml), zlib.crc32(xml) ^ zlib.crc32(bytes(len(xml))))


def _sheet_crc(pieces: list[_Piece]) -> int:
    """O CRC do XML inteiro, a partir do CRC de cada trecho.

    O CRC é linear: o de A seguido de B é o de B combinado, por ou exclusivo,
    com o de A continuado sobre zeros do tamanho de B e com o desses zeros.
    """
    zeros = memoryview(bytes(max(piece.size for piece in pieces)))
    crc = 0
    for piece in pieces:
        crc = zlib.crc32(zeros[: piece.size], crc) ^ piece.crc
    return crc


def _write_zip(path: Path, written: _Written) -> None:
    """Grava o XLSX, com os trechos da planilha já comprimidos.

    O zipfile não recebe dado já comprimido: a planilha vai direto ao arquivo e
    entra na lista de que ele tira o índice do zip.
    """
    with path.open("wb") as target, ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for name, content in written.members.items():
            if name != _SHEET:
                archive.writestr(name, content)
                continue
            deflated = b"".join([*(piece.deflated for piece in written.pieces), _DEFLATE_END])
            info = ZipInfo(name, time.localtime()[:6])
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            info.CRC = _sheet_crc(written.pieces)
            info.compress_size = len(deflated)
            info.file_size = sum(piece.size for piece in written.pieces)
            info.header_offset = target.tell()
            target.write(info.FileHeader())
            target.write(deflated)
            archive.start_dir = target.tell()
            archive.filelist.append(info)
