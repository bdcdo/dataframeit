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
from tempfile import TemporaryFile
from typing import TYPE_CHECKING, NamedTuple
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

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

_DATED = (dt.date, dt.timedelta)
# O Decimal fora de coluna que `render` põe em texto sai como número ou como
# texto conforme haja um NaN na coluna inteira. A data com hora e a duração, ao
# contrário do CSV, são formatadas célula a célula.
_CELL_TYPES = (CELL_TYPES - {Decimal}) | {
    dt.datetime,
    dt.timedelta,
    pd.Timestamp,
    pd.Timedelta,
    type(pd.NaT),
}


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

    `replaced` junta as colunas em que algum caractere virou espaço (`legal_text`).
    """

    def __init__(self) -> None:
        self._last: _Written | None = None
        self.replaced: set[str] = set()
        # Se a execução já avisou da troca.
        self.warned = False

    def write(
        self, df: pd.DataFrame, tmp: Path, render: Callable[[pd.DataFrame], pd.DataFrame]
    ) -> None:
        """Grava `df` em `tmp`; `render` dá as células como o XLSX as guarda."""

        def legal(part: pd.DataFrame) -> pd.DataFrame:
            # Antes do `render`, que põe entre aspas o texto que o leitor trocaria:
            # "\x0b123" vira " 123", que se lê como número. Depois, para as
            # colunas que não são de objetos e o que o JSON não escapa.
            part = _legal_cells(part, self.replaced, objects_only=True)
            return _legal_header(_legal_cells(render(part), self.replaced), self.replaced)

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


def _legal_cells(
    frame: pd.DataFrame, replaced: set[str], *, objects_only: bool = False
) -> pd.DataFrame:
    """`frame` com `legal_text` em cada célula de texto, somando a `replaced` as colunas trocadas."""
    out = frame.copy(deep=False)
    for name, dtype in frame.dtypes.items():
        if not is_object_dtype(dtype) and (
            objects_only or not (is_string_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype))
        ):
            continue
        values = frame[name].tolist()
        illegal = [
            row
            for row, value in enumerate(values)
            if isinstance(value, str) and _ILLEGAL.search(value)
        ]
        if illegal:
            for row in illegal:
                values[row] = legal_text(values[row])
            out[name] = pd.Series(values, index=frame.index, dtype=object)
            replaced.add(str(name))
    return out


def _legal_header(frame: pd.DataFrame, replaced: set[str]) -> pd.DataFrame:
    """`frame` com `legal_text` nos nomes de coluna."""
    illegal = {name for name in frame.columns if isinstance(name, str) and _ILLEGAL.search(name)}
    if not illegal:
        return frame
    replaced |= illegal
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
    """As linhas que trazem a primeira data ou duração de cada coluna.

    O openpyxl numera os formatos na ordem em que aparecem na planilha, e entre
    essas linhas está a primeira de cada formato.
    """
    rows = set()
    for position in range(df.shape[1]):
        column = df.iloc[:, position]
        if is_object_dtype(column.dtype):
            # Sem o isna, que no pandas 2 acusa o Decimal NaN sinalizador. O NaT é um datetime.
            values = column.tolist()
            kinds = {kind for kind in set(map(type, values)) if issubclass(kind, _DATED)}
            kinds.discard(type(pd.NaT))
            if kinds:
                rows.add(next(row for row, value in enumerate(values) if type(value) in kinds))
            continue
        first = np.flatnonzero(column.notna())[:1].tolist()
        if first and isinstance(column.iloc[first[0]], _DATED):
            rows.update(first)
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

    O openpyxl toma por fórmula todo texto que começa com "=", e o leitor do
    pandas devolve vazia a célula de fórmula, que nunca foi calculada. O
    checkpoint não grava fórmula: toda célula que o openpyxl marcou assim é
    texto da execução ou da entrada, e volta a ser texto.
    """
    from openpyxl.writer.excel import ExcelWriter  # noqa: PLC0415 (dependência opcional)

    # O writer do pandas só monta a planilha: fechá-lo a gravaria comprimida, e a
    # compressão é feita por trecho.
    writer = pd.ExcelWriter(BytesIO(), engine="openpyxl")
    frame.to_excel(writer, index=False, startrow=start)
    for row in next(iter(writer.sheets.values())).iter_rows(min_row=start + 1):
        for cell in row:
            if cell.data_type == "f":
                cell.data_type = "s"
    # Em arquivo, o XML sem compressão não fica duas vezes na memória.
    with TemporaryFile() as file:
        ExcelWriter(writer.book, ZipFile(file, "w", ZIP_STORED)).save()
        with ZipFile(file) as archive:
            return {name: archive.read(name) for name in archive.namelist()}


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
