"""Regravação do checkpoint CSV que só serializa de novo os blocos de linhas que mudaram."""

from __future__ import annotations

import datetime as dt
import hashlib
import math
from decimal import Decimal
from operator import is_not
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_object_dtype, is_string_dtype

if TYPE_CHECKING:
    import os
    from collections.abc import Callable
    from pathlib import Path
    from typing import BinaryIO

# Linhas por bloco: o bloco é a unidade copiada do arquivo anterior ou refeita.
BLOCK_ROWS = 32
_COPY_BYTES = 1 << 20

# Tipos cujo texto no CSV depende só da célula. O datetime fica de fora: o
# pandas formata a coluna inteira pela resolução e pela hora de todas as células.
CELL_TYPES = frozenset({str, int, float, bool, type(None), dt.date, Decimal})


class _Written(NamedTuple):
    """O último arquivo gravado: identidade, colunas gravadas e onde começa cada bloco."""

    file: tuple[int, int, int]
    columns: list[pd.Series]
    # Posição do primeiro byte de cada bloco e, no fim, o tamanho do arquivo.
    offsets: list[int]


class CsvPatcher:
    """Grava as versões seguidas do checkpoint CSV de uma execução.

    O arquivo sai byte a byte igual ao do `to_csv` do pandas. A primeira
    gravação é a do pandas. A segunda também, e com ela sai a posição de cada
    bloco de linhas, aceita só se os blocos serializados à parte dão o mesmo
    arquivo. Da terceira em diante, os blocos com alguma célula trocada são
    refeitos, e os demais, copiados do arquivo anterior.

    Depois de uma gravação que não chegou ao fim (`confirm`), as posições são
    tiradas de novo. A execução fica com a gravação do pandas até o fim quando
    as colunas mudam, quando o texto de uma célula pode depender do resto da
    coluna (`independent_cells`), quando mais da metade dos blocos mudou, caso
    em que copiar não compensa, e quando o arquivo anterior não se lê ou não é
    mais o que está no caminho.

    A célula de objetos conta como trocada quando guarda outro objeto: a lista
    alterada no lugar depois de gravada não é vista.
    """

    def __init__(self) -> None:
        self._last: _Written | None = None
        self._unconfirmed: _Written | None = None
        self._written_once = False
        self._usable = True

    def confirm(self) -> None:
        """Libera o arquivo de `write`, já no lugar e com a assinatura, para a próxima gravação."""
        self._last = self._unconfirmed

    def write(
        self,
        df: pd.DataFrame,
        path: Path,
        tmp: Path,
        render: Callable[[pd.DataFrame], pd.DataFrame],
    ) -> str | None:
        """Grava `df` em `tmp`, que quem chama põe no lugar de `path`.

        `render` dá as células como o CSV as guarda. Devolve o sha256 do
        arquivo, ou None na gravação do pandas, que não o calcula.
        """
        last, self._last, self._unconfirmed = self._last, None, None
        if last is not None:
            try:
                return self._patch(last, df, path, tmp, render)
            # O texto que o UTF-8 recusa levanta de novo na gravação inteira, com
            # a posição dele no arquivo.
            except (CannotPatchError, UnicodeEncodeError):
                self._usable = False
        frame = render(df)
        frame.to_csv(tmp, index=False)
        if self._usable and self._written_once:
            self._usable = (
                all(map(comparable, df.dtypes))
                and independent_cells(df, frame)
                and self._index(df, frame, tmp)
            )
        self._written_once = True
        return None

    def _index(self, df: pd.DataFrame, frame: pd.DataFrame, tmp: Path) -> bool:
        """Guarda a posição dos blocos de `tmp` e diz se eles remontam o arquivo."""
        header = frame.iloc[:0].to_csv(index=False).encode()
        digest, offsets = hashlib.sha256(header), [len(header)]
        for start in range(0, len(frame), BLOCK_ROWS):
            block = _block_bytes(frame, start)
            digest.update(block)
            offsets.append(offsets[-1] + len(block))
        with tmp.open("rb") as file:
            if hashlib.file_digest(file, "sha256").digest() != digest.digest():
                return False
        self._unconfirmed = _Written(_identity(tmp.stat()), snapshot(df), offsets)
        return True

    def _patch(
        self,
        last: _Written,
        df: pd.DataFrame,
        path: Path,
        tmp: Path,
        render: Callable[[pd.DataFrame], pd.DataFrame],
    ) -> str:
        """Grava `tmp` a partir do arquivo anterior e devolve o sha256."""
        columns = snapshot(df)
        dirty = dirty_blocks(columns, last.columns)
        part = df[np.isin(np.arange(len(df)) // BLOCK_ROWS, dirty)]
        frame = render(part)
        if not independent_cells(part, frame):
            raise CannotPatchError

        digest = hashlib.sha256()
        sizes = np.diff(last.offsets, prepend=0)  # o cabeçalho e cada bloco
        copied = 0  # até onde do arquivo anterior já está em `target`
        with _open_previous(path, last.file) as source, tmp.open("wb") as target:
            for position, block in enumerate(dirty):
                content = _block_bytes(frame, position * BLOCK_ROWS)
                _copy(source, target, digest, copied, last.offsets[block])
                target.write(content)
                digest.update(content)
                copied = last.offsets[block + 1]
                sizes[block + 1] = len(content)
            _copy(source, target, digest, copied, last.offsets[-1])
        self._unconfirmed = _Written(_identity(tmp.stat()), columns, np.cumsum(sizes).tolist())
        return digest.hexdigest()


class CannotPatchError(Exception):
    """A execução não pode reaproveitar o arquivo anterior."""


def _open_previous(path: Path, identity: tuple[int, int, int]) -> BinaryIO:
    """Abre o arquivo anterior, que precisa ser o que esta execução gravou."""
    try:
        if _identity(path.stat()) == identity:
            return path.open("rb")
    except OSError as error:
        raise CannotPatchError from error
    raise CannotPatchError


def _identity(stat: os.stat_result) -> tuple[int, int, int]:
    """O que distingue o arquivo gravado de outro no mesmo caminho; a troca de nome o mantém."""
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _block_bytes(frame: pd.DataFrame, start: int) -> bytes:
    return frame.iloc[start : start + BLOCK_ROWS].to_csv(index=False, header=False).encode()


def _copy(source: BinaryIO, target: BinaryIO, digest: hashlib._Hash, start: int, end: int) -> None:
    """Copia os bytes de `start` a `end`, somando-os ao hash.

    A falha de leitura e o arquivo que encolheu no meio da cópia são do arquivo
    anterior, de que a gravação inteira não depende; a de escrita sobe.
    """
    source.seek(start)
    while start < end:
        try:
            chunk = source.read(min(_COPY_BYTES, end - start))
        except OSError as error:
            raise CannotPatchError from error
        if not chunk:
            raise CannotPatchError
        target.write(chunk)
        digest.update(chunk)
        start += len(chunk)


def comparable(dtype: object) -> bool:
    """Se `_changed` compara a coluna: objetos, texto, número, bool, data ou categoria."""
    return (
        isinstance(dtype, (np.dtype, pd.DatetimeTZDtype, pd.CategoricalDtype))
        or is_string_dtype(dtype)
        or is_numeric_dtype(dtype)
    )


def snapshot(df: pd.DataFrame) -> list[pd.Series]:
    """Cópia das colunas, por posição, que a execução não altera; as células são as mesmas."""
    return [df.iloc[:, position].copy() for position in range(df.shape[1])]


def dirty_blocks(new: list[pd.Series], old: list[pd.Series]) -> list[int]:
    """Os blocos com alguma célula trocada; levanta quando a gravação inteira é o caminho."""
    if [(column.name, column.dtype) for column in new] != [
        (column.name, column.dtype) for column in old
    ]:
        raise CannotPatchError
    changed = np.zeros(len(new[0]), dtype=bool)
    for new_column, old_column in zip(new, old, strict=True):
        rows = _changed(new_column, old_column)
        # O pandas formata a coluna de data ou duração inteira junto.
        if new_column.dtype.kind in "mM" and rows.any():
            raise CannotPatchError
        changed |= rows
    dirty = np.unique(np.flatnonzero(changed) // BLOCK_ROWS).tolist()
    if 2 * len(dirty) > math.ceil(len(changed) / BLOCK_ROWS):
        raise CannotPatchError
    return dirty


def _changed(new: pd.Series, old: pd.Series) -> np.ndarray:
    """As linhas cuja célula foi trocada; na coluna de objetos, por outro objeto."""
    if new.dtype == object:
        return np.fromiter(map(is_not, new.to_numpy(), old.to_numpy()), bool, len(new))
    both_absent = (new.isna() & old.isna()).to_numpy(dtype=bool)
    different = new.array != old.array
    # A comparação com o pd.NA dá pd.NA, e a célula que ganhou ou perdeu valor mudou.
    return pd.Series(different).fillna(value=True).to_numpy(dtype=bool) & ~both_absent


def independent_cells(
    part: pd.DataFrame, frame: pd.DataFrame, cell_types: frozenset[type] = CELL_TYPES
) -> bool:
    """Se o texto de cada célula das colunas de objetos não depende do resto da coluna."""
    return all(
        cell_types.issuperset(map(type, frame.iloc[:, position].astype(object)))
        for position, dtype in enumerate(part.dtypes)
        if is_object_dtype(dtype)
    )
