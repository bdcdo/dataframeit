"""Regravação do checkpoint CSV que só serializa de novo os blocos de linhas que mudaram."""

from __future__ import annotations

import datetime as dt
import hashlib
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
_BLOCK_ROWS = 32
_COPY_BYTES = 1 << 20

# Tipos cujo texto no CSV depende só da célula. O datetime fica de fora: o
# pandas formata a coluna inteira pela resolução e pela hora de todas as células.
_CELL_TYPES = frozenset({str, int, float, bool, type(None), dt.date, Decimal})


class _Written(NamedTuple):
    """O último arquivo gravado: identidade, colunas gravadas e onde começa cada bloco."""

    file: tuple[int, int, int]
    columns: list[pd.Series]
    names: list[object]
    # Posição do primeiro byte de cada bloco e, no fim, o tamanho do arquivo.
    offsets: list[int]


class CsvPatcher:
    """Grava as versões seguidas do checkpoint CSV de uma execução.

    O arquivo sai byte a byte igual ao do `to_csv` do pandas. A primeira
    gravação é a do pandas. A segunda também, e com ela sai a posição de cada
    bloco de linhas, aceita só se os blocos serializados à parte dão o mesmo
    arquivo. Da terceira em diante, os blocos com alguma célula trocada são
    refeitos, e os demais, copiados do arquivo anterior.

    A gravação volta a ser a do pandas quando a anterior não chegou ao fim
    (`confirm`) ou quando as colunas mudam. Ela fica com a do pandas até o fim
    da execução quando o texto de uma célula pode depender do resto da coluna
    (`_independent_cells`), quando mais da metade dos blocos mudou, caso em
    que copiar não compensa, e quando o arquivo anterior não se lê ou não é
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
                digest = self._patch(last, df, path, tmp, render)
            except _CannotPatchError:
                self._usable = False
            else:
                if digest is not None:
                    return digest
        frame = render(df)
        frame.to_csv(tmp, index=False)
        if self._usable and self._written_once:
            self._usable = (
                all(map(_comparable, df.dtypes))
                and _independent_cells(df, frame)
                and self._index(df, frame, tmp)
            )
        self._written_once = True
        return None

    def _index(self, df: pd.DataFrame, frame: pd.DataFrame, tmp: Path) -> bool:
        """Guarda a posição dos blocos de `tmp` e diz se eles remontam o arquivo."""
        header = frame.iloc[:0].to_csv(index=False).encode()
        digest, offsets = hashlib.sha256(header), [len(header)]
        for start in range(0, len(frame), _BLOCK_ROWS):
            block = _block_bytes(frame, start)
            digest.update(block)
            offsets.append(offsets[-1] + len(block))
        with tmp.open("rb") as file:
            if hashlib.file_digest(file, "sha256").digest() != digest.digest():
                return False
        self._unconfirmed = _Written(
            _identity(tmp.stat()), _snapshot(df), list(df.columns), offsets
        )
        return True

    def _patch(
        self,
        last: _Written,
        df: pd.DataFrame,
        path: Path,
        tmp: Path,
        render: Callable[[pd.DataFrame], pd.DataFrame],
    ) -> str | None:
        """Grava `tmp` a partir do arquivo anterior e devolve o sha256, ou None se as colunas mudaram."""
        columns = _snapshot(df)
        if list(df.columns) != last.names or [column.dtype for column in columns] != [
            column.dtype for column in last.columns
        ]:
            return None
        changed = np.zeros(len(df), dtype=bool)
        for new, old in zip(columns, last.columns, strict=True):
            rows = _changed(new, old)
            # O pandas formata a coluna de data ou duração inteira junto.
            if new.dtype.kind in "mM" and rows.any():
                raise _CannotPatchError
            changed |= rows
        dirty = np.unique(np.flatnonzero(changed) // _BLOCK_ROWS).tolist()
        if 2 * len(dirty) >= len(last.offsets):
            raise _CannotPatchError
        blocks: dict[int, bytes] = {}
        if dirty:
            rows = np.isin(np.arange(len(df)) // _BLOCK_ROWS, dirty)
            part = df[rows]
            try:
                frame = render(part)
                blocks = {
                    block: _block_bytes(frame, position * _BLOCK_ROWS)
                    for position, block in enumerate(dirty)
                }
            except UnicodeEncodeError as error:
                # A gravação inteira levanta o mesmo erro, com a posição no arquivo dela.
                raise _CannotPatchError from error
            if not _independent_cells(part, frame):
                raise _CannotPatchError

        digest = hashlib.sha256()
        offsets = [last.offsets[0]]
        with _open_previous(path, last.file) as source, tmp.open("wb") as target:
            copied = 0  # até onde do arquivo anterior já está em `target`
            for block in range(len(last.offsets) - 1):
                start, end = last.offsets[block], last.offsets[block + 1]
                content = blocks.get(block)
                if content is not None:
                    _copy(source, target, digest, copied, start)
                    target.write(content)
                    digest.update(content)
                    copied = end
                offsets.append(offsets[-1] + (end - start if content is None else len(content)))
            _copy(source, target, digest, copied, last.offsets[-1])
        self._unconfirmed = _Written(_identity(tmp.stat()), columns, last.names, offsets)
        return digest.hexdigest()


class _CannotPatchError(Exception):
    """A execução não pode reaproveitar o arquivo anterior."""


def _open_previous(path: Path, identity: tuple[int, int, int]) -> BinaryIO:
    """Abre o arquivo anterior, que precisa ser o que esta execução gravou."""
    try:
        if _identity(path.stat()) == identity:
            return path.open("rb")
    except OSError as error:
        raise _CannotPatchError from error
    raise _CannotPatchError


def _identity(stat: os.stat_result) -> tuple[int, int, int]:
    """O que distingue o arquivo gravado de outro no mesmo caminho; a troca de nome o mantém."""
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _block_bytes(frame: pd.DataFrame, start: int) -> bytes:
    return frame.iloc[start : start + _BLOCK_ROWS].to_csv(index=False, header=False).encode()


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
            raise _CannotPatchError from error
        if not chunk:
            raise _CannotPatchError
        target.write(chunk)
        digest.update(chunk)
        start += len(chunk)


def _comparable(dtype: object) -> bool:
    """Se `_changed` compara a coluna: objetos, texto, número, bool, data ou categoria."""
    return (
        isinstance(dtype, (np.dtype, pd.DatetimeTZDtype, pd.CategoricalDtype))
        or is_string_dtype(dtype)
        or is_numeric_dtype(dtype)
    )


def _snapshot(df: pd.DataFrame) -> list[pd.Series]:
    """Cópia das colunas, por posição, que a execução não altera; as células são as mesmas."""
    return [df.iloc[:, position].copy() for position in range(df.shape[1])]


def _changed(new: pd.Series, old: pd.Series) -> np.ndarray:
    """As linhas cuja célula foi trocada; na coluna de objetos, por outro objeto."""
    if new.dtype == object:
        return np.fromiter(map(is_not, new.to_numpy(), old.to_numpy()), bool, len(new))
    both_absent = (new.isna() & old.isna()).to_numpy(dtype=bool)
    different = new.array != old.array
    # A comparação com o pd.NA dá pd.NA, e a célula que ganhou ou perdeu valor mudou.
    return pd.Series(different).fillna(value=True).to_numpy(dtype=bool) & ~both_absent


def _independent_cells(part: pd.DataFrame, frame: pd.DataFrame) -> bool:
    """Se o texto de cada célula das colunas de objetos não depende do resto da coluna."""
    return all(
        _CELL_TYPES.issuperset(map(type, frame.iloc[:, position].astype(object)))
        for position, dtype in enumerate(part.dtypes)
        if is_object_dtype(dtype)
    )
