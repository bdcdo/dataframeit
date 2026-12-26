"""Utilitários gerais para DataFrameIt.

Este módulo contém funções utilitárias para:
- Parse de JSON de respostas de LLM
- Verificação de dependências
- Conversão entre pandas e polars
- Conversão de Series, listas e dicionários
- Normalização de estruturas Python (listas, dicionários, tuplas)
"""

from __future__ import annotations

import ast
import collections.abc
import datetime as dt
import functools
import hashlib
import inspect
import json
import math
import numbers
import re
import sys
import types
import typing
import warnings
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast, get_args, get_origin, overload

import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype, is_string_dtype
from pydantic import BaseModel, Field, create_model

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Collection, Generator, Hashable, Mapping

    from pandas.api.typing import JsonReader
    from pandas.io.parsers import TextFileReader
    from polars import DataFrame as PolarsDataFrame
    from polars import Series as PolarsSeries
    from pydantic.fields import FieldInfo

    # Tudo o que `read_df` pode devolver: o DataFrame e o que o leitor do pandas
    # devolve no lugar dele. O parâmetro do JsonReader fica Any, porque é um no
    # pandas e outro no pandas-stubs.
    _ReadResult = (
        pd.DataFrame | pd.Series | dict[int | str, pd.DataFrame] | TextFileReader | JsonReader[Any]
    )

# Import opcional de Polars
try:
    import polars as pl
except ImportError:
    pl = None


# Tipos de dados originais suportados
ORIGINAL_TYPE_PANDAS_DF = "pandas_dataframe"
ORIGINAL_TYPE_POLARS_DF = "polars_dataframe"
ORIGINAL_TYPE_PANDAS_SERIES = "pandas_series"
ORIGINAL_TYPE_POLARS_SERIES = "polars_series"
ORIGINAL_TYPE_LIST = "list"
ORIGINAL_TYPE_DICT = "dict"

# Coluna padrão usada para dados convertidos
DEFAULT_TEXT_COLUMN = "_texto"
TOKEN_COLUMNS = (
    "_input_tokens",
    "_cached_input_tokens",
    "_output_tokens",
    "_reasoning_tokens",
)

# Entradas convertidas para DataFrame com a coluna interna de texto.
_TEXT_COLUMN_INPUTS = (
    ORIGINAL_TYPE_PANDAS_SERIES,
    ORIGINAL_TYPE_POLARS_SERIES,
    ORIGINAL_TYPE_LIST,
    ORIGINAL_TYPE_DICT,
)
_POLARS_INPUTS = (ORIGINAL_TYPE_POLARS_DF, ORIGINAL_TYPE_POLARS_SERIES)

_READERS = {
    ".xlsx": pd.read_excel,
    ".xls": pd.read_excel,
    ".csv": pd.read_csv,
    ".parquet": pd.read_parquet,
    ".json": pd.read_json,
}
# Tipados como chamável genérico: com **kwargs, o ty não escolhe entre as
# sobrecargas de read_csv e read_excel, que variam com a versão do pandas.
_TEXT_READERS: dict[str, Callable[..., pd.DataFrame]] = {
    ".csv": pd.read_csv,
    ".xlsx": pd.read_excel,
    ".xls": pd.read_excel,
}


@dataclass
class ConversionInfo:
    """Informações sobre a conversão de dados para pandas DataFrame."""

    original_type: str
    original_index: pd.Index | list[Any] | None = None  # Índice da pandas.Series de entrada
    series_name: Hashable | None = None  # Nome original da Series (se aplicável)
    # DataFrame polars de entrada, de onde a saída tira as colunas que a execução não escreve
    polars_frame: PolarsDataFrame | None = None


def parse_json(resposta: str) -> dict[str, Any]:
    """Extrai e faz parse de JSON da resposta de um LLM.

    Args:
        resposta: Texto da resposta do LLM.

    Returns:
        Dicionário com os dados do JSON.

    Raises:
        ValueError: Se o JSON não puder ser extraído ou decodificado.
    """
    content = str(resposta)

    # Tentar extrair JSON de bloco de código markdown
    match = re.search(r"```json\n(.*?)\n```", content, re.DOTALL)
    if match:
        json_string = match.group(1).strip()
    else:
        # Tentar extrair entre chaves, procurando a que fecha depois da que abre
        start = content.find("{")
        end = content.rfind("}", start + 1)
        json_string = content[start : end + 1] if start != -1 and end != -1 else content.strip()

    try:
        return json.loads(json_string)
    except json.JSONDecodeError as e:
        msg = f"Falha ao decodificar JSON. Erro: {e}. Resposta: '{json_string[:200]}'..."
        raise ValueError(msg) from e


def to_pandas(
    data: object,
    model_columns: Mapping[str, object] = types.MappingProxyType({}),
) -> tuple[pd.DataFrame, ConversionInfo]:
    """Converte dados para pandas DataFrame.

    Suporta:
    - pandas.DataFrame
    - polars.DataFrame
    - pandas.Series
    - polars.Series
    - list (de strings)
    - dict (valores são os textos)

    Args:
        data: Dados a serem convertidos.
        model_columns: Anotação de cada campo do modelo, pelo nome. Na entrada
            polars, a coluna de campo que admite `int` chega ao pandas com os
            valores do polars, e a de campo float, com None no nulo, como em
            `_python_values`.

    Returns:
        Tupla (DataFrame pandas, ConversionInfo com metadados da conversão).

    Raises:
        TypeError: Se o tipo não for suportado.
    """
    # pandas DataFrame
    if isinstance(data, pd.DataFrame):
        return data, ConversionInfo(original_type=ORIGINAL_TYPE_PANDAS_DF)

    # polars DataFrame
    if pl is not None and isinstance(data, pl.DataFrame):
        df = _python_values(data, model_columns)
        # O to_pandas entrega a lista de uma coluna List ou Array, e a de dentro
        # de um Struct, como array do numpy, que muda o valor: a data vira
        # datetime64, o datetime com fuso passa a UTC sem o fuso, e o inteiro
        # ao lado de um nulo vira float. A retomada validaria essa forma, e a
        # linha processada de uma saída polars voltaria recusada ou com outra
        # hora. O to_list do polars dá os objetos Python que o modelo devolveu.
        for col, dtype in data.schema.items():
            if isinstance(dtype, (pl.List, pl.Array, pl.Struct)):
                df[col] = pd.Series(data[col].to_list())
        return df, ConversionInfo(original_type=ORIGINAL_TYPE_POLARS_DF, polars_frame=data)

    # pandas Series
    if isinstance(data, pd.Series):
        df = pd.DataFrame({DEFAULT_TEXT_COLUMN: data})
        return df, ConversionInfo(
            original_type=ORIGINAL_TYPE_PANDAS_SERIES,
            original_index=data.index.copy(),
            series_name=data.name,
        )

    # polars Series
    if pl is not None and isinstance(data, pl.Series):
        df = pd.DataFrame({DEFAULT_TEXT_COLUMN: data.to_list()})
        return df, ConversionInfo(
            original_type=ORIGINAL_TYPE_POLARS_SERIES,
            series_name=data.name,
        )

    # list
    if isinstance(data, list):
        df = pd.DataFrame({DEFAULT_TEXT_COLUMN: data})
        return df, ConversionInfo(original_type=ORIGINAL_TYPE_LIST)

    # dict
    if isinstance(data, dict):
        keys = list(data.keys())
        values = list(data.values())
        # tupleize_cols=False: com chaves-tupla, o pd.Index padrão criaria um
        # MultiIndex, e a saída mudaria de forma para o usuário. O None, que o
        # teste de mutação põe no lugar do False, também é falso.
        index = pd.Index(
            keys,
            tupleize_cols=False,  # pragma: no mutate
        )
        df = pd.DataFrame({DEFAULT_TEXT_COLUMN: values}, index=index)
        return df, ConversionInfo(original_type=ORIGINAL_TYPE_DICT)

    msg = (
        f"Tipo não suportado: {type(data).__name__}. "
        "Use pandas.DataFrame, polars.DataFrame, pandas.Series, polars.Series, list ou dict."
    )
    raise TypeError(msg)


def _python_values(data: PolarsDataFrame, model_columns: Mapping[str, object]) -> pd.DataFrame:
    """Converte o DataFrame polars para pandas, sem confundir o nulo com o valor em dois campos.

    O `to_pandas()` do polars leva a coluna inteira com nulo a float64, que
    arredonda o inteiro acima de 2**53. Na coluna de campo que admite `int`
    (`_admits_int`), a execução sem interrupção grava inteiros Python e None, e
    a coluna relida vem assim, em dtype object. A coluna sem nulo também é
    trocada, porque o int64 do numpy não passa num modelo com strict=True, que
    acusaria a linha processada como incompatível. Com outra anotação, o
    inteiro relido não diz o mesmo que o valor validado e fica na coluna: o 1
    de um campo bool e o inteiro grande de um campo float saem numa coluna
    Object ao lado das respostas novas, e o bool com strict=True é acusado como
    incompatível.

    O mesmo `to_pandas()` põe NaN no nulo da coluna de números, e o NaN que o
    modelo devolveu num campo float não se distinguiria da linha pendente. Na
    coluna de campo que guarda o NaN (`_keeps_nan`) e não admite int, o nulo
    volta None, e os demais valores ficam como o `to_pandas()` os dá.
    """
    df = data.to_pandas()
    for col, annotation in model_columns.items():
        if col not in data.columns:
            continue
        if _admits_int(annotation):
            df[col] = pd.Series(data[col].to_list(), dtype=object)
        elif _keeps_nan(annotation):
            df[col] = df[col].astype(object).where(data[col].is_not_null().to_numpy(), None)
    return df


# Os tipos cujo valor o CSV devolve em texto ao lado de um texto na mesma coluna.
_NUMBER_CLASSES = (int, float, bool)


def _members(annotation: object) -> list[object]:
    """Os membros da união, ou a própria anotação, cada um por `_without_optional`."""
    annotation = _without_optional(annotation)
    if get_origin(annotation) in (typing.Union, types.UnionType):
        return [_without_optional(arg) for arg in get_args(annotation)]
    return [annotation]


def _admits_int(annotation: object) -> bool:
    """Se a anotação é `int`, o `Literal` com algum int, ou a união com um deles entre os membros.

    O bool é subclasse de int, e o `Literal[True]` não conta.
    """
    return any(
        member is int
        or (
            get_origin(member) is typing.Literal
            and any(type(arg) is int for arg in get_args(member))
        )
        for member in _members(annotation)
    )


def _admits_any(annotation: object) -> bool:
    """Se a anotação é `Any` ou `object`, ou a união com um deles entre os membros.

    O campo aceita qualquer valor, e a validação não diz em que forma a célula
    relida de um arquivo deveria estar.
    """
    return any(member is typing.Any or member is object for member in _members(annotation))


# Os tipos sem estrutura que a união com `str` grava ao lado do texto na mesma coluna.
_SCALAR_CLASSES = (*_NUMBER_CLASSES, Decimal, dt.date, dt.datetime, dt.time)


def _mixes_text_and_scalar(annotation: object) -> bool:
    """Se a anotação é a união de `str` com número, bool, `Decimal`, data, hora ou `Literal`.

    Sem outro tipo além de None, e sem contar a união que só aceita texto, como
    a de `str` com um `Literal` de textos. O CSV e o XLSX não dizem se a célula
    `123` guarda o número ou o texto, e o leitor devolve ausente o texto "N/A":
    o checkpoint grava entre aspas o texto que o leitor trocaria
    (`_quoted_scalar_text`).
    """
    members = _members(annotation)
    others = [member for member in members if member is not str and member is not type(None)]
    return (
        str in members
        and not accepts_only_text(annotation)
        and all(
            member in _SCALAR_CLASSES or get_origin(member) is typing.Literal for member in others
        )
    )


def _admits_decimal(annotation: object) -> bool:
    """Se a anotação é `Decimal`, ou a união com ele entre os membros."""
    return any(member is Decimal for member in _members(annotation))


def _accepts_only_decimal(annotation: object) -> bool:
    """Se a anotação é `Decimal`, sozinho ou com None."""
    return _members(annotation) == [Decimal]


def _excluded_fields(model: type[BaseModel]) -> frozenset[str]:
    """Os campos com exclude=True, que não saem no model_dump e que a execução não grava."""
    return frozenset(
        field_name for field_name, field in model.model_fields.items() if field.exclude is True
    )


def _dropped_by_model_serializer(
    model: type[BaseModel], excluded_fields: frozenset[str]
) -> frozenset[str]:
    """Os campos que o @model_serializer do modelo tira do dump.

    O serializador recebe a instância com None em todos os campos, e o campo
    que falta no dump dela é o que ele tira sem olhar a resposta. O que ele
    tira só com alguns valores não se separa assim e é conferido como os
    outros; o serializador ou o model_post_init que cai com None não tira
    nenhum. O campo com exclude=True não chega ao serializador e não conta.
    Os avisos do pydantic sobre o None num campo de outro tipo não saem ao
    usuário.
    """
    if not model.__pydantic_decorators__.model_serializers:
        return frozenset()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probe = model.model_construct(**dict.fromkeys(model.model_fields))
            dumped = probe.model_dump(by_alias=False).keys()
    except Exception:  # noqa: BLE001 (o serializador e o model_post_init são do usuário e podem cair com o None)
        return frozenset()
    return frozenset(model.model_fields).difference(dumped, excluded_fields)


class _DefaultFactoryError(Exception):
    """Identifica o campo cuja fábrica falhou durante a validação da retomada."""

    def __init__(self, field_name: str) -> None:
        self.field_name = field_name
        super().__init__(field_name)


_DefaultValue = TypeVar("_DefaultValue")


def _guard_default_factory(
    field_name: str, factory: Callable[..., _DefaultValue]
) -> Callable[..., _DefaultValue]:
    """Identifica a fábrica que levantou sem mudar os dados que o Pydantic passa a ela."""

    @functools.wraps(factory)
    def guarded(*args: Any, **kwargs: Any) -> _DefaultValue:
        try:
            return factory(*args, **kwargs)
        except Exception as error:
            raise _DefaultFactoryError(field_name) from error

    return guarded


@functools.lru_cache(maxsize=256)
def _skipping_model(
    model: type[BaseModel],
    skipped: frozenset[str],
    hidden: frozenset[str],
    guarded: frozenset[str] = frozenset(),
) -> type[BaseModel]:
    """O modelo de validação de uma linha com campos sem resposta trocados por `Any = None`.

    Os de `skipped`, como o pulado pela condição, saem no dump como None. Os
    de `hidden`, como o obrigatório fora do dump, ficam fora dele, longe do
    serializador do campo, salvo o que o @model_serializer tira, que chega a
    ele como na execução, com o None no lugar do valor. Nos dois, o None não
    passa pelos validadores do campo, nem com o validate_default do modelo.
    Na retomada, as fábricas dos campos de `guarded` identificam o campo se falharem.
    """
    if not skipped and not hidden and not guarded:
        return model
    serializer_dropped = _dropped_by_model_serializer(model, _excluded_fields(model))
    fields: dict[str, tuple[Any, FieldInfo | None]] = {
        field_name: (
            Any,
            Field(None, exclude=field_name not in serializer_dropped, validate_default=False),
        )
        if field_name in hidden
        else (Any, Field(None, validate_default=False))
        for field_name in skipped | hidden
    }
    for field_name in guarded:
        field = copy(model.model_fields[field_name])
        factory = _guard_default_factory(
            field_name, cast("Callable[..., Any]", field.default_factory)
        )
        field.default_factory = factory
        # O Pydantic remonta o campo a partir dos atributos explícitos do FieldInfo.
        field._attributes_set = {**field._attributes_set, "default_factory": factory}  # noqa: SLF001
        fields[field_name] = (field.annotation, field)
    # Campos por **kwargs, que o ty não casa com as sobrecargas de create_model.
    return create_model(  # ty: ignore[no-matching-overload]
        f"{model.__name__}Skipped", __base__=model, **fields
    )


def _keeps_nan(annotation: object) -> bool:
    """Se a coluna do campo guarda o NaN como valor: a anotação admite float e não é estrutura.

    O NaN é um float que o modelo devolve, e ao lado dele o nulo da linha
    pendente ou da resposta None é None, desde que a coluna não passe por
    nenhuma conversão que troque um pelo outro. A entrada polars restaura o
    None (`_python_values`), e a saída polars não troca o NaN por nulo
    (`_to_polars`). A estrutura (lista, dict, tupla ou submodelo) fica de fora,
    porque a retomada normaliza a coluna dela com `Series.apply`, que reinfere
    o tipo e leva o None de uma coluna de números a NaN. O `Any` também fica,
    porque a coluna dele chega da entrada polars com qualquer tipo, e o
    `to_pandas` põe NaN no nulo de uma coluna de texto.
    """
    return any(member is float for member in _members(annotation)) and not is_complex_type(
        annotation
    )


def from_pandas(
    df: pd.DataFrame,
    conversion_info: ConversionInfo | bool,  # noqa: FBT001 (bool aceito por retrocompatibilidade)
    status_col: str = "_dataframeit_status",
    model_columns: Mapping[str, object] = types.MappingProxyType({}),
) -> pd.DataFrame | PolarsDataFrame:
    """Converte DataFrame pandas de volta para o formato original.

    Remove automaticamente as colunas internas de controle (_dataframeit_status
    e _error_details) se não houver erros nem linhas pendentes.

    Args:
        df: DataFrame pandas processado.
        conversion_info: ConversionInfo com metadados da conversão original,
                        ou bool para retrocompatibilidade (True = era polars).
        status_col: Nome da coluna de status (o `status_column` do usuário).
        model_columns: Anotação de cada campo do modelo que a execução gravou, pelo
                        nome. Na saída polars, só eles e as colunas de controle são
                        convertidos do pandas, e a anotação entra em `_to_polars`.

    Returns:
        Dados no formato original (DataFrame, Series, list ou dict).
    """
    # Retrocompatibilidade: aceita bool (was_polars)
    if isinstance(conversion_info, bool):
        was_polars = conversion_info
        conversion_info = ConversionInfo(
            original_type=ORIGINAL_TYPE_POLARS_DF if was_polars else ORIGINAL_TYPE_PANDAS_DF
        )

    df = _drop_idle_control_columns(df, status_col)

    # Series, list e dict viram DataFrame sem a coluna interna de texto; a
    # pandas.Series recupera o índice original.
    original_type = conversion_info.original_type
    if original_type in _TEXT_COLUMN_INPUTS and DEFAULT_TEXT_COLUMN in df.columns:
        df = df.drop(columns=[DEFAULT_TEXT_COLUMN])
    if original_type == ORIGINAL_TYPE_PANDAS_SERIES and conversion_info.original_index is not None:
        df.index = conversion_info.original_index

    df = _reorder_columns(df, status_col)
    if original_type in _POLARS_INPUTS and pl is not None:
        untouched = _untouched_columns(conversion_info.polars_frame, status_col, model_columns)
        columns = []
        as_object = []
        for col in df.columns:
            if col in untouched:
                columns.append(untouched[col])
                continue
            values = _enums_by_value(df[col])
            # As chamadas ao provedor já foram feitas, e a coluna que o polars ou o
            # pyarrow recusam, seja qual for a exceção (ValueError, TypeError,
            # OverflowError, ComputeError), sai Object em vez de derrubar a saída.
            # O pânico do polars, como o do Decimal acima de 38 dígitos, que o
            # pyarrow entrega em 256 bits, herda de BaseException e é capturado
            # pelo nome; capturar BaseException engoliria o KeyboardInterrupt. O
            # polars ainda escreve a mensagem do pânico no stderr.
            try:
                columns.append(_to_polars(values, model_columns.get(col)))
            except (Exception, pl.exceptions.PanicException):  # noqa: BLE001 (a recusa muda de tipo com os valores)
                # Há versões do polars em que o construtor de Series inspeciona os
                # valores mesmo com dtype=pl.Object: quando o primeiro valor não nulo
                # é membro de Enum, troca cada valor pelo `.value`, e levanta erro no
                # que não o tem, como o None. O map_elements guarda o que a função
                # devolve, sem inspecionar.
                items = values.tolist()
                positions = pl.Series(col, range(len(items)))
                columns.append(positions.map_elements(items.__getitem__, return_dtype=pl.Object))
                as_object.append(col)
        if as_object:
            warnings.warn(
                f"As colunas {as_object} têm valores de tipos que o polars não reúne numa "
                "coluna tipada e saem com o tipo Object, com os objetos Python que o modelo "
                "devolveu, exceto o Enum fora de lista ou dict, que sai pelo valor. Converta-as "
                "antes de gravar em arquivo.",
                stacklevel=_user_stacklevel(),
            )
        return pl.DataFrame(columns)
    return df


def _drop_idle_control_columns(df: pd.DataFrame, status_col: str) -> pd.DataFrame:
    """Remove as colunas de status e de erro quando não há erro nem linha pendente.

    A linha sem status é a que uma interrupção deixou para `resume=True`, e sem
    a coluna ela não se distingue das processadas.
    """
    error_col = "_error_details"
    if status_col not in df.columns:
        return df
    has_errors = (df[status_col] == "error").any()
    has_pending = df[status_col].isna().any()
    has_error_details = error_col in df.columns and df[error_col].notna().any()
    if has_errors or has_pending or has_error_details:
        return df
    return df.drop(columns=[c for c in [status_col, error_col] if c in df.columns])


def _enums_by_value(values: pd.Series) -> pd.Series:
    """Troca o Enum pelo valor numa coluna de objetos.

    O Arrow não tipa o membro de um Enum, e é pelo valor que o checkpoint o
    grava. O Enum dentro de lista ou dict fica como está, e a coluna sai Object.
    A Series é montada com dtype=object porque `Series.map` voltaria a inferir
    o tipo e levaria o inteiro com None a float.
    """
    if values.dtype != object:
        return values
    return pd.Series(
        [value.value if isinstance(value, Enum) else value for value in values],
        name=values.name,
        dtype=object,
    )


def _json_default(value: object) -> object:
    """O que json.dumps não serializa: conjunto e sequência como lista, mapping como dict, numpy pelo tolist.

    O conjunto vira lista em ordem fixa, a do texto JSON de cada item. A ordem
    em que um set de textos é percorrido muda de um processo para outro, com o
    hash dos textos, e a lista que a retomada relê do checkpoint só diz o mesmo
    que o conjunto validado (`_same_json`) quando os dois saem na mesma ordem.
    O texto JSON também ordena itens de tipos que não se comparam, como 1 e "a".

    O tolist dá lista ao array e número ou bool do Python ao escalar do numpy,
    que pelo texto voltaria "5" ou "True". Ele vem antes do ramo de estrutura
    porque sabe montar a lista aninhada de um buffer de mais de uma dimensão,
    como a memoryview, que o list() não percorre.

    A outra coleção de `_is_structure_class`, como o deque ou o UserDict, vai
    como lista ou dict, e não pelo repr, que a retomada não lê de volta. O Enum
    vai pelo valor porque é o que a validação do campo aceita de volta; o texto
    dele ("Cor.AZUL") não valida. O resto vai como texto.
    """
    if isinstance(value, collections.abc.Set):
        return sorted(value, key=lambda item: json.dumps(item, default=_json_default))
    if isinstance(value, Enum):
        return value.value
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    if isinstance(value, collections.abc.Mapping):
        return dict(value)
    if isinstance(value, collections.abc.Sequence) and not isinstance(value, _TEXT_CLASSES):
        return list(value)
    return str(value)


def _resolved(annotation: object, localns: Mapping[str, object] | None = None) -> object:
    """A anotação sem NewType, apelido `type` e TypeVar, pelo tipo a que eles se referem.

    É o ponto único em que os helpers deste módulo que inspecionam anotação
    resolvem os três, a cada nível, antes de olhar a origem ou os argumentos.
    O NewType guarda o tipo em `__supertype__`, e o apelido, em `__value__`. O
    apelido é reconhecido pelo nome da classe, porque o de `type X = ...` e o
    `TypeAliasType` do typing_extensions são classes diferentes com esse mesmo
    nome, e nenhum é instância da classe do outro. O atributo `__value__` não
    basta, porque uma classe qualquer pode ter um com esse nome.

    O apelido genérico usado com argumentos, como `Opcional[int]` de
    `type Opcional[T] = T | None`, tem o apelido como origem, e o `__value__`
    dele traz os parâmetros por substituir (ver `_alias_applied`). O TypeVar
    que fica sem argumento, como o do modelo genérico sem parâmetro, vale o
    tipo com que o pydantic o valida (`_typevar_validated_as`). A referência
    em texto no tipo de qualquer dos três, como o `bound="Item"` do TypeVar,
    é trocada pelo tipo, procurado em `localns` e no módulo em que o tipo
    nomeado foi declarado (`_evaluated`).
    """
    while True:
        if isinstance(annotation, typing.TypeVar):
            annotation = _named_type(_typevar_validated_as(annotation), annotation, localns)
        elif isinstance(annotation, typing.NewType):
            annotation = _named_type(annotation.__supertype__, annotation, localns)
        elif type(annotation).__name__ == "TypeAliasType":
            annotation = _alias_value(annotation, localns)
        elif type(get_origin(annotation)).__name__ == "TypeAliasType":
            annotation = _alias_applied(get_origin(annotation), get_args(annotation), localns)
        else:
            return annotation


def _alias_value(alias: object, localns: Mapping[str, object] | None = None) -> Any:  # noqa: ANN401 (anotação de tipo arbitrária)
    """O `__value__` do apelido `type` com as referências em texto trocadas pelos tipos.

    O valor guarda como texto a referência adiantada, como o `"Item"` de
    `TypeAliasType("Itens", list["Item"])`, e o valor inteiro escrito entre
    aspas. O nome é procurado no módulo em que o apelido foi declarado, entre
    os parâmetros dele e no próprio nome dele, o do apelido recursivo; com
    `localns`, antes do módulo, também nesses nomes. O apelido não guarda o
    escopo da função em que foi declarado, e o nome que só existe ali não é
    achado: o erro diz qual é, porque o submodelo atrás dele ficaria fora da
    configuração por campo sem aviso.
    """
    own = {param.__name__: param for param in alias.__type_params__}  # ty: ignore[missing-attribute]
    name = alias.__name__  # ty: ignore[missing-attribute]
    try:
        return _evaluated(
            alias.__value__,  # ty: ignore[missing-attribute]
            alias,
            {**(localns or {}), **own, name: alias},
        )
    except NameError as error:
        msg = (
            f"O apelido de tipo '{name}' se refere a um nome por texto que não foi "
            f"encontrado no módulo '{alias.__module__}': {error}. Declare o apelido "
            "depois da classe e sem aspas, ou declare os dois no nível do módulo."
        )
        raise TypeError(msg) from error


def _named_type(value: object, named: object, localns: Mapping[str, object] | None) -> object:
    """O tipo `value` do NewType ou do TypeVar `named`, com a referência em texto trocada.

    O nome é procurado como o do apelido (`_evaluated`). A referência que não
    se resolve fica como está, e o tipo atrás dela não é visto: o pydantic a
    procura no escopo do modelo, que o NewType e o TypeVar declarados em outro
    módulo não conhecem, e o parâmetro de `class Caixa[T: "Item"]` nem diz em
    que módulo foi declarado. A que volta ao próprio `named` também fica.
    """
    try:
        evaluated = _evaluated(value, named, localns)
    except Exception:  # noqa: BLE001 (o texto é do usuário: nome que falta, atributo, sintaxe)
        return value
    return value if evaluated is named else evaluated


def _evaluated(value: object, named: object, localns: Mapping[str, object] | None = None) -> Any:  # noqa: ANN401 (anotação de tipo arbitrária)
    """O tipo `value`, de `named`, com as referências em texto trocadas pelos tipos.

    `named` é o apelido `type`, o NewType ou o TypeVar que guarda `value`, e o
    nome em texto é procurado em `localns` e no módulo em que `named` foi
    declarado. Levanta o NameError do nome que não é achado.
    """
    name = named.__name__  # ty: ignore[missing-attribute]
    # O TypeVar criado fora de um módulo, como no `exec`, tem None no lugar do nome.
    module = sys.modules.get(named.__module__)
    return typing.get_type_hints(
        types.SimpleNamespace(__annotations__={name: value}),
        globalns=vars(module) if module is not None else {},
        localns=dict(localns or {}),
        include_extras=True,
    )[name]


def _refuse_shadowed_name(annotation: object, owner: type[BaseModel]) -> None:
    """Recusa a referência em texto que o modelo dono resolve para outra classe.

    Vale para o texto dentro de um apelido `type`, de um NewType ou de um
    TypeVar, em qualquer nível da anotação. O pydantic procura o nome primeiro
    no próprio modelo e no escopo em que ele foi declarado, e `_resolved`, que
    não recebe o modelo, só no módulo do tipo nomeado. Com uma classe de mesmo
    nome dentro da função e outra no módulo, o modelo valida com a de dentro, e
    a configuração por campo leria a do módulo, sem aviso.

    O modelo declarado no nível do módulo não tem esse escopo e passa direto. A
    referência que o módulo não resolve fica de fora (`_shadowed`): a do
    apelido já é recusada onde ele é lido (`_alias_value`), e a do NewType e do
    TypeVar fica como está (`_named_type`).
    """
    parent = owner.__pydantic_parent_namespace__
    if parent is None:
        return
    local = {
        name: value() if type(value).__name__.endswith("WeakRef") else value
        for name, value in parent.items()
    }
    # O teste de mutação troca o modelo por None, que o texto também resolve
    # para outra coisa que a classe do módulo, e a recusa sai igual.
    local[owner.__name__] = owner  # pragma: no mutate
    try:
        by_module = _expanded(annotation, None)
        by_owner = _expanded(annotation, local)
    except TypeError:
        return
    if _shadowed(by_owner, by_module):
        msg = (
            f"A anotação {annotation!r} do modelo '{owner.__name__}' usa um apelido de tipo, "
            "um NewType ou um TypeVar com referência em texto a um nome que é uma classe no "
            "escopo em que o modelo foi declarado e outra no módulo do tipo nomeado: o "
            "modelo valida com a primeira, e a configuração por campo leria a segunda. "
            "Declare o tipo sem aspas, ou dê nomes diferentes às duas classes."
        )
        raise TypeError(msg)


def _expanded(
    annotation: object, localns: Mapping[str, object] | None, seen: tuple[object, ...] = ()
) -> object:
    """A anotação com os tipos nomeados resolvidos em todo nível, para comparar duas resoluções.

    Cada nível com argumentos vira a tupla dos argumentos expandidos. Do
    `Annotated` só entra o tipo: o metadado não é anotação, e o tipo nomeado
    que estiver ali não é lido pelo pydantic nem pela configuração por campo.
    O valor do `Literal` entra como está, igual nas duas resoluções. O apelido
    recursivo, que volta a um nível já aberto, para ali.
    """
    resolved = _resolved(annotation, localns)
    args = get_args(resolved)
    if not args or resolved in seen:
        return resolved
    if get_origin(resolved) is typing.Annotated:
        args = args[:1]
    return tuple(_expanded(arg, localns, (*seen, resolved)) for arg in args)


def _shadowed(by_owner: object, by_module: object) -> bool:
    """Se as duas expansões (`_expanded`) dão classes diferentes em algum ramo.

    O ramo que o módulo deixa em texto fica de fora: ali a configuração por
    campo não lê classe nenhuma. Os demais se comparam um a um, e a referência
    sem resolver num deles não esconde a classe trocada em outro. Quando as
    duas expansões não têm a mesma forma, como a união que o escopo do modelo
    reduz a um membro só, os ramos não se casam, e o texto em qualquer ponto do
    lado do módulo deixa a anotação de fora.
    """
    if (
        isinstance(by_owner, tuple)
        and isinstance(by_module, tuple)
        and len(by_owner) == len(by_module)
    ):
        # As duas tuplas têm o mesmo tamanho, e o strict do zip nunca levanta.
        return any(
            _shadowed(*pair)
            for pair in zip(by_owner, by_module, strict=True)  # pragma: no mutate
        )
    return by_owner != by_module and not _holds_text(by_module)


def _holds_text(expanded: object) -> bool:
    """Se a anotação expandida (`_expanded`) ainda guarda uma referência em texto."""
    if isinstance(expanded, tuple):
        return any(_holds_text(part) for part in expanded)
    return isinstance(expanded, (str, typing.ForwardRef))


def _typevar_validated_as(typevar: typing.TypeVar) -> object:
    """O tipo com que o pydantic valida o TypeVar não ligado.

    O default dele, a união das restrições, o limite ou, sem nenhum dos três, Any.
    """
    # O has_default só existe no TypeVar do typing_extensions e do Python 3.13+. O
    # teste de mutação troca o False do lambda por None, que também é falso.
    if getattr(typevar, "has_default", lambda: False)():  # pragma: no mutate
        default = typevar.__default__  # ty: ignore[missing-attribute]
        return type(None) if default is None else default
    if typevar.__constraints__:
        return typing.Union[typevar.__constraints__]  # noqa: UP007 (união montada em tempo de execução)
    if typevar.__bound__ is not None:
        return typevar.__bound__
    return typing.Any


def _alias_applied(
    alias: object, args: tuple[Any, ...], localns: Mapping[str, object] | None = None
) -> object:
    """O `__value__` do apelido genérico com cada parâmetro trocado pelo argumento.

    Cada parâmetro de `__type_params__` vale o argumento na mesma posição. A
    substituição segue a ordem de `__parameters__` do valor, que é a ordem em
    que os parâmetros aparecem nele e pode não ser a da declaração: em
    `type Par[K, V] = dict[V, K]`, `Par[int, str]` é `dict[str, int]`. O valor
    que é o próprio parâmetro não tem `__parameters__` e é trocado direto; o
    que não usa parâmetro nenhum fica como está.
    """
    value = _alias_value(alias, localns)
    # O teste de mutação troca o strict=False por None ou pelo default, que também
    # são falsos, e o () do getattr por None, que o `not` trata igual.
    by_param = dict(zip(alias.__type_params__, args, strict=False))  # ty: ignore[missing-attribute]  # pragma: no mutate
    if isinstance(value, typing.TypeVar):
        return by_param.get(value, value)
    parameters = getattr(value, "__parameters__", ())  # pragma: no mutate
    if not parameters:
        return value
    return value[tuple(by_param.get(param, param) for param in parameters)]


def _without_optional(annotation: object) -> object:
    """A anotação sem o Optional e sem o Annotated de dentro dele.

    A união de mais de um tipo além de None fica como está. O NewType e o
    apelido `type` são resolvidos por `_resolved` antes de cada passo e no
    fim, e valem também dentro do Optional e do Annotated.
    """
    annotation = _resolved(annotation)
    args = [arg for arg in get_args(annotation) if arg is not type(None)]
    if get_origin(annotation) in (typing.Union, types.UnionType) and len(args) == 1:
        annotation = _resolved(args[0])
    if get_origin(annotation) is typing.Annotated:
        annotation = _resolved(get_args(annotation)[0])
    return annotation


# Data, hora e duração: o pyarrow converte cada um destes tipos nos outros e o
# número em cada um deles. O datetime depois de um date perde a hora, e o int
# depois de um date ou de um timedelta vira data ou duração.
_TEMPORAL = (dt.date, dt.datetime, dt.time, dt.timedelta)
# Pares que o pyarrow converte um no outro quando o primeiro vem antes: o True
# depois de um float vira 1.0, e o texto depois de um bytes vira bytes.
_CONVERTED_PAIRS = ((float, bool), (bytes, str))


def _mixes_converted_types(annotation: object, seen: tuple[object, ...] = ()) -> bool:
    """Se a anotação junta, na união ou na tupla, tipos que o pyarrow converte uns nos outros.

    São os de `_TEMPORAL` com qualquer outro tipo e os pares de
    `_CONVERTED_PAIRS`. A lista ou a tupla é examinada em cada argumento,
    recursivamente: vale para `tuple[Union[date, int], ...]`, para
    `list[tuple[date, int]]` e para listas aninhadas. O Optional, o Annotated,
    o NewType e o apelido `type` são desembrulhados, na anotação e em cada
    membro. A busca é por identidade, porque o membro pode não ter hash.
    `seen` são as anotações em que a descida já está: o apelido recursivo,
    como `type Lista = tuple[int, Lista] | None`, chega de novo a uma delas,
    que não é percorrida outra vez.
    """
    if annotation in seen:
        return False
    seen = (*seen, annotation)
    annotation = _without_optional(annotation)
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (list, tuple) and any(_mixes_converted_types(arg, seen) for arg in args):
        return True
    if origin not in (typing.Union, types.UnionType, tuple):
        return False
    members = [_without_optional(arg) for arg in args if arg is not Ellipsis]
    if any(member in _TEMPORAL for member in members) and any(
        member is not members[0] for member in members
    ):
        return True
    return any(
        all(any(member is kind for member in members) for kind in pair) for pair in _CONVERTED_PAIRS
    )


# Classe que representa, em `_group_kinds`, o datetime com fuso.
_AWARE_DATETIME = "datetime com fuso"
# O bool vem antes do int, e o datetime antes do date, porque cada um é
# subclasse do seguinte.
_KINDS = (
    bool,
    int,
    float,
    Decimal,
    str,
    bytes,
    dt.datetime,
    dt.date,
    dt.time,
    dt.timedelta,
)
_NUMBERS = (int, float, Decimal)
# A classe de `_KINDS` do número que não é subclasse de nenhuma delas, como o
# np.int64, que não é int, e o np.float32, que não é float, pela ABC de
# `numbers` em que o numpy o registra. O pyarrow os converte como os do
# Python: o np.int64 depois de um date vira data. O bool é Integral, mas
# chega aqui já contado como bool, primeiro de `_KINDS`; o np.bool_ não é
# registrado em nenhuma ABC e fica com a própria classe.
_NUMBER_ABCS = ((numbers.Integral, int), (numbers.Real, float))
_TEMPORAL_KINDS = (*_TEMPORAL, _AWARE_DATETIME)
_SEQUENCES = (list, tuple)


def _group_kinds(group: list[Any], classes: set[type]) -> set[type | str] | None:
    """As classes de `_KINDS` do grupo, ou None se algum valor nenhum tipo do polars guarda.

    A classe do valor vale pela primeira de `_KINDS` de que é subclasse, e o
    pd.Timestamp conta como datetime; o número do numpy fora delas vale pela
    ABC de `numbers` (`_NUMBER_ABCS`), e a classe restante fica com ela mesma. A
    estrutura não entra, porque `_arrow_alters` a abre em outros grupos. O
    nulo também não, porque é nulo em qualquer tipo: o None, o NaT e o NaN, que
    a conversão da entrada polars para pandas põe no nulo da coluna de datas e
    da de números. Na coluna que guarda o NaN como valor (`_keeps_nan`), o nulo
    volta None, e o NaN que sobra ali só junta float a float. Só quatro
    classes são conferidas valor a valor: o datetime, com e sem fuso, o float,
    pelo NaN, o Decimal NaN, que o pyarrow grava nulo, e o time com fuso, que o
    tipo Time não tem.
    """
    kinds = set()
    for cls in classes:
        if cls is type(None) or cls is type(pd.NaT) or issubclass(cls, (dict, *_SEQUENCES)):
            continue
        members = [value for value in group if type(value) is cls]
        if issubclass(cls, dt.datetime):
            kinds.update(
                _AWARE_DATETIME if value.tzinfo is not None else dt.datetime for value in members
            )
        elif issubclass(cls, float):
            if not all(math.isnan(value) for value in members):
                kinds.add(float)
        elif (issubclass(cls, Decimal) and any(value.is_nan() for value in members)) or (
            issubclass(cls, dt.time) and any(value.tzinfo is not None for value in members)
        ):
            return None
        else:
            kind = next((kind for kind in _KINDS if issubclass(cls, kind)), None)
            kinds.add(kind or next((k for abc, k in _NUMBER_ABCS if issubclass(cls, abc)), cls))
    return kinds


def _arrow_alters(values: pd.Series) -> bool:
    """Se o pyarrow mudaria algum dos valores ao pôr a coluna num tipo do polars.

    Os valores são agrupados como o pyarrow os tipa: as células da coluna num
    grupo e cada chave de dict, que vira campo de Struct, num grupo. Os itens
    de lista ou tupla ficam no grupo da própria lista, porque o pyarrow não
    reúne lista e escalar num tipo, e a coluna que os misturasse já sairia
    Object. O grupo que junta classes de `_TEMPORAL_KINDS` entre si ou com
    número, ou os dois tipos de um par de `_CONVERTED_PAIRS`, seria tipado pelo
    primeiro valor, e os outros convertidos: o datetime sem fuso depois de um
    com fuso ganharia o fuso dele. Os dicts de um grupo com conjuntos de chaves
    diferentes também contam, porque o Struct teria a união das chaves, e a
    chave ausente sairia com nulo, como `{}` ao lado de `{"a": 1}` sairia
    `{"a": None}`. O valor que nenhum tipo do polars guarda também conta (ver
    `_group_kinds`).

    O grupo é percorrido inteiro de uma vez, pelas classes dos valores, e só
    as classes que pedem conferência valor a valor descem a cada um: com uma
    chamada por valor, a conferência pesava mais que a própria conversão.
    """
    if values.dtype != object:
        return False
    pending: list[tuple[tuple[Any, ...], list[Any]]] = [((), values.tolist())]
    while pending:
        path, group = pending.pop()
        classes = set(map(type, group))
        while any(issubclass(cls, _SEQUENCES) for cls in classes):
            group = [
                item
                for value in group
                for item in (value if isinstance(value, _SEQUENCES) else (value,))
            ]
            classes = set(map(type, group))
        if any(issubclass(cls, dict) for cls in classes):
            dicts = [value for value in group if isinstance(value, dict)]
            if len({frozenset(value) for value in dicts}) > 1:
                return True
            by_key: dict[object, list[Any]] = {}
            for value in dicts:
                for key, item in value.items():
                    by_key.setdefault(key, []).append(item)
            pending.extend(((*path, key), items) for key, items in by_key.items())
        kinds = _group_kinds(group, classes)
        if kinds is None or _mixes_converted_kinds(kinds):
            return True
    return False


def _mixes_converted_kinds(kinds: set[type | str]) -> bool:
    """Se as classes de um grupo de `_arrow_alters` seriam convertidas umas nas outras."""
    temporal = kinds.intersection(_TEMPORAL_KINDS)
    return (
        len(temporal) > 1
        or bool(temporal and kinds.intersection(_NUMBERS))
        or any(kinds.issuperset(pair) for pair in _CONVERTED_PAIRS)
    )


def _to_polars(values: pd.Series, annotation: object) -> PolarsSeries:
    """Converte a coluna para polars; `annotation` é a do campo do modelo, ou None.

    O campo dict sai como texto JSON, como o checkpoint o grava. Como Struct, a
    coluna teria em cada linha as chaves de todas, e a chave ausente não se
    distinguiria da chave com valor nulo. O dict com chave que o JSON não
    aceita, como um Enum, levanta TypeError, e `from_pandas` devolve a coluna
    como Object.

    A anotação que junta tipos que o pyarrow converte uns nos outros, como
    date, datetime, time ou timedelta com outro tipo, float com bool e bytes
    com str, também levanta TypeError, antes de olhar os valores. O pyarrow
    tiparia a coluna pelo primeiro valor e converteria os outros sem erro: o
    datetime depois de um date perderia a hora, o int depois de um date
    viraria data, e o True depois de um float viraria 1.0. Os valores que o
    pyarrow mudaria levantam TypeError pela mesma razão, com qualquer anotação
    (ver `_arrow_alters`).

    Na coluna de campo que guarda o NaN como valor (`_keeps_nan`), o NaN sai
    NaN, e não nulo como o `from_pandas` do polars o grava por padrão: nela, o
    nulo da linha pendente e da resposta None é None.

    A coluna sem valor, toda nula ou só com listas vazias, não dá ao polars de
    onde inferir o tipo, e o schema da saída mudaria com as respostas. Ela
    recebe o tipo da anotação quando esta é um dos tipos de `scalars` ou uma
    lista de um deles. A busca em `scalars` é por identidade, e não por chave
    de dict, porque a anotação pode não ter hash, como o item de
    list[Annotated[int, {...}]].
    """
    # Só é chamada com o polars instalado; o Any dispensa conferir o None a cada uso.
    polars: Any = pl
    scalars = (
        (str, polars.String),
        (int, polars.Int64),
        (float, polars.Float64),
        (bool, polars.Boolean),
        (dt.date, polars.Date),
        (dt.datetime, polars.Datetime),
    )
    if _mixes_converted_types(annotation):
        msg = f"A anotação {annotation} junta tipos que o pyarrow converte uns nos outros."
        raise TypeError(msg)
    keeps_nan = _keeps_nan(annotation)
    annotation = _without_optional(annotation)
    origin, args = get_origin(annotation), get_args(annotation)
    if (origin or annotation) is dict:
        values = pd.Series(
            [
                json.dumps(
                    value,
                    ensure_ascii=False,
                    default=_json_default,
                )
                if isinstance(value, dict)
                else value
                for value in values
            ],
            name=values.name,
        )
        # A coluna de texto JSON sem nenhuma resposta segue a regra do campo str.
        annotation = str
    if _arrow_alters(values):
        msg = "O pyarrow mudaria valores da coluna ao tipá-la."
        raise TypeError(msg)
    series = polars.from_pandas(values, nan_to_null=not keeps_nan)
    item = args[0] if origin is list and args else annotation
    dtype = next((dtype for python_type, dtype in scalars if item is python_type), None)
    if dtype is None:
        return series
    # Da lista vazia o explode tira um nulo ou nada, conforme a versão do polars,
    # e a coluna que não é lista ele devolve como está.
    leaves = series.explode()
    if leaves.null_count() < len(leaves):
        return series
    return series.cast(polars.List(dtype) if origin is list else dtype)


def _untouched_columns(
    source: PolarsDataFrame | None,
    status_col: str,
    model_columns: Collection[str],
) -> dict[str, PolarsSeries]:
    """Colunas da entrada polars que a execução não escreve, pelo nome.

    São as colunas do usuário que não são campo do modelo. A saída as tira de
    `source`, o DataFrame polars de entrada: convertidas de volta do pandas,
    elas trocariam de tipo (Date por Datetime, Enum por Categorical) e trariam
    arredondado o inteiro acima de 2**53 que tem nulo na coluna, porque o
    `to_pandas()` do polars o leva a float. As linhas da saída estão na ordem
    das de `source`, porque a execução grava por rótulo e não remove nem
    reordena linhas.

    Sem `source` (entrada polars.Series, que só traz o texto), todas as colunas
    são da execução.
    """
    if source is None:
        return {}
    return {
        col: source[col]
        for col in source.columns
        if col not in model_columns and _column_rank(col, status_col) == _USER_COLUMN
    }


# Posição da coluna do usuário em _column_rank; as demais são as que a execução acrescenta.
_USER_COLUMN = (0, 0)


def _column_rank(col: Hashable, status_col: str) -> tuple[int, int]:
    """Família da coluna e posição dentro dela, na ordem em que a saída as traz.

    1. Colunas do usuário (originais + campos do modelo)
    2. Colunas de trace (_trace e _trace_*)
    3. Colunas de busca (_search_credits)
    4. Colunas de tokens, na ordem de TOKEN_COLUMNS
    5. Colunas de controle (status e _error_details)
    """
    if col == "_trace" or str(col).startswith("_trace_"):
        return (1, 0)
    if col == "_search_credits":
        return (2, 0)
    if col in TOKEN_COLUMNS:
        return (3, TOKEN_COLUMNS.index(col))
    if col in (status_col, "_error_details"):
        return (4, 0)
    return _USER_COLUMN


def _reorder_columns(df: pd.DataFrame, status_col: str = "_dataframeit_status") -> pd.DataFrame:
    """Reordena as colunas para que as da execução fiquem no final.

    A ordem é a de `_column_rank`; dentro de cada família, menos a de tokens,
    as colunas ficam na ordem em que estavam. A seleção é por posição, para que
    um rótulo repetido não traga a coluna mais de uma vez.
    """
    order = sorted(range(df.shape[1]), key=lambda i: _column_rank(df.columns[i], status_col))
    return df.iloc[:, order]


# =============================================================================
# NORMALIZAÇÃO DE ESTRUTURAS PYTHON (listas, dicts, tuples)
# =============================================================================


# Coleções que a célula guarda como estrutura, reconhecidas pela ABC. O texto e
# os bytes também são Sequence e ficam de fora, inclusive o Enum de texto e a
# UserString, cujo item é outra UserString: a célula guarda o valor inteiro.
_STRUCTURE_ABCS = (collections.abc.Sequence, collections.abc.Set, collections.abc.Mapping)
_TEXT_CLASSES = (str, bytes, bytearray, collections.UserString)


def _is_structure_class(cls: type) -> bool:
    """Se a classe é coleção que a célula guarda como estrutura (`_STRUCTURE_ABCS`)."""
    return issubclass(cls, _STRUCTURE_ABCS) and not issubclass(cls, _TEXT_CLASSES)


def is_complex_type(field_type: object) -> bool:
    """Verifica se um tipo é estrutura: lista, tupla, conjunto, dict ou modelo Pydantic.

    Args:
        field_type: Tipo a verificar (pode ser tipo simples ou genérico).

    Returns:
        True se o tipo, direto ou dentro de Optional/Union, ou a origem dele,
        quando genérico, é coleção de `_is_structure_class` ou modelo
        Pydantic, que a célula guarda pelo model_dump, um dict. É o que decide
        quais campos o checkpoint grava em JSON e a retomada normaliza de
        volta.
    """
    field_type = _resolved(field_type)
    origin = get_origin(field_type)

    # O Pydantic tira o Annotated só do nível de cima da anotação; dentro de
    # Optional ele fica, e o tipo que importa é o primeiro argumento.
    if origin is typing.Annotated:
        return is_complex_type(get_args(field_type)[0])

    # Union[X, Y], Optional[X] e X | Y: verificar os argumentos internos.
    # Antes do 3.14, get_origin de X | Y é types.UnionType; a partir dele, os
    # dois nomes são o mesmo objeto, e a tupla cobre as duas versões.
    if origin in (typing.Union, types.UnionType):
        args = get_args(field_type)
        return any(is_complex_type(arg) for arg in args if arg is not type(None))

    container = field_type if origin is None else origin
    return isinstance(container, type) and (
        issubclass(container, BaseModel) or _is_structure_class(container)
    )


def get_complex_fields(pydantic_model: type[BaseModel]) -> set[str]:
    """Retorna os nomes dos campos que são estruturas (ver `is_complex_type`).

    Args:
        pydantic_model: Modelo Pydantic a analisar.

    Returns:
        Set com nomes dos campos complexos.
    """
    complex_fields = set()

    for field_name, field_info in pydantic_model.model_fields.items():
        if is_complex_type(field_info.annotation):
            complex_fields.add(field_name)

    return complex_fields


def accepts_only_text(field_type: object) -> bool:
    """True se o tipo só aceita texto: str, Literal ou Enum de textos, ou esses com None.

    O None vale também dentro do Literal, como em Literal["NA", None], que diz o
    mesmo que Optional[Literal["NA"]].
    """
    field_type = _resolved(field_type)
    if field_type is str:
        return True
    if isinstance(field_type, type) and issubclass(field_type, Enum):
        return all(isinstance(member.value, str) for member in field_type)
    origin = get_origin(field_type)
    if origin is typing.Annotated:  # dentro de Optional, como em is_complex_type
        return accepts_only_text(get_args(field_type)[0])
    if origin is typing.Literal:
        args = [arg for arg in get_args(field_type) if arg is not None]
        return bool(args) and all(isinstance(arg, str) for arg in args)
    if origin is typing.Union or isinstance(field_type, types.UnionType):
        args = [arg for arg in get_args(field_type) if arg is not type(None)]
        return bool(args) and all(accepts_only_text(arg) for arg in args)
    return False


def _admits_none(field_type: object) -> bool:
    """Se o tipo aceita None: o próprio None, Any, object, a união com ele ou o Literal com ele."""
    field_type = _resolved(field_type)
    if field_type is type(None) or field_type is typing.Any or field_type is object:
        return True
    origin = get_origin(field_type)
    if origin is typing.Annotated:  # dentro de Optional, como em is_complex_type
        return _admits_none(get_args(field_type)[0])
    if origin is typing.Literal:
        return None in get_args(field_type)
    if origin is typing.Union or isinstance(field_type, types.UnionType):
        return any(_admits_none(arg) for arg in get_args(field_type))
    return False


def get_text_fields(pydantic_model: type[BaseModel]) -> set[str]:
    """Nomes dos campos que só aceitam texto."""
    return {
        field_name
        for field_name, field_info in pydantic_model.model_fields.items()
        if accepts_only_text(field_info.annotation)
    }


def normalize_value(value: Any) -> Any:  # noqa: ANN401, PLR0911 (célula de qualquer tipo; cada forma sai cedo)
    """Normaliza um valor, convertendo strings JSON para estruturas Python.

    Esta função garante que valores que deveriam ser listas, dicionários ou
    tuplas sejam tratados como tal, mesmo que tenham sido armazenados como
    strings JSON (comum ao salvar/carregar de Excel/CSV).

    Args:
        value: Valor a normalizar.

    Returns:
        Valor normalizado (estrutura Python se era JSON string válido,
        ou o valor original caso contrário).

    Examples:
        >>> normalize_value('[1, 2, 3]')
        [1, 2, 3]
        >>> normalize_value('{"a": 1}')
        {'a': 1}
        >>> normalize_value('texto normal')
        'texto normal'
        >>> normalize_value([1, 2, 3])  # já é lista
        [1, 2, 3]
    """
    # Se já é estrutura Python, retorna como está
    if isinstance(value, (list, dict, tuple)):
        return value

    # Se é None ou não é string, retorna como está
    if value is None or not isinstance(value, str):
        return value

    # Tenta fazer parse de JSON
    stripped = value.strip()
    if not stripped:
        return value

    # Verifica se parece com JSON (começa com [ ou {)
    if stripped.startswith(("[", "{")):
        try:
            return json.loads(stripped)
        except (json.JSONDecodeError, ValueError, RecursionError):
            pass
        # Checkpoints textuais antigos gravavam o repr Python ("['a', 'b']").
        # literal_eval só aceita literais, nunca executa código.
        try:
            parsed = ast.literal_eval(stripped)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            return value
        if isinstance(parsed, (list, dict, tuple)):
            return parsed

    return value


@contextmanager
def _silent_slice_write(df: pd.DataFrame) -> Generator[None, None, None]:
    """Contexto em que gravar coluna em `df`, se for fatia de outro DataFrame, não avisa.

    O pandas 2 avisa ao escrever numa fatia enquanto `_is_copy` aponta para o
    original. A referência é desligada só neste DataFrame e volta na saída, sem
    tocar a opção global `mode.chained_assignment`, que outra thread pode estar
    usando; a escrita do usuário na fatia, depois, avisa como antes. No pandas
    3, a cópia na escrita substitui esse aviso.
    """
    if not hasattr(pd.errors, "SettingWithCopyWarning"):
        yield
        return
    parent = df._is_copy  # noqa: SLF001 (atributo que o pandas 2 consulta para avisar)
    df._is_copy = None  # noqa: SLF001
    try:
        yield
    finally:
        df._is_copy = parent  # noqa: SLF001


def normalize_complex_columns(
    df: pd.DataFrame, complex_fields: set[str], keep_object: Collection[str] = ()
) -> None:
    """Normaliza colunas complexas no DataFrame, convertendo strings JSON.

    Modifica o DataFrame in-place.

    Args:
        df: DataFrame a normalizar.
        complex_fields: Set com nomes das colunas a normalizar.
        keep_object: Colunas que, sendo de objetos, continuam de objetos, sem
            nova inferência de tipo.
    """
    # No pandas 3, o contexto não lê o DataFrame, e trocá-lo por None, como faz o
    # teste de mutação, não muda nada; no pandas 2, a troca levanta.
    with _silent_slice_write(df):  # pragma: no mutate
        for col in complex_fields:
            if col not in df.columns:
                continue
            if col in keep_object and df[col].dtype == object:
                # O apply volta a inferir o tipo: na coluna de objetos só com
                # número e None, como a do campo que é estrutura e `Any`, o
                # None viraria NaN e o inteiro, float.
                df[col] = pd.Series(
                    [normalize_value(value) for value in df[col]], index=df.index, dtype=object
                )
            else:
                df[col] = df[col].apply(normalize_value)


# Os overloads ligam o argumento de leitura que muda o que o pandas devolve ao
# tipo devolvido. O de `typ="series"` e o do DataFrame declaram os outros
# argumentos só com os valores que mantêm esse tipo, para que o argumento de
# tipo mais largo, como `chunksize: int | None`, não case com eles: esse cai no
# último, que devolve a união de tudo.
@overload
def read_df(
    path: str | os.PathLike[str],
    model: type[BaseModel] | None = None,
    normalize: bool = True,  # noqa: FBT001, FBT002 (posicional na API pública)
    *,
    chunksize: int,
    **kwargs: Any,
) -> TextFileReader | JsonReader[Any]: ...


@overload
def read_df(
    path: str | os.PathLike[str],
    model: type[BaseModel] | None = None,
    normalize: bool = True,  # noqa: FBT001, FBT002 (posicional na API pública)
    *,
    iterator: Literal[True],
    **kwargs: Any,
) -> TextFileReader: ...


@overload
def read_df(
    path: str | os.PathLike[str],
    model: type[BaseModel] | None = None,
    normalize: bool = True,  # noqa: FBT001, FBT002 (posicional na API pública)
    *,
    sheet_name: list[Any] | None,
    **kwargs: Any,
) -> dict[int | str, pd.DataFrame]: ...


@overload
def read_df(
    path: str | os.PathLike[str],
    model: type[BaseModel] | None = None,
    normalize: bool = True,  # noqa: FBT001, FBT002 (posicional na API pública)
    *,
    typ: Literal["series"],
    chunksize: None = None,
    **kwargs: Any,
) -> pd.Series: ...


@overload
def read_df(
    path: str | os.PathLike[str],
    model: type[BaseModel] | None = None,
    normalize: bool = True,  # noqa: FBT001, FBT002 (posicional na API pública)
    *,
    chunksize: None = None,
    iterator: Literal[False] = False,
    sheet_name: int | str = 0,
    typ: Literal["frame"] = "frame",
    **kwargs: Any,
) -> pd.DataFrame: ...


@overload
def read_df(
    path: str | os.PathLike[str],
    model: type[BaseModel] | None = None,
    normalize: bool = True,  # noqa: FBT001, FBT002 (posicional na API pública)
    **kwargs: Any,
) -> _ReadResult: ...


def read_df(
    path: str | os.PathLike[str],
    model: type[BaseModel] | None = None,
    normalize: bool = True,  # noqa: FBT001, FBT002 (posicional na API pública)
    **kwargs: Any,
) -> _ReadResult:
    """Carrega um DataFrame de arquivo e normaliza estruturas Python automaticamente.

    Esta função é útil para carregar dados que foram previamente processados
    pelo dataframeit e salvos em arquivo. Ela converte automaticamente strings
    JSON de volta para listas, dicionários e outras estruturas Python.

    Args:
        path: Caminho do arquivo, em texto ou `os.PathLike` (suporta .xlsx,
              .xls, .csv, .parquet, .json).
        model: Modelo Pydantic opcional. Se fornecido, apenas as colunas que
               correspondem a campos complexos do modelo serão normalizadas.
               Com ele e sem kwargs, os campos de texto do .csv, do .xlsx e
               do .xls são lidos como texto cru: "2023" não vira número,
               "N/A" não vira ausência, e só a célula vazia vira ausência.
               Com kwargs, o texto fica como o leitor do pandas o devolve.
               Também com ele e sem kwargs, a coluna de campo int, Literal
               só de ints, ou um deles com None, que o CSV ou o parquet não
               devolve em tipo inteiro volta como object, com o int exato e
               None na célula vazia. O NewType e o apelido `type` contam
               pelo tipo a que se referem. A coluna só com células vazias fica como lida: float
               no CSV e, na coluna nula que o checkpoint grava no parquet,
               object com None. Do .csv, do .xlsx e do .xls, a coluna do
               campo só de Decimal vem com Decimal, com os dígitos do
               arquivo, e a do campo que admite float, ou do campo Any, traz
               o NaN que o checkpoint gravou como o texto "NaN", com None na
               célula vazia; do .parquet, o NaN vem à parte do nulo. Do .csv,
               o número e o bool de um campo Any, ou da união de str com número,
               bool ou Literal deles, ao lado de um texto voltam número e bool, e,
               na união de str com número, bool, Decimal, data, hora ou
               Literal, o texto que o checkpoint gravou entre aspas, como
               "123" e "N/A", volta sem elas também do .xlsx. O mesmo vale
               para o texto do campo str cuja fábrica lê os outros campos,
               quando a assinatura do checkpoint ao lado marca o campo.
        normalize: Se True (padrão), normaliza colunas que parecem conter JSON.
                   Se False, não faz nenhuma normalização.
        **kwargs: Argumentos adicionais passados para a função de leitura do pandas.
                  Com o argumento que faz o leitor devolver outra coisa que
                  um DataFrame, como chunksize, iterator ou sheet_name=None
                  ou lista, a função devolve o que o pandas devolve, sem
                  normalizar nem reler nada, mesmo com model e normalize=True.

    Returns:
        DataFrame com estruturas Python normalizadas, ou o objeto do leitor do
        pandas quando ele não devolve DataFrame (ver **kwargs). A anotação
        acompanha o argumento: leitor de pedaços com chunksize ou
        iterator=True, dict de abas com sheet_name=None ou lista, e Series
        com typ="series".

    Raises:
        ValueError: Se o formato do arquivo não for suportado.
        FileNotFoundError: Se o arquivo não existir.

    Examples:
        >>> # Uso simples - normaliza automaticamente
        >>> df = read_df('resultados.xlsx')
        >>> print(df['lista_itens'][0])  # ['item1', 'item2']

        >>> # Com modelo Pydantic (mais preciso)
        >>> df = read_df('resultados.xlsx', MeuModelo)

        >>> # Sem normalização
        >>> df = read_df('dados.csv', normalize=False)
    """
    file = Path(path)
    if not file.exists():
        msg = f"Arquivo não encontrado: {file}"
        raise FileNotFoundError(msg)

    # Detectar formato pelo sufixo
    ext = file.suffix.lower()

    reader = _READERS.get(ext)
    if reader is None:
        msg = f"Formato '{ext}' não suportado. Use: .xlsx, .xls, .csv, .parquet ou .json"
        raise ValueError(msg)
    df = reader(file, **kwargs)
    if not isinstance(df, pd.DataFrame):
        # Leitor de pedaços ou dict de abas: a normalização e as releituras
        # trabalham sobre as colunas de um DataFrame, e o objeto sai como o
        # pandas o devolve.
        return df

    restored = _reread_as_written(df, file, ext, model, kwargs) if model is not None else set()
    if model is not None and not kwargs:
        _unquote_marked_text(df, file)

    # Normalizar colunas
    if not normalize:
        return df

    if model is not None:
        # Usar modelo Pydantic para identificar colunas complexas
        complex_fields = get_complex_fields(model)
        if complex_fields:
            normalize_complex_columns(df, complex_fields)
        _normalize_any_columns(df, model, restored)
    else:
        # Normalizar todas as colunas que parecem ter JSON
        _normalize_all_json_columns(df)

    return df


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _signature_path(path: Path) -> Path:
    return Path(f"{path}.dataframeit.json")


def _batch_state_path(path: Path) -> Path:
    """Arquivo que existe, ao lado do checkpoint, enquanto há um lote por recolher."""
    return Path(f"{path}.batch.json")


def _read_checkpoint_signature(path: Path) -> dict[str, Any] | None:
    try:
        meta = json.loads(_signature_path(path).read_bytes())
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) else None


def _unquote_marked_text(df: pd.DataFrame, path: Path) -> None:
    """Tira, in-place, as aspas do texto dos campos que a assinatura do checkpoint marca.

    O checkpoint CSV e XLSX grava entre aspas o texto do campo `str` cuja
    fábrica lê os outros campos quando o leitor o trocaria
    (`_quoted_scalar_text`), e lista esses campos em `quoted_factory_text` na
    assinatura ao lado. Sem a marca, como no checkpoint gravado sem o escape
    ou no arquivo regravado depois da assinatura, as aspas fazem parte do
    texto e ficam.
    """
    meta = _read_checkpoint_signature(path) or {}
    fields = meta.get("quoted_factory_text")
    if not isinstance(fields, list) or meta.get("checkpoint") != _file_hash(path):
        return
    for name in df.columns.intersection(fields):
        df[name] = df[name].map(_unquote_cell)


def _unquote_cell(value: object) -> object:
    """O texto que `_quoted_scalar_text` gravou, sem as aspas, ou a célula como veio."""
    if isinstance(value, str) and (text := _unquoted_scalar_text(value)) is not None:
        return text
    return value


def _reread_as_written(
    df: pd.DataFrame, path: Path, ext: str, model: type[BaseModel], kwargs: dict[str, Any]
) -> set[str]:
    """Devolve às colunas dos campos do modelo o que o leitor do pandas trocou, in-place.

    Devolve as colunas trocadas: nelas a célula ausente é None, e o NaN que
    restar é valor (`_normalize_any_columns`).

    O CSV e o XLSX são relidos uma vez só como texto cru, e cada coluna volta
    conforme o campo (`_raw_restorer`); do parquet voltam o int exato e o NaN
    à parte do nulo (`_reread_parquet`). Qualquer argumento de leitura desliga
    a releitura, porque ele muda o que o leitor devolve, e a releitura sem ele
    não casaria com o que foi lido: com on_bad_lines, a linha malformada deixa
    de sê-lo quando só algumas colunas são lidas, volta na releitura e desloca
    as seguintes; com index_col, parse_dates ou names, a releitura levanta;
    dtype fixa tipos. A atribuição alinha pelo índice e não acusa a diferença
    de tamanho. Mesmo sem argumento, o leitor do CSV dá à tabela um índice
    próprio quando as linhas têm um campo a mais que o cabeçalho, e cada
    coluna restaurada leva o índice da lida.
    """
    if kwargs:
        return set()
    if ext == ".parquet":
        return _reread_parquet(df, path, model)
    reader = _TEXT_READERS.get(ext)
    if reader is None:
        return set()
    text_fields = get_text_fields(model)
    restorers = {
        name: restorer
        for name, info in model.model_fields.items()
        if name in df.columns
        and (
            restorer := _raw_restorer(
                info.annotation, df[name], is_text=name in text_fields, is_csv=ext == ".csv"
            )
        )
        is not None
    }
    if not restorers:
        return set()
    # O usecols só poupa a leitura das outras colunas, que a releitura não usa.
    # Com todas as colunas nele, não poupa nada, e o leitor do CSV deixa de
    # tirar o índice da primeira coluna do arquivo com um campo a mais por
    # linha: as colunas voltariam deslocadas das lidas.
    wanted = list(restorers) if len(restorers) < len(df.columns) else None
    raw = reader(
        path,
        usecols=wanted,
        dtype=str,
        na_filter=False,
    )
    # As duas leituras são do mesmo arquivo, sem argumento que pule linhas, e
    # têm o mesmo tamanho.
    changed = set()
    for col, restorer in restorers.items():
        restored = restorer(raw[col], df[col])
        if restored is not None:
            df[col] = restored
            changed.add(col)
    return changed


def _raw_restorer(  # noqa: PLR0911 (uma saída por tipo de campo)
    annotation: object, read: pd.Series, *, is_text: bool, is_csv: bool
) -> Callable[[pd.Series, pd.Series], pd.Series | None] | None:
    """Como a coluna de um campo volta do texto cru do CSV ou do XLSX; None se fica como lida.

    A função devolvida recebe a coluna em texto cru e a coluna lida, e devolve
    a coluna restaurada, ou None quando o texto cru não muda nada nela.

    O XLSX guarda número como double e fica fora da releitura do int, porque
    o int que ele devolve já pode vir arredondado. Ele guarda o tipo de cada
    célula, e dele o campo `Any` e a união de texto com número, data ou outro
    tipo sem estrutura (`_mixes_text_and_scalar`) só releem o NaN, a célula
    ausente e o texto entre aspas; o número e o bool em texto são do CSV. O campo que admite
    `float` vem antes do que admite `Decimal`: na união dos dois, o texto
    "NaN" volta float NaN, que o campo aceita.
    """
    if is_text:
        return _text_as_written
    if is_csv and _accepts_only_int(annotation) and not is_integer_dtype(read):
        return _int_as_written
    is_any = _admits_any(annotation)
    if is_any or _mixes_text_and_scalar(annotation):
        texts = is_string_dtype(read.dtype)
        # No `Any`, o texto entre aspas é JSON, que `_normalize_any_columns` lê.
        unquote = not is_any
        scalars = texts and is_csv
        if not _holds_cell_to_restore(read, scalars=scalars, unquote=unquote):
            return None
        members = _members(annotation)
        in_literals = {
            type(arg)
            for member in members
            if get_origin(member) is typing.Literal
            for arg in get_args(member)
        }
        return functools.partial(
            _scalars_as_written,
            scalars=scalars,
            nan=is_any or float in members,
            decimal_nan=Decimal in members,
            # O int também é o número de um campo float, que a validação leva a
            # float; o número e o bool de um `Literal` contam pelo tipo deles.
            admitted=None
            if is_any
            else tuple(
                cls
                for cls in _NUMBER_CLASSES
                if cls in members or cls in in_literals or (cls is int and float in members)
            ),
        )
    # O leitor devolve ausente o texto do NaN, e a coluna sem célula ausente
    # não o tem: só o campo só de Decimal é relido assim mesmo, pelos dígitos.
    if _keeps_nan(annotation):
        # O campo que também admite texto pode guardar só o texto "NaN" entre
        # aspas (`_quoted_nan_text`), que o leitor não devolve ausente.
        if not read.isna().any() and str not in _members(annotation):
            return None
        return _float_nan_as_written
    if _admits_decimal(annotation):
        every_cell = _accepts_only_decimal(annotation)
        if not every_cell and not read.isna().any():
            return None
        return functools.partial(_decimal_as_written, every_cell=every_cell)
    return None


def _text_as_written(raw: pd.Series, _read: pd.Series) -> pd.Series:
    """O texto cru do campo de texto: só a célula vazia vira ausência.

    Sem isso, "2023" volta como número e "N/A" ou "NA" viram ausência, e a
    retomada acusa ou troca o valor.
    """
    return raw.mask(raw == "")


def _accepts_only_int(field_type: object) -> bool:
    """True se o tipo é int, o Literal só de ints, ou um deles com None."""
    field_type = _resolved(field_type)
    if field_type is int:
        return True
    origin = get_origin(field_type)
    if origin is typing.Annotated:  # dentro de Optional, como em is_complex_type
        return _accepts_only_int(get_args(field_type)[0])
    if origin is typing.Literal:
        return all(type(arg) is int for arg in get_args(field_type))
    if origin is typing.Union or isinstance(field_type, types.UnionType):
        args = [arg for arg in get_args(field_type) if arg is not type(None)]
        return all(_accepts_only_int(arg) for arg in args)
    return False


_INT_TEXT = re.compile(r"-?\d+")


def _int_or_read(text: str, read: object) -> object:
    """O int que o texto da célula do CSV guarda, None se ela é ausente, ou o valor lido.

    O texto vazio vale como ausente também quando o leitor não o trocou por
    NaN, como na coluna com int acima do Int64, que ele devolve em texto cru.
    """
    if _INT_TEXT.fullmatch(text):
        return int(text)
    if text == "" or pd.isna(read):
        return None
    return read


def _int_as_written(raw: pd.Series, read: pd.Series) -> pd.Series | None:
    """O int exato do campo int relido do CSV.

    O leitor do pandas devolve float64 numa coluna com int e célula vazia, como
    a de um checkpoint com linha pendente, e o float arredonda o int acima de
    2**53; com int acima do Int64, o CSV volta como texto. A coluna relida
    passa a object, com o int que o arquivo guarda como inteiro e None na
    célula que o leitor devolveu ausente, seja vazia ou "NA"; a célula que
    guarda outra coisa, como 7.5, fica como lida. A coluna sem nenhum int fica
    como lida.
    """
    values = list(map(_int_or_read, raw, read))
    if not any(type(value) is int for value in values):
        return None
    return pd.Series(values, index=read.index, dtype=object)


# O texto que o str() dá ao Decimal NaN, quieto ou sinalizador, com sinal e diagnóstico.
_DECIMAL_NAN_TEXT = re.compile(r"-?s?NaN\d*")
# O texto com que o checkpoint CSV e XLSX grava o NaN de um campo float.
_FLOAT_NAN_TEXT = "NaN"
# O texto "NaN" com um ou mais pares de aspas em volta (`_quoted_nan_text`).
_QUOTED_NAN_TEXT = re.compile(r'("+)NaN\1')


def _decimal_as_written(raw: pd.Series, read: pd.Series, *, every_cell: bool) -> pd.Series | None:
    """O `Decimal` do campo que o admite, com os dígitos que o arquivo guarda.

    O leitor devolve o `Decimal` como float, que perde o zero do fim e os
    dígitos além do double (`1.10` volta `1.1`), e devolve ausente o texto do
    `Decimal` NaN (`_structures_as_json`), como a célula vazia da linha
    pendente. Com `every_cell`, no campo que só admite `Decimal`, toda célula
    com número volta `Decimal`. Sem, na união com outro tipo, as células ficam
    como lidas: o texto de um número não diz qual dos tipos da união o gravou.
    Nos dois, o texto do NaN volta em texto, e a validação da retomada o
    devolve ao tipo do campo: o pandas conta o `Decimal` NaN como ausente e
    levanta com o sinalizador. A coluna relida passa a object, com None na
    célula ausente; sem nenhuma célula trocada, fica como lida.
    """
    is_nan = [_DECIMAL_NAN_TEXT.fullmatch(text) is not None for text in raw]
    if not every_cell and not any(is_nan):
        return None
    values: list[object] = []
    # As colunas têm o mesmo tamanho, e o strict do zip não muda o resultado.
    cells = zip(raw, is_nan, read.isna(), read, strict=True)  # pragma: no mutate
    for text, found, absent, value in cells:
        if found:
            values.append(text)
        elif absent:
            values.append(None)
        else:
            values.append(_decimal_or_text(text) if every_cell else value)
    if all(value is None for value in values):
        return None
    return pd.Series(values, index=read.index, dtype=object)


def _decimal_or_text(text: str) -> Decimal | str:
    """O `Decimal` que o texto guarda, ou o próprio texto, que a validação recusa."""
    try:
        return Decimal(text)
    except InvalidOperation:
        return text


def _float_nan_as_written(raw: pd.Series, read: pd.Series) -> pd.Series | None:
    """O NaN do campo que admite `float`, que o checkpoint grava como o texto "NaN".

    O leitor devolve esse texto ausente, como a célula vazia da linha pendente
    e da resposta None. No campo que também admite texto, o checkpoint grava
    com um par de aspas a mais o texto "NaN" que o modelo devolveu
    (`_quoted_nan_text`), e ele volta sem esse par. A coluna com um dos dois
    passa a object, com o NaN na célula do texto "NaN", None na ausente e as
    demais como lidas; sem nenhum, fica como lida.
    """
    is_nan = raw == _FLOAT_NAN_TEXT
    is_quoted = [_QUOTED_NAN_TEXT.fullmatch(text) is not None for text in raw]
    if not is_nan.any() and not any(is_quoted):
        return None
    values: list[object] = []
    # As colunas têm o mesmo tamanho, e o strict do zip não muda o resultado.
    cells = zip(raw, is_nan, is_quoted, read.isna(), read, strict=True)  # pragma: no mutate
    for text, found, quoted, absent, value in cells:
        if found:
            values.append(math.nan)
        elif quoted:
            values.append(text[1:-1])
        else:
            values.append(None if absent else value)
    return pd.Series(values, index=read.index, dtype=object)


def _quoted_nan_text(text: str) -> str:
    """O texto de um campo que admite `float` como o checkpoint CSV e XLSX o grava.

    O texto "NaN" sem aspas é o NaN do campo. O texto "NaN" que o modelo
    devolveu num campo que também admite texto vai com um par de aspas, e o que
    já tem aspas em volta, com um par a mais, para voltar o mesmo
    (`_float_nan_as_written`). Qualquer outro texto vai como está.
    """
    return f'"{text}"' if _QUOTED_NAN_TEXT.fullmatch(f'"{text}"') else text


# O começo de todo texto que `_scalar_or_read` troca por número ou bool.
_SCALAR_START = re.compile(r"[-+.\d]|(?:True|False)$|(?i:inf|nan)")


def _holds_cell_to_restore(read: pd.Series, *, scalars: bool, unquote: bool) -> bool:
    """Se alguma célula da coluna pode voltar outra do texto cru (`_scalars_as_written`).

    Erra para o lado de dizer que sim: a célula ausente, o texto que começa
    com aspas e o que começa como um número ou um bool. A checagem é
    vetorizada e poupa a releitura do arquivo e o laço das células na coluna
    só de texto comum, como a de um campo `Any` que recebeu frases.
    """
    if read.isna().any():
        return True
    if not (scalars or unquote):
        return False
    cells = read.astype(str)
    return bool(
        (unquote and cells.str.startswith('"').any())
        or (scalars and cells.str.match(_SCALAR_START).any())
    )


def _inside_quotes(text: str) -> str:
    """O que fica dentro de todos os pares de aspas em volta do texto."""
    pairs = 0
    while len(text) >= 2 * (pairs + 1) and text[pairs] == text[-pairs - 1] == '"':
        pairs += 1
    return text[pairs : len(text) - pairs]


def _quoted_scalar_text(text: str) -> str:
    """O texto da união de texto com outro tipo como o checkpoint CSV e XLSX o grava.

    O texto que o leitor devolveria como número, bool ou ausência
    (`_reads_as_other`), como "123", "N/A" e "", vai com um par de aspas, e o
    que já tem aspas em volta de um texto desses, com um par a mais, para
    voltar o mesmo (`_unquoted_scalar_text`). Qualquer outro vai como está. A
    célula sem aspas que se lê como número é o número que o modelo devolveu.
    """
    return f'"{text}"' if _reads_as_other(_inside_quotes(text)) else text


def _unquoted_scalar_text(text: str) -> str | None:
    """O texto que `_quoted_scalar_text` gravou com um par de aspas a mais, ou None."""
    inner = _inside_quotes(text)
    return text[1:-1] if inner != text and _reads_as_other(inner) else None


def _scalars_as_written(  # noqa: PLR0913 (uma opção por forma de reler a célula)
    raw: pd.Series,
    read: pd.Series,
    *,
    scalars: bool,
    nan: bool,
    decimal_nan: bool,
    admitted: Collection[type] | None,
) -> pd.Series | None:
    """A coluna do campo `Any`, ou da união de texto com outro tipo, como o checkpoint a gravou.

    O checkpoint grava entre aspas o texto que o leitor devolveria como
    número, bool ou ausência (`_structures_as_json`), e a célula sem aspas que
    se lê assim é o que o modelo devolveu. Com `nan`, o texto "NaN" é o NaN do
    campo; com `decimal_nan`, o texto do `Decimal` NaN volta em texto, como em
    `_decimal_as_written`. A célula que o leitor devolveu ausente, vazia ou
    não, volta None.
    Na coluna de texto da união, a que tem `admitted`, o texto gravado entre
    aspas volta sem elas (`_unquoted_scalar_text`); o do `Any` é JSON, que
    `_normalize_any_columns` lê. Com `scalars`, no CSV, cujo leitor tipa a
    coluna inteira, o 5 e o True ao lado de um texto, lidos "5" e "True",
    voltam número e bool. Com `admitted`, as classes de número da união, só
    volta o número de uma delas e escrito como o CSV o grava: o "1.5" de uma
    união sem float e o "007" são textos de um arquivo que não veio do
    checkpoint, ou veio de antes das aspas, e ficam como lidos. As demais
    células ficam como lidas.

    A coluna sem célula trocada fica como lida; a ausente só conta como
    trocada na coluna de texto, e a de números sem NaN segue float64.
    """
    in_text_column = is_string_dtype(read.dtype)
    unquote = in_text_column and admitted is not None
    values: list[object] = []
    changed = False
    # As colunas têm o mesmo tamanho, e o strict do zip não muda o resultado.
    cells = zip(raw, read.isna(), read, strict=True)  # pragma: no mutate
    for text, absent, value in cells:
        new = value
        if nan and text == _FLOAT_NAN_TEXT:
            new = math.nan
            changed = True
        elif decimal_nan and _DECIMAL_NAN_TEXT.fullmatch(text):
            new = text
            changed = True
        elif absent:
            new = None
            changed = changed or in_text_column
        elif unquote and (unquoted := _unquoted_scalar_text(text)) is not None:
            new = unquoted
            changed = True
        elif scalars:
            new = _scalar_or_read(text, value)
            if admitted is not None and not (type(new) in admitted and str(new) == text):
                new = value
            changed = changed or new is not value
        values.append(new)
    return pd.Series(values, index=read.index, dtype=object) if changed else None


def _scalar_or_read(text: str, read: object) -> object:
    """O int, o float ou o bool que o texto cru da célula guarda, ou o valor lido."""
    if _INT_TEXT.fullmatch(text):
        return int(text)
    if text in ("True", "False"):
        return text == "True"
    if text in _READER_NA_TEXTS or text != text.strip():
        return read
    try:
        return float(text)
    except ValueError:
        return read


def _reread_parquet(df: pd.DataFrame, path: Path, model: type[BaseModel]) -> set[str]:
    """Relê do parquet o int exato e o NaN à parte do nulo, in-place; devolve as colunas trocadas.

    O leitor do pandas devolve float64 numa coluna de int com célula nula, que
    arredonda o int acima de 2**53, e numa coluna de float devolve NaN também
    na célula nula. O parquet guarda o int e o nulo à parte, e a leitura com
    os tipos do Arrow os separa. A coluna de campo int que o arquivo guarda
    como inteiro passa a object, com o int exato e None na célula nula. A do
    campo que admite `float`, ou do campo `Any`, com algum NaN passa a object,
    com o NaN e None; sem NaN, fica como lida, com o nulo em NaN.
    """
    ints = [
        name
        for name, info in model.model_fields.items()
        if name in df.columns
        and _accepts_only_int(info.annotation)
        and not is_integer_dtype(df[name])
    ]
    floats = [
        name
        for name, info in model.model_fields.items()
        if name in df.columns
        and (_keeps_nan(info.annotation) or _admits_any(info.annotation))
        and is_float_dtype(df[name])
    ]
    changed: set[str] = set()
    if not ints and not floats:
        return changed
    # O columns só poupa a leitura das outras colunas, que a releitura não usa.
    raw = pd.read_parquet(
        path,
        columns=ints + floats,  # pragma: no mutate
        dtype_backend="pyarrow",
    )
    for col in ints:
        if is_integer_dtype(raw[col]):
            values = [None if pd.isna(value) else int(value) for value in raw[col]]
            if any(value is not None for value in values):
                df[col] = pd.Series(values, index=df.index, dtype=object)
                changed.add(col)
    for col in floats:
        # O isna da coluna do Arrow só acusa o nulo, e o NaN fica entre os
        # valores: com o nulo trocado por zero, o que resta de NaN é valor.
        if is_float_dtype(raw[col]):
            without_null = raw[col].to_numpy(
                na_value=0.0,  # pragma: no mutate (qualquer número serve no lugar do nulo)
            )
            if pd.isna(without_null).any():
                df[col] = pd.Series(raw[col].to_numpy(dtype=object, na_value=None), index=df.index)
                changed.add(col)
    return changed


# Os textos que o leitor do pandas devolve ausentes por padrão (o `na_values`
# de read_csv e read_excel). Lista própria, porque o pandas não a expõe na API
# pública; um teste a compara com a do pandas instalado.
_READER_NA_TEXTS = frozenset(
    {
        "",
        "#N/A",
        "#N/A N/A",
        "#NA",
        "-1.#IND",
        "-1.#QNAN",
        "-NaN",
        "-nan",
        "1.#IND",
        "1.#QNAN",
        "<NA>",
        "N/A",
        "NA",
        "NULL",
        "NaN",
        "None",
        "n/a",
        "nan",
        "null",
    }
)


def _reads_as_other(text: str) -> bool:
    """Se o leitor do CSV ou do XLSX devolveria o texto como número, bool ou ausência.

    Erra para o lado de dizer que sim, como no texto com espaços em volta de
    um número, que só o leitor do CSV converte: o texto acusado é gravado entre
    aspas (`_structures_as_json`) e volta o mesmo.
    """
    stripped = text.strip()
    if not stripped or stripped in _READER_NA_TEXTS or stripped.casefold() in ("true", "false"):
        return True
    try:
        float(stripped)
    except ValueError:
        return False
    return True


def _any_from_text(text: str) -> object:
    """O valor que o checkpoint gravou num campo `Any` como o texto `text`.

    O checkpoint grava em JSON a lista, o dict e a tupla de um campo `Any`, e o
    texto que se leria como uma dessas estruturas, ou como texto JSON entre
    aspas, ele grava como texto JSON (`_structures_as_json`): assim todo texto
    volta o mesmo, e só a estrutura volta estrutura. O texto que não é nenhum
    dos dois volta ele mesmo.
    """
    if text.startswith('"'):
        try:
            decoded = json.loads(text)
        except ValueError:
            return text
        return decoded if isinstance(decoded, str) else text
    return normalize_value(text)


def _normalize_any_columns(
    df: pd.DataFrame, model: type[BaseModel], nan_is_value: Collection[str] = ()
) -> None:
    """Devolve às colunas de campo `Any` do modelo o que o checkpoint gravou em JSON, in-place.

    A coluna de texto em que algum texto volta outro valor (`_any_from_text`)
    ou alguma célula é ausente passa a object, com None na célula ausente: o
    NaN que o leitor põe nela não se separa, na coluna de objetos, do NaN que
    o modelo devolveu. Nas colunas de `nan_is_value`, que a releitura já
    trocou (`_reread_as_written`), a ausente já é None, e o NaN é o que o
    modelo devolveu e fica. A coluna sem esses textos nem ausentes fica como
    lida, com o tipo que o leitor deu.
    """
    for col, info in model.model_fields.items():
        if (
            col not in df.columns
            or not _admits_any(info.annotation)
            or not is_string_dtype(df[col].dtype)
        ):
            continue
        # Uma lista só: a coluna `str` do pandas 3 cria outro objeto a cada leitura.
        cells = list(df[col])
        # As listas têm o tamanho da coluna, e o strict do zip não muda o resultado.
        absent = [cell is None for cell in cells] if col in nan_is_value else df[col].isna()
        marked = zip(cells, absent, strict=True)  # pragma: no mutate
        values = [
            None if missing else _any_from_text(cell) if isinstance(cell, str) else cell
            for cell, missing in marked
        ]
        # O texto que volta ele mesmo é o próprio objeto lido.
        restored = zip(values, cells, strict=True)  # pragma: no mutate
        if any(new is not cell for new, cell in restored):
            df[col] = pd.Series(values, index=df.index, dtype=object)


def _normalize_all_json_columns(df: pd.DataFrame) -> None:
    """Normaliza todas as colunas do DataFrame que parecem conter JSON.

    Modifica o DataFrame in-place.

    Args:
        df: DataFrame a normalizar.
    """
    for col in df.columns:
        if not is_string_dtype(df[col].dtype):
            continue

        # Verificar se algum valor parece JSON. O tamanho da amostra limita o
        # custo e não é contrato, e por isso fica fora do teste de mutação.
        sample = df[col].dropna().head(10)  # pragma: no mutate
        has_json = any(isinstance(v, str) and v.strip().startswith(("[", "{")) for v in sample)

        if has_json:
            df[col] = df[col].apply(normalize_value)


# =============================================================================
# EXTRAÇÃO DE MODELOS PYDANTIC ANINHADOS
# =============================================================================


def _unwrapped(annotation: object) -> object:
    """Um nível da anotação sem o `Annotated`, o NewType e o apelido `type`.

    É o ponto único em que os helpers de modelo aninhado abaixo desembrulham
    cada nível da anotação antes de olhar a origem e os argumentos: todos
    passam por `_value_types`, que o chama. O Pydantic tira o `Annotated` só do
    nível de cima da anotação do campo; dentro de Optional, de união ou de
    lista ele fica, e os metadados dele nunca são percorridos como tipo. O
    NewType e o apelido `type` valem o tipo a que se referem (`_resolved`), em
    volta do `Annotated` e dentro dele.
    """
    annotation = _resolved(annotation)
    while get_origin(annotation) is typing.Annotated:
        annotation = _resolved(get_args(annotation)[0])
    return annotation


def _value_types(annotation: object) -> list[Any]:
    """Os tipos que o valor pode ter: cada membro da união, menos o None, sem `Annotated`.

    A união dentro de outra, como `Optional[Annotated[A | B, ...]]`, é aberta
    também, e a anotação que não é união volta sozinha na lista.
    """
    annotation = _unwrapped(annotation)
    if get_origin(annotation) in (typing.Union, types.UnionType):
        return [
            value_type
            for arg in get_args(annotation)
            if arg is not type(None)
            for value_type in _value_types(arg)
        ]
    return [annotation]


def _item_types(value_type: object) -> list[Any]:
    """Os tipos que o item pode ter quando `value_type` é `list[X]`; vazio para outro tipo.

    É a decisão única de camada de lista: `is_list_of_pydantic_model`, que a
    extração usa para buscar item a item, e `list_layers`, que a validação usa
    para contar as listas em volta de um modelo, reconhecem a lista por aqui.
    """
    args = get_args(value_type)
    return _value_types(args[0]) if get_origin(value_type) is list and args else []


def _is_pydantic_model(annotation: object) -> bool:
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


def is_list_of_pydantic_model(field_type: object) -> tuple[bool, type[BaseModel] | None]:
    """Verifica se o valor do campo é uma lista de modelo Pydantic.

    O Optional, a união e o `Annotated` não contam, em volta da lista e em
    volta do item: `Optional[Annotated[list[Item], ...]]` e `list[Item | None]`
    são listas de `Item`, como `list[Item]`. A lista de listas, o dict e a tupla
    de modelos não são: só a lista cujo item é o modelo tem um dicionário por
    item onde gravar a busca. Também não é a lista cujo item pode ser mais de um
    modelo, como `list[A | B]` ou `list[A] | list[B]`: sem saber de qual modelo
    é cada item, a busca do campo de A iria para o item de B, e a de B não
    seria feita; os campos de busca dos dois seguem a busca aninhada da linha.

    Args:
        field_type: Anotação de tipo a analisar.

    Returns:
        Tupla (is_list, inner_model):
        - is_list: True se o tipo é lista de modelo Pydantic
        - inner_model: O modelo Pydantic dos itens (ou None)

    Examples:
        >>> class Inner(BaseModel):
        ...     x: str
        >>> is_list_of_pydantic_model(List[Inner])
        (True, <class 'Inner'>)
        >>> is_list_of_pydantic_model(Optional[List[Optional[Inner]]])
        (True, <class 'Inner'>)
        >>> is_list_of_pydantic_model(Inner)
        (False, None)
        >>> is_list_of_pydantic_model(List[str])
        (False, None)
    """
    item_models = {
        item_type
        for value_type in _value_types(field_type)
        for item_type in _item_types(value_type)
        if _is_pydantic_model(item_type)
    }
    if len(item_models) == 1:
        return (True, item_models.pop())
    return (False, None)


def models_outside_lists(annotation: object) -> list[type[BaseModel]]:
    """Os modelos que o valor pode trazer fora de uma lista de que eles são o item.

    Em `list[A] | B` é `[B]`, e em `list[A] | tuple[A, ...]`, `[A]`, o da tupla;
    em `Optional[list[A]]` é a lista vazia. O valor que traz um desses modelos
    não tem item de lista onde gravar a busca do campo dele.
    """
    return [
        model
        for value_type in _value_types(annotation)
        if not _item_types(value_type)
        for model in get_nested_pydantic_models(value_type)
    ]


def list_layers(annotation: object, target: type) -> int | None:
    """Quantas listas envolvem `target` na anotação: list[list[X]] dá 2.

    Só conta os ramos que chegam ao modelo; em Union[list[str], X], a lista
    de strings não envolve X. A camada de lista é a que `_item_types`
    reconhece, a mesma de `is_list_of_pydantic_model`: com uma camada, a
    validação aceita a configuração do item, que a extração busca item a item
    ou, quando o item pode ser mais de um modelo, uma vez para a linha.
    Devolve None quando `target` não aparece.
    """
    return _layers(annotation, target, ())


def _layers(annotation: object, target: type, seen: tuple[object, ...]) -> int | None:
    """As camadas de `list_layers`, sem voltar a uma anotação em que a descida já está.

    O apelido `type` recursivo, como `type Arvore = list[Arvore] | Item`, chega
    de novo a uma das anotações de `seen`, que não é percorrida outra vez.
    """
    if annotation in seen:
        return None
    seen = (*seen, annotation)
    depths = []
    for value_type in _value_types(annotation):
        if value_type is target:
            depths.append(0)
            continue
        item_types = _item_types(value_type)
        layer = 1 if item_types else 0
        for inner in item_types or get_args(value_type):
            depth = _layers(inner, target, seen)
            if depth is not None:
                depths.append(depth + layer)
    return max(depths, default=None)


# Os tipos cujo valor não tem chave: no `model_dump`, eles ficam como estão, e
# `get_nested_value` não segue caminho dentro deles. `datetime.datetime` entra
# por ser subclasse de `datetime.date`, e `bool`, por ser de `int`.
_KEYLESS_TYPES = (
    str,
    bytes,
    int,
    float,
    complex,
    Decimal,
    Enum,
    dt.date,
    dt.time,
    dt.timedelta,
)


def _is_keyless(value_type: object) -> bool:
    """Se o valor desse tipo é escalar, sem chave que um caminho possa seguir."""
    if get_origin(value_type) is typing.Literal:
        return True
    return isinstance(value_type, type) and issubclass(value_type, _KEYLESS_TYPES)


def _is_collection(value_type: object) -> bool:
    """Se o valor desse tipo é coleção sem chave, de qualquer item, com ou sem argumentos.

    A coleção é reconhecida pela ABC: `Iterable` pega a lista, a tupla, o set,
    o deque, `Sequence` e o próprio `Iterable`, de `typing` ou de
    `collections.abc`. O `Mapping` tem chave e fica de fora, como `dict`. O
    modelo Pydantic define `__iter__` e passaria também: `submodels` confere o
    modelo antes. O texto e os bytes passam, mas `_is_keyless` já os põe de
    fora pelo mesmo motivo.
    """
    origin = get_origin(value_type) or value_type
    return (
        isinstance(origin, type)
        and issubclass(origin, collections.abc.Iterable)
        and not issubclass(origin, collections.abc.Mapping)
    )


def submodels(annotation: object) -> list[type[BaseModel]] | None:
    """Os modelos Pydantic em que pode estar a chave seguinte de um caminho no valor.

    `Optional[Endereco]` dá `[Endereco]`, e `Union[A, B]`, `[A, B]`. O tipo
    escalar (`_KEYLESS_TYPES` e `Literal`) não tem chave e fica de fora:
    `Union[Endereco, str]` dá `[Endereco]`, e `str`, a lista vazia, em que
    nenhuma chave existe. A lista, a tupla ou outra coleção (`_is_collection`)
    ficam de fora também, porque `get_nested_value` só segue dict: nem o campo
    do item nem o índice são seguidos, e `list[Endereco]` dá a lista vazia.
    None quando algum tipo do valor pode ter chave que nenhum modelo declara,
    como `dict`, `Any`, `Union[Endereco, dict[str, str]]` ou um tipo que esta
    função não conhece.
    """
    models = []
    for value_type in _value_types(annotation):
        if _is_pydantic_model(value_type):
            models.append(value_type)
        elif not (_is_keyless(value_type) or _is_collection(value_type)):
            return None
    return models


def _lookup_forward_ref(name: str, owner: type[BaseModel]) -> type | None:
    """Resolve o nome de uma referência adiantada no contexto do modelo dono.

    O Pydantic resolve `List['X']`, mas deixa a string crua em `list['X']`.
    A busca segue a ordem de visibilidade do nome: o próprio modelo
    (auto-referência), o namespace em que ele foi definido (classes locais de
    função) e o módulo. O namespace de definição guarda weakrefs do Pydantic
    para modelos, e só esses são desembrulhados.
    """
    if name == owner.__name__:
        return owner

    namespaces = (
        owner.__pydantic_parent_namespace__ or {},
        vars(sys.modules[owner.__module__]) if owner.__module__ in sys.modules else {},
    )
    for namespace in namespaces:
        value = namespace.get(name)
        if value is not None and type(value).__name__.endswith("WeakRef"):
            value = value()
        if isinstance(value, type):
            return value
    return None


def resolve_forward_refs(  # noqa: PLR0911 (uma saída por forma de anotação)
    annotation: Any,  # noqa: ANN401 (anotação de tipo arbitrária)
    owner: type[BaseModel],
) -> Any:  # noqa: ANN401
    """Devolve a anotação com as referências adiantadas trocadas pelas classes.

    Referência que não se resolve fica como está. Uma união resolvida volta
    montada por `typing.Union[...]`, tenha sido escrita com `typing.Union` ou
    com `X | Y`. Antes do 3.14, isso leva `X | Y` à forma de `typing.Union`,
    igual a ela por `==` e tratada pelos helpers deste módulo junto com
    `types.UnionType`; a partir do 3.14, as duas formas são o mesmo objeto.
    """
    if isinstance(annotation, str):
        return _lookup_forward_ref(annotation, owner) or annotation
    if isinstance(annotation, typing.ForwardRef):
        return _lookup_forward_ref(annotation.__forward_arg__, owner) or annotation

    origin = get_origin(annotation)
    args = get_args(annotation)
    _refuse_shadowed_name(annotation, owner)
    # Em Literal os argumentos são valores, e uma string ali nunca é referência.
    if origin is None or origin is typing.Literal or not args:
        return annotation
    # Em Annotated só o primeiro argumento é tipo; os metadados (Field, texto)
    # voltam intactos, e um texto com o nome de um modelo não vira a classe.
    if origin is typing.Annotated:
        inner = resolve_forward_refs(args[0], owner)
        if inner is args[0]:
            return annotation
        return typing.Annotated[(inner, *annotation.__metadata__)]

    resolved = tuple(resolve_forward_refs(arg, owner) for arg in args)
    if resolved == args:
        return annotation
    if origin in (typing.Union, types.UnionType):
        return typing.Union[resolved]  # noqa: UP007 (`|` daria types.UnionType antes do 3.14)
    if isinstance(annotation, types.GenericAlias):
        return types.GenericAlias(origin, resolved)
    return annotation.copy_with(resolved)


def get_nested_pydantic_models(field_type: object) -> list[type[BaseModel]]:
    """Extrai todos os modelos Pydantic de uma anotação de tipo.

    Trata List[Model], Optional[List[Model]], Union[Model, None], etc.
    Usado para detectar campos de busca em modelos aninhados. Cada nível passa
    por `_value_types`, e os metadados de `Annotated` ficam de fora. O modelo
    que aparece mais de uma vez, como em `list[A] | tuple[A, ...]`, vem uma vez.

    Args:
        field_type: Anotação de tipo a analisar.

    Returns:
        Lista de modelos Pydantic encontrados na anotação.

    Examples:
        >>> class Inner(BaseModel):
        ...     x: str
        >>> get_nested_pydantic_models(List[Inner])
        [<class 'Inner'>]
        >>> get_nested_pydantic_models(Optional[List[Inner]])
        [<class 'Inner'>]
        >>> get_nested_pydantic_models(str)
        []
    """
    return list(dict.fromkeys(_nested_models(field_type, ())))


def _nested_models(annotation: object, seen: tuple[object, ...]) -> list[type[BaseModel]]:
    """Os modelos da anotação, na ordem em que aparecem e com repetição.

    `seen` são as anotações em que a descida já está: o apelido `type`
    recursivo, como `type Json = dict[str, Json] | list[Json] | str`, chega de
    novo a uma delas, que não é percorrida outra vez.
    """
    if annotation in seen:
        return []
    seen = (*seen, annotation)
    models = []
    for value_type in _value_types(annotation):
        if _is_pydantic_model(value_type):
            models.append(value_type)
        else:
            for arg in get_args(value_type):
                models.extend(_nested_models(arg, seen))
    return models


def _user_stacklevel() -> int:  # pragma: no mutate block
    """Devolve o stacklevel que leva o aviso à linha que chamou `dataframeit`.

    Vale para o `warnings.warn` da função que chama esta, qualquer que seja o
    caminho até ela, inclusive por um `contextlib`. Na thread do executor não há
    essa chamada na pilha, e o aviso aponta a própria função.
    """
    frame, level = inspect.currentframe(), 0
    while frame is not None:
        if (
            frame.f_code.co_name == "dataframeit"
            and frame.f_globals.get("__name__") == f"{__package__}.core"
        ):
            # `submit_batch` e `collect` chamam a função pública por dentro do pacote.
            while (
                frame.f_back is not None
                and frame.f_back.f_globals.get("__name__") == f"{__package__}.batch"
            ):
                frame, level = frame.f_back, level + 1
            return level + 1
        if (
            frame.f_code.co_name == "x_dataframeit__mutmut_orig"
            and frame.f_globals.get("__name__") == f"{__package__}.core"
        ):
            while frame.f_back is not None and frame.f_back.f_code.co_name in {
                "trampoline",
                "_trampoline_wrapper",
            }:
                frame, level = frame.f_back, level + 1
            return level + 1
        frame, level = frame.f_back, level + 1
    return 1
