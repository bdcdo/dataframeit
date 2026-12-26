"""Assinatura do checkpoint: hash do que decide a resposta de cada linha, igual em todo processo."""

from __future__ import annotations

import collections.abc
import dataclasses
import datetime as dt
import hashlib
import inspect
import itertools
import json
import re
from decimal import Decimal
from enum import Enum
from functools import partial
from types import CodeType, MethodType, UnionType
from typing import TYPE_CHECKING, Any, Union, cast, get_args, get_origin

import numpy as np
import pandas as pd
from pandas.api.extensions import ExtensionArray, ExtensionDtype
from pandas.api.types import infer_dtype

# O mesmo `pandas.util.hash_pandas_object`, que o `pandas.util` entrega por um
# `__getattr__` que o checker de tipos lê como `object`.
from pandas.core.util.hashing import hash_pandas_object
from pydantic import BaseModel

from .conditional import _walk_fields
from .utils import _is_structure_class, _resolved, get_nested_pydantic_models

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from .llm import SearchConfig

# Chaves de model_kwargs que não mudam a resposta da linha. O prazo do turno, as
# tentativas do SDK e o tier de processamento (preço e latência) ficam de fora
# porque o caso típico de mudá-los é retomar uma execução que travou, entrou em
# throttling ou ficou sem capacidade no Flex, e com eles na assinatura o
# checkpoint seria recusado. As opções do cache de prompt da OpenAI mudam só a
# cobrança.
_UNSIGNED_MODEL_KWARGS = frozenset(
    {"timeout", "max_retries", "retries", "service_tier", "prompt_cache_options"}
)

# Credenciais em model_kwargs, pelos nomes das classes do LangChain. O token
# renovado ou a chave trocada não mudam a resposta, e na assinatura prenderiam o
# checkpoint. As chaves de API entram pelo sufixo, em `_is_credential`.
_CREDENTIAL_MODEL_KWARGS = frozenset(
    {
        "api_key",
        "auth_token",
        "anthropic_auth_token",
        "access_token",
        "credential",
        "credentials",
        "azure_ad_token",
        "azure_ad_token_provider",
        "azure_ad_async_token_provider",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "credentials_profile_name",
    }
)


def _is_credential(key: str) -> bool:
    """Se a chave de model_kwargs só dá acesso ao provider, como a `openai_api_key`."""
    return key in _CREDENTIAL_MODEL_KWARGS or key.endswith(("_api_key", "_api_token"))


def _run_signature(  # noqa: PLR0913 (cada parâmetro muda o que a execução responde)
    questions: type[BaseModel],
    prompt: str,
    *,
    provider: str,
    model: str | None,
    model_kwargs: dict[str, Any] | None,
    search_config: SearchConfig | None,
    text_column: str,
    status_col: str,
) -> str:
    """Hash do que decide a resposta de cada linha: modelo, prompt, schema e busca.

    Um checkpoint gravado com outra assinatura não é retomado, porque juntar as
    linhas dele às desta execução misturaria respostas a perguntas diferentes.
    """
    schema = _schema_signature(questions)
    payload = json.dumps(
        {
            "prompt": prompt,
            "provider": provider,
            "model": model,
            "model_kwargs": _stable(
                {
                    key: value
                    for key, value in (model_kwargs or {}).items()
                    if key not in _UNSIGNED_MODEL_KWARGS and not _is_credential(key)
                }
            ),
            "schema": schema,
            "search": repr(search_config),
            "text_column": text_column,
            "status_col": status_col,
        },
        sort_keys=True,
        default=_stable_repr,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _schema_signature(questions: type[BaseModel]) -> object:
    """JSON Schema do modelo ou, quando ele não serve de assinatura, a forma canônica.

    Além do que `_has_unstable_extra` acha, a forma canônica entra quando o JSON
    Schema não serializa: a chave de dict que o JSON não aceita, como a tupla, o
    Pydantic deixa crua no schema do model_config (no do campo, ele a converte
    em texto).
    """
    if not _has_unstable_extra(questions):
        try:
            schema = questions.model_json_schema()
        except Exception:  # noqa: BLE001 (sem JSON Schema, a forma canônica, que desce nos aninhados, serve de assinatura)
            return _schema_form(questions)
        try:
            json.dumps(schema, sort_keys=True, default=_stable_repr)
        except TypeError:
            pass
        else:
            return schema
    return _schema_form(questions)


def _has_unstable_extra(questions: type[BaseModel]) -> bool:
    """Se o json_schema_extra de um campo ou de um model_config tem o que não é JSON.

    Contam os campos e os modelos, inclusive aninhados. Com função, conjunto ou
    contêiner que contém a si mesmo, o JSON Schema não serve de assinatura: a
    função faz model_json_schema() falhar; o conjunto vira lista na ordem de
    iteração, que muda com a semente de hash do processo, também quando o
    Pydantic o deixa cru no schema, como faz com o do model_config; e o ciclo
    derruba o json.dumps. A tabela e o array do pandas e do numpy entram no JSON
    Schema pelo repr, que mostra só as primeiras e as últimas posições. A busca
    desce em toda coleção de `_is_structure_class`, como o deque e a UserList.
    Os outros modelos ficam com o JSON Schema, e a assinatura deles é a mesma do
    checkpoint já gravado com eles.

    Cada modelo é reconstruído antes da leitura, como o Pydantic faz na
    validação: o campo guarda a referência adiantada até lá, e nem esta busca
    nem a forma canônica chegariam ao modelo que ela nomeia. O modelo completo
    não muda.
    """
    models = [questions]
    for model in models:  # a lista cresce com os modelos aninhados achados
        model.model_rebuild(raise_errors=False)
        for field_info in model.model_fields.values():
            for nested in get_nested_pydantic_models(field_info.annotation):
                if nested not in models:
                    models.append(nested)
    extras = itertools.chain(
        (model.model_config.get("json_schema_extra") for model in models),
        (field.json_schema_extra for model in models for field in model.model_fields.values()),
    )
    return any(isinstance(extra, dict) and _outside_json(extra) for extra in extras)


def _outside_json(value: object, path: frozenset[int] = frozenset()) -> bool:
    # O chamável vem antes do contêiner: o NamedTuple ou a subclasse de dict com
    # `__call__` é lido pelo código, e ler só os itens deixaria o modelo no JSON
    # Schema, que não leva o código; a iteração ainda passaria pelo `__iter__`
    # da classe do usuário.
    if callable(value) or isinstance(value, _TABLES):
        return True
    # O Pydantic escreve a dataclass e o modelo pelos campos, com o conjunto de
    # um campo na ordem de iteração.
    if _is_record(value):
        return _holds_unordered_set(value)
    if not _is_structure_class(type(value)):
        return False
    if isinstance(value, collections.abc.Set):
        # O hash do inteiro é o próprio valor: o conjunto só de inteiros itera na
        # mesma ordem em todo processo, e o JSON Schema dele é estável.
        return not all(isinstance(item, int) for item in value)
    # `path` traz os contêineres abertos acima deste: o que reaparece nele
    # contém a si mesmo, o que o JSON não representa.
    if id(value) in path:
        return True
    if isinstance(value, collections.abc.Mapping):
        # A chave vai ao JSON Schema do campo pelo `str`, que escreve o conjunto
        # dentro dela na ordem de iteração.
        items: Iterable[object] = [*value.keys(), *value.values()]
    else:  # a Sequence, o que sobra de `_is_structure_class`; o ty não estreita por ele
        # O cast não age em tempo de execução, e o teste de mutação troca o tipo à toa.
        items = cast("Sequence[object]", value)  # pragma: no mutate
    inner = path | {id(value)}
    return any(_outside_json(item, inner) for item in items)


# Atributos do campo na forma canônica: os que o JSON Schema levaria ao LLM e a
# configuração da biblioteca em json_schema_extra.
_SIGNED_FIELD_ATTRIBUTES = (
    "annotation",
    "default",
    "default_factory",
    "alias",
    "validation_alias",
    "title",
    "description",
    "examples",
    "deprecated",
    "discriminator",
    "json_schema_extra",
    "metadata",
)


def _schema_form(questions: type[BaseModel]) -> object:
    """Forma canônica do modelo, para o lugar do JSON Schema na assinatura.

    Cada campo, inclusive aninhado, entra pelo caminho; o modelo aninhado, o Enum
    e o chamável entram pelo que `_schema_leaf` tira deles. O caminho que se
    repete, como o campo de mesmo nome em dois ramos de `A | B`, entra com a
    lista dos campos, na ordem da união.
    """
    by_path: dict[str, list[dict[str, object]]] = {}
    for path, field_info, _ in _walk_fields(questions):
        by_path.setdefault(path, []).append(
            {attribute: getattr(field_info, attribute) for attribute in _SIGNED_FIELD_ATTRIBUTES}
        )
    fields = {path: found[0] if len(found) == 1 else found for path, found in by_path.items()}
    return _stable({"model": questions, "fields": fields}, _Descent())


class _Descent:
    """O que a descida no estado dos objetos chamáveis guarda durante uma assinatura.

    `depth` dá, pelo `id`, a profundidade de cada objeto do caminho atual, de
    cujo estado o valor faz parte. `lowest` traz, para cada objeto aberto, a
    menor profundidade a que um marcador de ciclo da subárvore dele apontou.
    `forms` guarda a forma do objeto cuja subárvore não apontou para ele nem para
    cima dele, ao lado do próprio objeto, para que o `id` não passe a outro
    objeto enquanto a assinatura dura. `containers` traz o `id` dos contêineres
    abertos desde o objeto aberto mais fundo (ver `_stable`). `aliases` traz os
    apelidos `type` abertos no caminho atual (ver `_named_type_leaf`).

    `leaves` diz se a folha passa por `_schema_leaf`. Na forma canônica, sim;
    no `_stable` chamado sem descida, como o dos `model_kwargs`, a folha fica
    como veio, e a descida serve só à guarda de ciclo dos contêineres.
    """

    # Declarados na classe, como em `_SnapshotWriter`: sem isso, o typecheck do
    # teste de mutação infere o tipo de `leaves` também pelo `self.leaves = None`
    # do `__init__` mutado, e acusa o `if descent.leaves` de `_stable`, que não
    # foi mutado.
    leaves: bool
    depth: dict[int, int]
    lowest: list[int]
    forms: dict[int, tuple[object, object]]
    containers: set[int]
    aliases: list[object]

    def __init__(self, *, leaves: bool = True) -> None:
        self.leaves = leaves
        self.depth = {}
        self.lowest = []
        self.forms = {}
        self.containers = set()
        self.aliases = []

    def reach(self, depth: int) -> None:
        """Registra, no objeto aberto mais fundo, um marcador que aponta para `depth`."""
        if self.lowest:
            self.lowest[-1] = min(self.lowest[-1], depth)


def _schema_leaf(value: object, descent: _Descent) -> object:
    """Folha da forma canônica: tipo pelo nome e conteúdo, chamável pelo código.

    O NewType, o apelido `type` e o TypeVar entram pelo tipo a que se referem
    (`_resolved`), como a anotação escrita direto com ele. O apelido recursivo
    volta a si mesmo, e ali entra por um marcador com o nome
    (`_named_type_leaf`). O que não é tipo vai a `_callable_leaf`.
    """
    resolved = _resolved(value)
    if resolved is not value:
        return _named_type_leaf(value, resolved, descent)
    origin = get_origin(value)
    if origin is Union:
        # `X | Y` e `Union[X, Y]` são a mesma união, e antes do 3.14 têm origens
        # diferentes: as duas grafias assinam pela de `X | Y`, que é uma classe e
        # entra pelo nome. A de `Union` entraria pelo código de uma função
        # interna do `typing`, que muda com a versão do Python.
        origin = UnionType
    if origin is not None:
        return {"origin": _schema_leaf(origin, descent), "args": _stable(get_args(value), descent)}
    if isinstance(value, type) and issubclass(value, BaseModel):
        # Os campos dele já entram pelo caminho; aqui, o que o JSON Schema tiraria
        # da classe: o título, a descrição e o model_config.
        return {
            "model": value.__name__,
            "doc": value.__doc__,
            "config": _stable(value.model_config, descent),
        }
    if isinstance(value, type) and issubclass(value, Enum):
        return {
            "enum": value.__name__,
            "members": _stable({member.name: member.value for member in value}, descent),
        }
    if isinstance(value, type):
        return value.__name__
    return _callable_leaf(value, descent)


def _named_type_leaf(named: object, resolved: object, descent: _Descent) -> object:
    """A forma de `resolved`, o tipo a que `named` se refere, ou o marcador de `named` já aberto."""
    if named in descent.aliases:
        return {"cycle": _stable_repr(named)}
    descent.aliases.append(named)
    form = _stable(resolved, descent)
    descent.aliases.pop()
    return form


def _callable_leaf(value: object, descent: _Descent) -> object:
    """Chamável pelo código e pelo que ele fixa; o que não é chamável, como veio.

    A função entra pelo nome qualificado e pelo código; o `partial`, pela função
    que embrulha e pelos argumentos fixados; o objeto chamável, pelo `__call__`
    da classe, como a função, e pelos atributos da instância. O método ligado
    entra pela função e pelo dono: a classe, pelo nome; a instância, pelos
    atributos. O objeto `staticmethod` e o `classmethod`, pela função que
    embrulham. O resto, inclusive o chamável cujo `__call__` não é código Python,
    como a função embutida, fica para o `default` do json.dumps em
    `_run_signature`, que tira o endereço do repr.
    """
    # Antes do ramo da função: o método ligado repassa o `__code__` da função, e
    # por ele entraria sem o dono, que guarda o que a condição compara.
    if isinstance(value, MethodType):
        owner = value.__self__
        return {
            "method": _callable_leaf(value.__func__, descent),
            "self": owner.__name__ if isinstance(owner, type) else _instance_state(owner, descent),
        }
    if isinstance(value, (staticmethod, classmethod)):
        return _callable_leaf(value.__func__, descent)
    if isinstance(value, partial):
        return {
            "partial": _schema_leaf(value.func, descent),
            "args": _stable(value.args, descent),
            "keywords": _stable(value.keywords, descent),
        }
    code = _attribute_or_none(value, "__code__")
    if isinstance(code, CodeType):
        return {"function": _attribute_or_none(value, "__qualname__"), "code": _code_form(code)}
    call = _python_call(value)
    if call is not None:
        return {
            "callable": _callable_leaf(call, descent),
            "state": _instance_state(value, descent),
        }
    return _record_form(value, descent)


def _is_record(value: object) -> bool:
    """Se o valor é instância de dataclass ou de modelo Pydantic, que o Pydantic escreve pelos campos."""
    return isinstance(value, BaseModel) or (
        dataclasses.is_dataclass(value) and not isinstance(value, type)
    )


def _record_fields(value: object) -> list[object]:
    """Os valores dos campos da dataclass ou do modelo Pydantic."""
    names = (
        type(value).model_fields
        if isinstance(value, BaseModel)
        else [field.name for field in dataclasses.fields(cast("Any", value))]
    )
    return [_attribute_or_none(value, name) for name in names]


def _record_form(value: object, descent: _Descent) -> object:
    """A dataclass ou o modelo cujo repr muda de um processo a outro, pelos atributos; o resto, como veio.

    O repr escreve o conjunto que um campo guarda na ordem de iteração, que muda
    com a semente de hash do processo (`_holds_unordered_set`). O registro sem
    esse conjunto fica pelo repr, como o checkpoint já gravado com ele.
    """
    if _is_record(value) and _holds_unordered_set(value):
        return {"record": type(value).__qualname__, "state": _instance_state(value, descent)}
    return value


def _holds_unordered_set(value: object, path: frozenset[int] = frozenset()) -> bool:
    """Se o valor tem um conjunto que não é só de inteiros, em qualquer nível.

    Desce pelas coleções de `_is_structure_class`, como a tupla, a lista e o
    deque, pelas chaves e pelos valores do Mapping e pelos campos do registro
    (`_is_record`). O hash do inteiro é o próprio valor, e o conjunto só de
    inteiros itera na mesma ordem em todo processo. `path` traz o `id` do que
    está aberto acima do valor: o que volta a ele não é percorrido de novo.
    """
    structure = _is_structure_class(type(value))
    if structure and isinstance(value, collections.abc.Set):
        return not all(isinstance(item, int) for item in value)
    if id(value) in path:
        return False
    if _is_record(value):
        items: Iterable[object] = _record_fields(value)
    elif structure and isinstance(value, collections.abc.Mapping):
        items = [*value.keys(), *value.values()]
    elif structure:
        # O cast não age em tempo de execução, e o teste de mutação troca o tipo à toa.
        items = cast("Iterable[object]", value)  # pragma: no mutate
    else:
        return False
    inner = path | {id(value)}
    return any(_holds_unordered_set(item, inner) for item in items)


def _python_call(value: object) -> object | None:
    """O `__call__` da classe do valor, quando escrito em Python; None no resto.

    O `__call__` da classe embutida é outro chamável sem código, e descer nele
    não terminaria.
    """
    call = type(value).__call__ if callable(value) else None
    return call if isinstance(getattr(call, "__code__", None), CodeType) else None


def _instance_state(value: object, descent: _Descent) -> object:
    """Atributos da instância, do `__dict__` e dos `__slots__`, pela folha da forma canônica.

    O atributo pode voltar ao próprio objeto, direto ou por outro objeto. O
    objeto que já está no caminho da descida entra por um marcador com o nome da
    classe, sem o endereço, que muda a cada processo. O marcador depende só do
    caminho, e não de tudo o que já foi visto: o mesmo objeto em dois atributos
    entra pelos dois, como entrariam dois objetos iguais.

    Por isso a forma do objeto que está num ciclo depende de por onde se chegou a
    ele, e a dele é refeita a cada caminho. A do objeto fora de ciclo não depende:
    nenhum objeto abaixo dele volta a ele, e nenhum objeto acima dele no caminho
    é alcançado de novo. Ela é calculada uma vez e reaproveitada, e o objeto
    alcançado por vários ramos não refaz a descida em cada um, o que dobraria o
    tempo a cada nível. O que separa um do outro é o marcador mais alto da
    subárvore: no objeto do ciclo, ele aponta para o próprio objeto ou para
    cima dele.
    """
    key = id(value)
    if key in descent.depth:
        descent.reach(descent.depth[key])
        return {"cycle": type(value).__name__}
    if key in descent.forms:
        return descent.forms[key][1]
    depth = len(descent.depth)
    descent.depth[key] = depth
    # O valor inicial só é comparado com profundidades, pelo `min` e pelo
    # `lowest > depth`, e qualquer valor acima de `depth` dá o mesmo resultado.
    descent.lowest.append(depth + 1)  # pragma: no mutate
    # O estado do objeto abre um trecho novo de contêineres (ver `_stable`).
    outer, descent.containers = descent.containers, set()
    # No objeto só com `__slots__`, o nome `__dict__` cai no `__getattr__` da
    # classe, que pode devolver qualquer coisa; só o dict é o `__dict__`.
    own = _attribute_or_none(value, "__dict__")
    state = {**(own if isinstance(own, dict) else {}), **_slot_values(value)}
    if (
        dataclasses.is_dataclass(value)
        and not isinstance(value, type)
        and _holds_unordered_set(value)
    ):
        # Um campo init=False pode guardar o default só na classe. Na forma
        # canônica, ele também precisa entrar pelo valor que a instância lê.
        for field in dataclasses.fields(cast("Any", value)):
            if field.name not in state:
                state[field.name] = _attribute_or_none(value, field.name)
    if isinstance(value, _PANDAS_OBJECTS):
        internals = _pandas_internals(type(value))
        state = {name: item for name, item in state.items() if name not in internals}
    form = _stable(state, descent)
    held = _held_value(value, descent)
    if held is not None:
        form = {"value": held, "state": form}
    descent.containers = outer
    del descent.depth[key]
    lowest = descent.lowest.pop()
    descent.reach(lowest)
    if lowest > depth:
        descent.forms[key] = (value, form)
    return form


# Tipos embutidos cujo valor a subclasse guarda fora do `__dict__` e dos
# `__slots__`, como o 5 de `Limite(5)`, a tupla de um NamedTuple ou os itens
# de uma subclasse de deque. Os primeiros saem pelo construtor da classe; os de
# data, cujo construtor não recebe a própria instância, pelo `__repr__` da
# classe, que leva também o fuso e o `fold`.
_BUILTIN_VALUE_TYPES = (
    int,
    float,
    complex,
    str,
    bytes,
    bytearray,
    tuple,
    list,
    dict,
    set,
    frozenset,
    collections.deque,
    Decimal,
)
_DATE_VALUE_TYPES = (dt.datetime, dt.date, dt.time, dt.timedelta)
_VALUE_TYPES = _BUILTIN_VALUE_TYPES + _DATE_VALUE_TYPES


def _held_value(value: object, descent: _Descent) -> object:
    """O que a instância guarda fora dos atributos, na forma canônica; None no resto.

    A tabela e o array do pandas e do numpy, inclusive o Index e o array do
    pandas, entram pelos dados inteiros (`_data_form`), que o pandas guarda no
    `_mgr` ou no array Arrow, cujo repr só os resume e mostra os blocos, e o
    numpy, no buffer; a subclasse de tipo embutido, pelo valor dele.
    """
    if isinstance(value, _TABLES):
        return _data_form(value, descent)
    # O `_stable` devolve o None como veio.
    return _stable(_builtin_value(value), descent)


def _builtin_value(value: object) -> object:
    """O valor de tipo embutido da instância de subclasse dele; None no resto.

    Sai pela classe embutida mais próxima na MRO: pelo construtor dela
    (`int(self)`, `tuple(self)`) ou, nos tipos de data, pelo `__repr__` dela,
    sem o endereço que o repr do fuso possa levar. O construtor passa pelo
    `__int__` ou pelo `__iter__` que a subclasse redefina, e a exceção dele
    deixa o valor de fora, como o atributo que não se lê (ver
    `_attribute_or_none`).
    """
    base = next((cls for cls in type(value).__mro__ if cls in _VALUE_TYPES), None)
    if base is None:
        return None
    try:
        if base in _DATE_VALUE_TYPES:
            return _without_address(vars(base)["__repr__"](value))
        # O valor é instância de `base`, o que o ty não deduz do `__mro__`.
        return cast("Callable[[object], object]", base)(value)
    except Exception:  # noqa: BLE001 (ver a docstring)
        return None


def _attribute_or_none(value: object, name: str) -> object:
    """O atributo, ou None quando a busca dele levanta qualquer exceção.

    O nome que falta vai ao `__getattr__` da classe do usuário, que pode levantar
    outra coisa que não AttributeError, como o KeyError do objeto que guarda os
    atributos num dict. A assinatura não pode levantar: ela é calculada antes da
    primeira linha, e a exceção dela derrubaria a execução inteira.
    """
    try:
        return getattr(value, name)
    except Exception:  # noqa: BLE001 (ver a docstring)
        return None


def _slot_values(value: object) -> dict[str, object]:
    """Atributos atribuídos nos `__slots__` de cada classe da MRO.

    O slot privado (`__peso` na classe `Regra`) fica guardado com o nome da
    classe na frente (`_Regra__peso`), e é por esse nome que se lê. O slot
    `__dict__` já entra por `_instance_state`, e o `__weakref__` é a referência
    fraca de quem observa o objeto, não configuração dele.
    """
    values: dict[str, object] = {}
    for cls in type(value).__mro__:
        namespace = vars(cls)
        slots = namespace.get("__slots__", ())
        for name in (slots,) if isinstance(slots, str) else slots:
            if name in ("__dict__", "__weakref__"):
                continue
            private = name.startswith("__") and not name.endswith("__")
            attribute = f"_{cls.__name__.lstrip('_')}{name}" if private else name
            # Pelo descritor que a própria classe criou para o slot, e não pela
            # busca de atributo, que passaria pela property de mesmo nome de uma
            # subclasse e, no slot não atribuído, pelo `__getattr__`.
            try:
                values[attribute] = namespace[attribute].__get__(value, cls)
            except Exception:  # noqa: BLE001, S112
                # AttributeError é o slot ainda não atribuído, que não tem valor.
                # Outra exceção vem do descritor posto no lugar do slot, ou tirado
                # dele, depois de a classe ser criada; o slot também fica de fora,
                # porque a assinatura não pode levantar (ver `_attribute_or_none`).
                continue
    return values


def _code_form(code: CodeType) -> list[object]:
    """Bytecode, constantes e nomes lidos pela função, sem o arquivo nem a linha.

    Duas funções com o mesmo nome qualificado, como a lambda editada entre uma
    execução e outra, só assinam igual com o mesmo código. O que a função lê de
    fora dele (variável global ou do escopo de fora, valor padrão de argumento, o
    corpo de outra função que ela chama) não entra. O bytecode muda de uma versão
    menor do Python para outra (3.11, 3.12), e o checkpoint de um modelo com função
    não é retomado depois dessa troca. A constante frozenset, que o compilador gera
    para `x in {"a", "b"}`, é ordenada pelo `_stable`.
    """
    return [
        code.co_code.hex(),
        [
            _code_form(constant) if isinstance(constant, CodeType) else _stable(constant)
            for constant in code.co_consts
        ],
        list(code.co_names),
    ]


# O que o repr mostra só pelas primeiras e últimas posições: entra por todas.
_ARRAYS = (np.ndarray, pd.Index, ExtensionArray)
_TABLES = (pd.DataFrame, pd.Series, *_ARRAYS)

_PANDAS_OBJECTS = (pd.DataFrame, pd.Series, pd.Index, ExtensionArray)

# Atributos que o próprio pandas guarda na instância do DataFrame e da Series:
# os dados, que entram por `_data_form`, e o que muda com o uso ou com o arranjo
# dos blocos, como o `_item_cache` do pandas 2 e o repr do `_mgr`.
_TABLE_INTERNALS = frozenset(
    name for plain in (pd.DataFrame(), pd.Series(dtype=object)) for name in vars(plain)
)
_INDEX_INTERNALS = frozenset(vars(pd.Index([])))


def _pandas_internals(cls: type) -> frozenset[str]:
    """Atributos que o pandas guarda na instância da classe dele ou de uma subclasse.

    No DataFrame e na Series, os do DataFrame e da Series vazios. No Index e no
    array do pandas, os do Index vazio, entre eles o `_cache` que o
    `cache_readonly` preenche com o uso, e os que as classes do pandas na MRO
    declaram, como o `_pa_array` do array Arrow, cujo repr mostra o arranjo
    dos blocos.
    """
    if issubclass(cls, (pd.DataFrame, pd.Series)):
        return _TABLE_INTERNALS
    declared = (
        name
        for base in cls.__mro__
        if base.__module__.partition(".")[0] == "pandas"
        for name in inspect.get_annotations(base)
    )
    return _INDEX_INTERNALS | set(declared)


def _stable(value: object, descent: _Descent | None = None) -> object:
    """Forma que serializa igual em qualquer processo.

    As coleções entram pela ABC (`_is_structure_class`): a Sequence como lista,
    o Mapping como dict e o Set como lista ordenada, porque a ordem de iteração
    dele muda com a semente de hash do processo. Chaves de Mapping viram texto
    (ver `_key_form`), para ordenar dict com chaves int e str juntas. O DataFrame
    e a Series entram por `_table_form`; o ndarray, o Index e o array do pandas,
    por `_array_form`.
    Com `descent`, o que não é contêiner passa por `_schema_leaf`; sem ele, fica
    como está.

    O contêiner que já está aberto no caminho entra por um marcador com o nome
    da classe, sem o endereço. O caminho guardado é só o trecho desde o objeto
    aberto mais fundo, que `_instance_state` recomeça. Assim, o ciclo que passa
    por um objeto é marcado no objeto, pela regra de `_instance_state`, e o
    marcador do contêiner só aparece no ciclo feito só de contêineres (ou de
    contêineres e partials). Ele aponta sempre para dentro do estado do objeto
    mais fundo, e por isso não decide se a forma desse objeto é reaproveitada.
    """
    if descent is None:
        # `leaves` só é lido como condição, e o None no lugar do False daria o mesmo.
        descent = _Descent(leaves=False)  # pragma: no mutate
    # O chamável vem antes do contêiner: o NamedTuple com `__call__` entraria
    # pela lista dos valores, sem o código, e a subclasse de dict, só pelos itens.
    # `_callable_leaf` o lê pelo `__call__` e pelo valor embutido ao lado do estado.
    is_container = isinstance(value, _TABLES) or _is_structure_class(type(value))
    if descent.leaves and (not is_container or _python_call(value) is not None):
        return _schema_leaf(value, descent)
    if not is_container:
        return _record_form(value, descent)
    key = id(value)
    if key in descent.containers:
        return {"cycle": type(value).__name__}
    descent.containers.add(key)
    if isinstance(value, _TABLES):
        form: object = _data_form(value, descent)
    elif isinstance(value, collections.abc.Mapping):
        form = {_key_form(name, descent): _stable(item, descent) for name, item in value.items()}
    elif isinstance(value, collections.abc.Set):
        form = sorted((_stable(item, descent) for item in value), key=_stable_repr)
    else:  # a Sequence, o que sobra de `_is_structure_class`; o ty não estreita por ele
        # O cast não age em tempo de execução, e o teste de mutação troca o tipo à toa.
        items = cast("Sequence[object]", value)  # pragma: no mutate
        form = [_stable(item, descent) for item in items]
    descent.containers.remove(key)
    return form


def _key_form(name: object, descent: _Descent) -> str:
    """Chave de Mapping pelo `str`, sem o endereço de memória que ele leve.

    O conjunto, sozinho ou dentro de uma tupla, de uma dataclass ou de um
    modelo, entra pela lista ordenada, e não pela ordem de iteração, que muda
    com a semente de hash do processo (ver `_record_form`). A tupla sem conjunto
    entra pelo `str` dela.
    """
    if _key_needs_form(name):
        name = _stable(name, descent)
    return _without_address(str(name))


def _key_needs_form(name: object) -> bool:
    """Se a chave passa pela forma canônica: o conjunto, o registro com conjunto de texto, e a tupla que contém um deles.

    O registro sem esse conjunto (`_holds_unordered_set`) fica pelo `str`,
    também dentro da tupla, como no checkpoint já gravado com ele.
    """
    if isinstance(name, (set, frozenset)) or (_is_record(name) and _holds_unordered_set(name)):
        return True
    return isinstance(name, tuple) and any(_key_needs_form(item) for item in name)


def _data_form(
    value: pd.DataFrame | pd.Series | np.ndarray | pd.Index | ExtensionArray, descent: _Descent
) -> object:
    """DataFrame e Series por `_table_form`; ndarray, Index e array do pandas, por `_array_form`."""
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return _table_form(value, descent)
    return _array_form(value, descent)


def _table_form(value: pd.DataFrame | pd.Series, descent: _Descent) -> object:
    """DataFrame ou Series pelo conteúdo inteiro, pelos índices, pelos nomes e tipos e pelos `attrs`.

    O repr do pandas mostra só as primeiras e as últimas linhas, e a mudança
    numa célula do meio não apareceria nele.
    """
    frame = isinstance(value, pd.DataFrame)
    columns = list(value.items()) if frame else [(value.name, value)]
    return {
        "table": type(value).__name__,
        "index": _array_form(value.index, descent),
        "labels": _array_form(value.columns, descent) if frame else None,
        "attrs": _stable(value.attrs, descent),
        "columns": [
            [
                _stable(label, descent),
                _dtype_form(column.dtype, descent),
                _column_cells(column, descent),
            ]
            for label, column in columns
        ],
    }


def _array_form(value: np.ndarray | pd.Index | ExtensionArray, descent: _Descent) -> object:
    """ndarray, Index ou array do pandas pelo formato, pelo tipo, pelos nomes e por todas as células.

    O ndarray entra pelos bytes, a custo linear; o de objetos, que não estão nos
    bytes, e o Index e o array do pandas entram como coluna (ver
    `_column_cells`); e o de tipo composto ou de float e complex estendidos, que
    podem ter bytes de preenchimento sem valor definido, pelas células na forma
    canônica.
    """
    names = _stable(list(value.names), descent) if isinstance(value, pd.Index) else None
    if isinstance(value, pd.Index):
        cells = _column_cells(value.to_series(), descent)
    elif not isinstance(value, np.ndarray):
        cells = _column_cells(pd.Series(value), descent)
    elif bool(value.dtype.names) or _extended(value.dtype):
        cells = _stable(value.tolist(), descent)
    elif value.dtype.hasobject:
        cells = _column_cells(pd.Series(np.asarray(value).ravel()), descent)
    else:
        cells = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
    return {
        "shape": list(value.shape),
        "names": names,
        "dtype": _dtype_form(value.dtype, descent),
        "cells": cells,
    }


def _dtype_form(dtype: object, descent: _Descent) -> object:
    """Tipo pelo nome; o categórico, também pelas categorias, na ordem, e por `ordered`."""
    if isinstance(dtype, pd.CategoricalDtype):
        return {"category": _array_form(dtype.categories, descent), "ordered": dtype.ordered}
    return str(dtype)


# Os tipos que o `hash_pandas_object` lê pelos valores: bool, int, uint, timedelta,
# datetime, float e complex (o float e o complex estendidos ficam de fora, ver
# `_extended`).
_HASHED_KINDS = frozenset("biumMfc")
# O maior float e o maior complex que o `hash_pandas_object` lê, em bytes.
_FLOAT64_SIZE = np.dtype(np.float64).itemsize
_COMPLEX128_SIZE = np.dtype(np.complex128).itemsize


def _column_cells(column: pd.Series, descent: _Descent) -> object:
    """Células da coluna, na ordem, por um valor que não muda de um processo a outro.

    A coluna de número, data ou texto entra pelo `hash_pandas_object`, que lê
    toda célula, a custo linear, com chave fixa: o resultado é o mesmo em todo
    processo. A coluna com outros objetos entra pelas células na forma canônica,
    a mesma do resto da assinatura. O pandas não as lê: com lista ou conjunto na
    célula ele levanta, e com outro objeto ele o converte por `str()`, que
    escreve o conjunto na ordem de iteração e leva o endereço do objeto. O
    `to_json` também escreve o conjunto na ordem de iteração, e o repr é truncado.
    O `hash_pandas_object` levanta com o float e o complex estendidos, como o
    `longdouble`, e dá o mesmo valor a todo nulo, como `None` e `NaN` numa
    coluna de objetos; essas colunas também entram pelas células. A coluna
    categórica entra pelo código de cada célula, e as categorias, pelo tipo (ver
    `_dtype_form`).
    """
    if isinstance(column.dtype, pd.CategoricalDtype):
        column = column.cat.codes
    hashable = (column.dtype.kind in _HASHED_KINDS and not _extended(column.dtype)) or infer_dtype(
        column,
        skipna=False,
    ) == "string"
    if not hashable:
        return _stable(column.tolist(), descent)
    cells = hash_pandas_object(
        column,
        index=False,
    ).to_numpy()
    return hashlib.sha256(cells.tobytes()).hexdigest()


def _extended(dtype: np.dtype | ExtensionDtype) -> bool:
    """Se o tipo é float ou complex estendido, como o `longdouble`, maior que o de 64 bits.

    O tipo do pandas sem `itemsize`, como o esparso, não é estendido.
    """
    itemsize = getattr(dtype, "itemsize", None)
    if itemsize is None:
        return False
    return (dtype.kind == "f" and itemsize > _FLOAT64_SIZE) or (
        dtype.kind == "c" and itemsize > _COMPLEX128_SIZE
    )


def _stable_repr(value: object) -> str:
    """Repr sem endereço de memória, que muda a cada processo."""
    return _without_address(repr(value))


_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def _without_address(text: str) -> str:
    return _ADDRESS.sub("", text)
