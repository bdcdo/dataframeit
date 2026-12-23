"""Sistema de condicionais para execução condicional de campos."""

from __future__ import annotations

import logging
import operator
from enum import Enum
from typing import TYPE_CHECKING, Any, TypedDict, cast

from ._exceptions import error_text
from .utils import (
    _is_structure_class,
    _json_default,
    get_nested_pydantic_models,
    list_layers,
    resolve_forward_refs,
    submodels,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pydantic import BaseModel
    from pydantic.fields import FieldInfo
    from pydantic.json_schema import JsonDict

    from .llm import SearchGroupConfig

    # (caminho, nome do campo, FieldInfo, modelo dono, tem configuração)
    ConfiguredField = tuple[str, str, FieldInfo, type[BaseModel], bool]

logger = logging.getLogger(__name__)

# Chaves de configuração per-field reconhecidas em json_schema_extra
_FIELD_CONFIG_KEYS = (
    "prompt",
    "prompt_replace",
    "prompt_append",
    "search_depth",
    "max_results",
    "max_search_calls",
)

# Chaves de execução condicional em json_schema_extra. Só a extração com busca
# por campo ou por grupo (agent.field_extractor) as aplica, e só nos campos de
# primeiro nível.
_CONDITIONAL_KEYS = ("condition", "depends_on")


class FieldConfig(TypedDict, total=False):
    """Configuração de um campo lida do json_schema_extra por _get_field_config.

    `prompt` traz o `prompt` ou o `prompt_replace` do campo. Os valores chegam
    como o usuário os escreveu, e os tipos declarados são os esperados: a forma
    de `condition` e `depends_on` é conferida por _check_condition e
    _declared_depends_on.
    """

    prompt: str | None
    prompt_append: str | None
    search_depth: str | None
    max_results: int | None
    max_search_calls: int | None
    depends_on: object
    condition: object


def _get_field_config(extra: dict[str, Any]) -> FieldConfig:
    """Extrai configurações relevantes do json_schema_extra.

    Args:
        extra: Dicionário json_schema_extra do campo Pydantic.

    Returns:
        Dicionário com configurações extraídas (prompt, prompt_append,
        search_depth, max_results, depends_on, condition). `depends_on`
        é normalmente derivado automaticamente de `condition` (quando
        dict) — só precisa ser declarado para `condition` callable; as
        formas aceitas estão em `_declared_depends_on`.
    """
    return {
        "prompt": extra.get("prompt") or extra.get("prompt_replace"),
        "prompt_append": extra.get("prompt_append"),
        "search_depth": extra.get("search_depth"),
        "max_results": extra.get("max_results"),
        "max_search_calls": extra.get("max_search_calls"),
        "depends_on": extra.get("depends_on"),
        "condition": extra.get("condition"),
    }


def _model_field_configs(pydantic_model: type[BaseModel]) -> dict[str, FieldConfig]:
    """Configuração de cada campo de primeiro nível; vazia sem json_schema_extra em dict."""
    return {
        name: _get_field_config(info.json_schema_extra)
        if isinstance(info.json_schema_extra, dict)
        else {}
        for name, info in pydantic_model.model_fields.items()
    }


# Operadores de comparação de uma condição em dict, na ordem em que são
# procurados: símbolo usado no log e função que compara valor e operando.
_CONDITION_OPERATORS: dict[str, tuple[str, Callable[[Any, Any], bool]]] = {
    "equals": ("==", operator.eq),
    "not_equals": ("!=", operator.ne),
    "in": ("in", lambda value, options: value in options),
    "not_in": ("not in", lambda value, options: value not in options),
}

# Operandos aceitos por `in` e `not_in`. Texto fica de fora porque `in` sobre
# texto busca substring: {"in": "pfj"} aceitaria "pf", "fj" e "j".
_MEMBERSHIP_OPERAND_TYPES = (list, tuple, set, frozenset)


def field_condition(
    condition: Callable[[dict[str, Any]], bool],
    depends_on: str | list[str] | tuple[str, ...],
) -> JsonDict:
    """Monta o `json_schema_extra` de um campo com condição callable.

    O campo só é pedido ao LLM quando `condition` devolve verdadeiro para os
    campos já preenchidos da linha. Os campos lidos pela função vão em
    `depends_on`, para que sejam extraídos antes dela.

    Args:
        condition: Função que recebe o dict dos campos já preenchidos e devolve
            bool.
        depends_on: Nome do campo lido pela função, ou lista ou tupla de nomes.
            Campo de modelo aninhado usa notação de ponto (`endereco.cidade`).

    Returns:
        `{"condition": condition, "depends_on": [...]}`, o mesmo dict que se
        escreveria à mão em `json_schema_extra`. Outras chaves por campo entram
        desempacotando-o: `{**field_condition(...), "search_depth": "advanced"}`.

    Raises:
        ValueError: Se `condition` não é callable, ou se `depends_on` não é
            texto, lista ou tupla, ou está vazio.

    Examples:
        >>> from pydantic import BaseModel, Field
        >>> class Pedido(BaseModel):
        ...     tipo_cliente: str
        ...     desconto: float | None = Field(
        ...         default=None,
        ...         json_schema_extra=field_condition(
        ...             lambda dados: dados.get("tipo_cliente") == "vip",
        ...             depends_on="tipo_cliente",
        ...         ),
        ...     )
    """
    if not callable(condition):
        msg = f"field_condition recebeu {condition!r}: a condição deve ser uma função"
        raise ValueError(msg)  # noqa: TRY004 (a mesma exceção de _check_condition)
    # Aceita as mesmas formas do dict escrito à mão. Cada nome é conferido antes
    # de processar, com o nome do campo na mensagem (_declared_depends_on);
    # aqui se recusa também a lista vazia, que deixaria a condição sem ordem
    # garantida.
    if not isinstance(depends_on, (str, list, tuple)) or not depends_on:
        msg = (
            f"field_condition recebeu 'depends_on' {depends_on!r}: declare os campos lidos "
            "pela condição, com o nome de um campo em texto ou uma lista ou tupla de nomes"
        )
        raise ValueError(msg)
    names = [depends_on] if isinstance(depends_on, str) else list(depends_on)
    # O pydantic tipa json_schema_extra como JSON, e uma função não é JSON; o
    # cast é o que deixa o Field aceitar o dict no checker de tipos. A função
    # não chega ao schema enviado ao LLM, porque agent._llm_field tira
    # `condition` e `depends_on` do campo antes de montá-lo.
    extra = {"condition": condition, "depends_on": names}
    # O cast não age em tempo de execução, e o teste de mutação troca o tipo à toa.
    return cast("JsonDict", extra)  # pragma: no mutate


def _collect_configured_fields(
    pydantic_model: type[BaseModel], prefix: str = "", _visited: set[int] | None = None
) -> list[ConfiguredField]:
    """Coleta todos os campos com json_schema_extra de busca, incluindo aninhados.

    Args:
        pydantic_model: Modelo Pydantic a analisar.
        prefix: Prefixo do caminho (usado internamente para recursão).
        _visited: Conjunto de modelos já visitados (previne loops infinitos).

    Returns:
        Lista de tuplas: (path, field_name, field_info, parent_model, has_config)
        Ex: ("pedidos.info_medicamento", "status_anvisa_atual", <FieldInfo>, InformacoesMedicamento, True)
    """
    if _visited is None:
        _visited = set()

    # Evitar loops em modelos auto-referenciais. O conjunto guarda só os
    # ancestrais do caminho: o mesmo modelo em dois campos irmãos
    # (residencial e comercial) é percorrido nos dois.
    model_id = id(pydantic_model)
    if model_id in _visited:
        return []
    _visited = _visited | {model_id}

    results = []

    for field_name, field_info in pydantic_model.model_fields.items():
        path = f"{prefix}.{field_name}" if prefix else field_name

        extra = field_info.json_schema_extra
        if isinstance(extra, dict) and any(k in extra for k in _FIELD_CONFIG_KEYS):
            results.append((path, field_name, field_info, pydantic_model, True))

        annotation = resolve_forward_refs(field_info.annotation, pydantic_model)
        for nested_model in get_nested_pydantic_models(annotation):
            results.extend(_collect_configured_fields(nested_model, path, _visited))

    return results


def _walk_fields(
    pydantic_model: type[BaseModel],
    prefix: str = "",
    list_depth: int = 0,
    _visited: set[int] | None = None,
) -> Iterator[tuple[str, FieldInfo, int]]:
    """Percorre todos os campos, inclusive aninhados, com a profundidade de lista.

    Yields:
        Tuplas (path, field_info, list_depth), em que list_depth conta quantos
        List[Model] o caminho atravessa até o modelo que contém o campo.
    """
    if _visited is None:
        _visited = set()
    if id(pydantic_model) in _visited:
        return
    _visited = _visited | {id(pydantic_model)}

    for field_name, field_info in pydantic_model.model_fields.items():
        path = f"{prefix}.{field_name}" if prefix else field_name
        yield path, field_info, list_depth

        annotation = resolve_forward_refs(field_info.annotation, pydantic_model)
        for nested_model in get_nested_pydantic_models(annotation):
            yield from _walk_fields(
                nested_model,
                path,
                list_depth + (list_layers(annotation, nested_model) or 0),
                _visited,
            )


def get_nested_value(data: dict[str, Any], field_path: str) -> Any:  # noqa: ANN401 (valor do campo, de qualquer tipo)
    """Obtém valor de um campo potencialmente aninhado.

    Args:
        data: Dicionário com os dados.
        field_path: Caminho do campo (ex: 'endereco.cidade' ou 'nome').

    Returns:
        Valor do campo ou None se não encontrado.

    Examples:
        >>> data = {'endereco': {'cidade': 'SP', 'rua': 'Paulista'}, 'nome': 'João'}
        >>> get_nested_value(data, 'nome')
        'João'
        >>> get_nested_value(data, 'endereco.cidade')
        'SP'
        >>> get_nested_value(data, 'nao_existe')
        None
    """
    if not field_path:
        return None

    parts = field_path.split(".")
    current = data

    for part in parts:
        if not isinstance(current, dict):
            return None
        current = current.get(part)
        if current is None:
            return None

    return current


def _by_value(value: object) -> object:
    """O valor na forma em que o checkpoint o grava.

    O campo chega à condição pelo `model_dump` da resposta, com o membro de
    Enum como membro e a coleção no tipo do campo (tupla, conjunto, deque).
    O checkpoint grava a estrutura em JSON (`_json_default`), com o membro
    pelo valor e a coleção como lista ou dict. Levados o campo e o operando a
    essa forma, a condição vale com o operando escrito como valor ou como
    membro, e com a coleção escrita como lista. A conversão desce pelos itens
    e pelos valores do dict, a forma em que o submodelo chega.

    O conjunto sai na ordem fixa do `_json_default`, e por isso é igual ao
    conjunto do operando em qualquer ordem.
    """
    if isinstance(value, Enum):
        return value.value
    if not _is_structure_class(type(value)):
        return value
    value = _json_default(value)
    if isinstance(value, dict):
        return {key: _by_value(item) for key, item in value.items()}
    # O cast não age em tempo de execução, e o teste de mutação troca o tipo à toa.
    items = cast("list[Any]", value)  # pragma: no mutate
    return [_by_value(item) for item in items]


def evaluate_condition(  # noqa: PLR0911 (uma saída por forma de condição)
    condition: object, field_data: dict[str, Any], field_name: str
) -> bool:
    """Avalia se uma condição é satisfeita.

    Args:
        condition: Condição a avaliar. Pode ser:
            - Dict com chaves 'field' e 'equals'/'not_equals'/'in'/'not_in'
            - Callable que recebe field_data e retorna bool
            - None (sempre True)
        field_data: Dados dos campos já processados.
        field_name: Nome do campo atual (para logging).

    O valor do campo e o operando são comparados na forma em que a retomada os
    relê (ver `_by_value`). No `in` e no `not_in`, o operando é a coleção das
    opções, e cada opção passa pela mesma conversão.

    Returns:
        True se a condição é satisfeita, False caso contrário.

    Examples:
        >>> data = {'tipo': 'pf', 'status': 'ativo'}
        >>> evaluate_condition({'field': 'tipo', 'equals': 'pf'}, data, 'cpf')
        True
        >>> evaluate_condition({'field': 'tipo', 'equals': 'pj'}, data, 'cnpj')
        False
        >>> evaluate_condition({'field': 'status', 'in': ['ativo', 'pendente']}, data, 'x')
        True
    """
    if condition is None:
        return True

    # Callable condition
    if callable(condition):
        try:
            return bool(condition(field_data))
        except Exception as e:  # noqa: BLE001 (a função do usuário pode levantar qualquer erro)
            logger.warning(
                "Erro ao avaliar condição callable para campo '%s': %s", field_name, error_text(e)
            )
            return False

    # Dict-based condition
    if isinstance(condition, dict):
        field_path = condition.get("field")
        if not field_path:
            logger.warning("Condição para campo '%s' não tem 'field' definido", field_name)
            return False

        value = get_nested_value(field_data, field_path)

        for key, (symbol, compare) in _CONDITION_OPERATORS.items():
            if key in condition:
                result = compare(_by_value(value), _by_value(condition[key]))
                logger.debug(
                    "Campo '%s': %s=%s %s %s -> %s",
                    field_name,
                    field_path,
                    value,
                    symbol,
                    condition[key],
                    result,
                )
                return result

        # exists (campo existe e não é None)
        if "exists" in condition:
            expected_exists = condition["exists"]
            result = (value is not None) == expected_exists
            logger.debug(
                "Campo '%s': %s exists=%s == %s -> %s",
                field_name,
                field_path,
                value is not None,
                expected_exists,
                result,
            )
            return result

        logger.warning(
            "Condição para campo '%s' não tem operador válido "
            "(equals, not_equals, in, not_in, exists)",
            field_name,
        )
        return False

    logger.warning("Condição para campo '%s' tem tipo inválido: %s", field_name, type(condition))
    return False


def check_dependencies_exist(depends_on: list[str], pydantic_model: type[BaseModel]) -> list[str]:
    """Verifica se todas as dependências existem no modelo, com o caminho aninhado inteiro.

    Args:
        depends_on: Lista de campos dos quais este campo depende. Campo de
            modelo aninhado usa notação de ponto (`endereco.cidade`).
        pydantic_model: Modelo Pydantic contra o qual os caminhos são conferidos.

    Returns:
        Lista de dependências inexistentes (vazia se todas existem).
    """
    return [dep for dep in depends_on if not _path_exists(dep, pydantic_model)]


def _path_exists(path: str, pydantic_model: type[BaseModel]) -> bool:
    """Se cada segmento do caminho é campo do modelo a que o segmento anterior leva.

    O caminho é conferido enquanto o valor do segmento só pode ser modelo ou
    escalar (`submodels`): o seguinte tem de ser campo de um dos modelos. O
    escalar, como `str`, `int` ou `Enum`, não tem chave, e o caminho que segue
    depois dele é recusado, porque nunca teria valor; a lista, a tupla ou
    outra coleção também, porque `get_nested_value` não entra nelas. Na união,
    como `Union[PessoaFisica, PessoaJuridica]`, cada modelo que tem o segmento é um
    ramo, e o caminho vale quando algum ramo chega ao fim: os dois modelos
    podem ter `documento` com submodelos diferentes, e `documento.cnpj` existe
    pelo segundo. Depois de um campo que pode ter chave que nenhum modelo
    declara, como `dict` ou `Any`, não há campo contra o qual conferir o
    resto, e ele é aceito; na avaliação, `get_nested_value` segue esse resto
    pelas chaves do dict.
    """
    models = [pydantic_model]
    for part in path.split("."):
        owners = [model for model in models if part in model.model_fields]
        if not owners:
            return False
        models = []
        for owner in owners:
            branch = submodels(resolve_forward_refs(owner.model_fields[part].annotation, owner))
            if branch is None:
                return True
            models.extend(branch)
    return True


# Estado de cada nó na busca em profundidade de detect_circular_dependencies.
_NOT_VISITED, _IN_PROGRESS, _DONE = 0, 1, 2


def detect_circular_dependencies(dependencies: dict[str, list[str]]) -> list[str] | None:
    """Detecta dependências circulares usando DFS.

    Args:
        dependencies: Dict mapeando campo -> lista de dependências.

    Returns:
        Lista com ciclo detectado, ou None se não há ciclos.

    Examples:
        >>> deps = {'a': ['b'], 'b': ['c'], 'c': ['a']}
        >>> detect_circular_dependencies(deps)
        ['a', 'b', 'c', 'a']
        >>> deps = {'a': ['b'], 'b': ['c'], 'c': []}
        >>> detect_circular_dependencies(deps)
        None
    """
    state = dict.fromkeys(dependencies, _NOT_VISITED)
    path = []

    def dfs(field: str) -> list[str] | None:
        if state[field] == _DONE:
            return None
        if state[field] == _IN_PROGRESS:  # Ciclo detectado
            # Retorna o ciclo completo
            cycle_start = path.index(field)
            return [*path[cycle_start:], field]

        state[field] = _IN_PROGRESS
        path.append(field)

        for dep in dependencies[field]:
            # Um caminho aninhado depende do campo raiz. Quem chama já recusou a
            # dependência inexistente, e todo campo raiz é chave do grafo.
            cycle = dfs(dep.split(".")[0])
            if bool(cycle):
                return cycle

        path.pop()
        # Sem a marca, que o teste de mutação troca por None, o nó seria
        # visitado de novo, com o mesmo resultado.
        state[field] = _DONE  # pragma: no mutate
        return None

    for field in dependencies:
        if state[field] == _NOT_VISITED:
            cycle = dfs(field)
            if bool(cycle):
                return cycle

    return None


def topological_sort(dependencies: dict[str, list[str]]) -> list[str]:
    """Ordena campos baseado em dependências usando ordenação topológica.

    Args:
        dependencies: Dict mapeando campo -> lista de dependências.

    Returns:
        Lista de campos ordenados (dependências primeiro).

    Raises:
        ValueError: Se há dependências circulares.

    Examples:
        >>> deps = {'a': [], 'b': ['a'], 'c': ['a', 'b']}
        >>> topological_sort(deps)
        ['a', 'b', 'c']
    """
    # Detectar ciclos primeiro
    cycle = detect_circular_dependencies(dependencies)
    if bool(cycle):
        msg = f"Dependências circulares detectadas: {' -> '.join(cycle)}"
        raise ValueError(msg)

    # Cada campo depende de um conjunto de raízes: 'endereco.cidade' e
    # 'endereco.uf' são a mesma dependência, e contá-las duas vezes deixaria o
    # grau de entrada acima de zero para sempre, com o campo fora da ordem.
    root_deps = {field: {dep.split(".")[0] for dep in deps} for field, deps in dependencies.items()}
    in_degree = {field: len(roots) for field, roots in root_deps.items()}

    # Fila com nós sem dependências
    queue = [field for field, degree in in_degree.items() if degree == 0]
    result = []

    while queue:
        current = queue.pop(0)
        result.append(current)

        for field, roots in root_deps.items():
            if current in roots:
                in_degree[field] -= 1
                if in_degree[field] == 0:
                    queue.append(field)

    return result


def _declared_depends_on(field_name: str, depends_on: object) -> list[str]:
    """Lista dos nomes declarados em `depends_on`: um nome, ou lista ou tupla de nomes.

    Raises:
        ValueError: Para qualquer outra forma, inclusive item que não seja
            texto. Um set não tem ordem, e um gerador se esgota na primeira
            leitura; aceitá-los em silêncio perderia a dependência declarada.
    """
    if depends_on is None:
        return []
    if isinstance(depends_on, str):
        return [depends_on]
    if isinstance(depends_on, (list, tuple)) and all(isinstance(dep, str) for dep in depends_on):
        return list(depends_on)
    msg = (
        f"Campo '{field_name}' tem 'depends_on' {depends_on!r}: use o nome de um campo "
        "em texto, ou uma lista ou tupla de nomes"
    )
    raise ValueError(msg)


def _check_condition(field_name: str, condition: object) -> None:
    """Confere a forma de `condition` antes de processar.

    `evaluate_condition` trata a forma malformada como condição falsa, com aviso
    a cada linha; conferida aqui, ela levanta erro uma vez, antes da primeira
    chamada ao LLM.

    Raises:
        ValueError: Se `condition` não é dict nem callable, se `field` não é o
            nome de um campo em texto, se falta um operador, ou se o operando
            de `in` ou `not_in` não é lista, tupla, set ou frozenset.
    """
    if condition is None or callable(condition):
        return
    if isinstance(condition, dict):
        field_path = condition.get("field")
        operators = [*_CONDITION_OPERATORS, "exists"]
        bad_operand = next(
            (
                key
                for key in ("in", "not_in")
                if key in condition and not isinstance(condition[key], _MEMBERSHIP_OPERAND_TYPES)
            ),
            None,
        )
        if not isinstance(field_path, str) or not field_path:
            problem = "'field' deve ser o nome de um campo em texto"
        elif not any(key in condition for key in operators):
            problem = f"falta um operador, um de {', '.join(operators)}"
        elif bad_operand is not None:
            problem = (
                f"'{bad_operand}' deve ser uma lista, tupla, set ou frozenset dos valores aceitos"
            )
        else:
            return
    else:
        problem = (
            "use um dict com 'field' e um operador, ou uma função que recebe os campos "
            "já preenchidos"
        )
    msg = f"Campo '{field_name}' tem 'condition' {condition!r}: {problem}"
    raise ValueError(msg)


def _resolve_depends_on(field_name: str, config: FieldConfig) -> list[str]:
    """Resolve as dependências de um campo a partir de sua configuração.

    Regras:
    1. Sem `condition`, `depends_on` é ignorado (com warning) — sem condition, ordem não afeta o resultado.
    2. Com `condition` dict, a dep do campo raiz de `condition['field']` é unida ao `depends_on` explícito.
    3. Com `condition` callable sem `depends_on`, retorna lista vazia (com warning).

    Raises:
        ValueError: Se `depends_on` ou `condition` têm forma não aceita (ver
            _declared_depends_on e _check_condition).
    """
    explicit = _declared_depends_on(field_name, config.get("depends_on"))
    condition = config.get("condition")
    _check_condition(field_name, condition)

    if condition is None:
        if explicit:
            logger.warning(
                "Campo '%s' tem 'depends_on' mas não tem 'condition': "
                "depends_on será ignorado (sem condition, ordem não afeta o resultado).",
                field_name,
            )
        return []

    derived: list[str] = []
    if isinstance(condition, dict):
        derived = [condition["field"].split(".")[0]]
    elif not explicit:
        logger.warning(
            "Campo '%s' tem 'condition' callable sem 'depends_on': "
            "a ordem de execução não é garantida. Declare 'depends_on' com os campos "
            "lidos pela função.",
            field_name,
        )

    result = list(explicit)
    for dep in derived:
        if dep not in result:
            result.append(dep)
    return result


def get_field_execution_order(
    pydantic_model: type[BaseModel], field_configs: dict[str, FieldConfig]
) -> tuple[list[str], dict[str, list[str]]]:
    """Determina ordem de execução dos campos baseado em dependências.

    Dependências são derivadas automaticamente de `condition` (quando dict)
    ou declaradas explicitamente via `depends_on` (necessário apenas para
    `condition` callable).

    Args:
        pydantic_model: Modelo Pydantic.
        field_configs: Dict mapeando campo -> config (com 'condition' e/ou 'depends_on').

    Returns:
        Tupla (ordem_de_execução, mapa_de_dependências).

    Raises:
        ValueError: Se há dependências inválidas ou circulares.
    """
    dependencies = {}

    # A ordem do modelo fixa a ordem entre campos independentes:
    # topological_sort segue a ordem de inserção do dict.
    for field_name in pydantic_model.model_fields:
        config = field_configs.get(field_name, {})
        depends_on = _resolve_depends_on(field_name, config)

        missing = check_dependencies_exist(depends_on, pydantic_model)
        condition = config.get("condition")
        if not missing and isinstance(condition, dict):
            # Da condição dict, a dependência é a raiz do caminho, que basta à
            # ordem; o caminho inteiro, que é o que a condição lê, é conferido
            # aqui, para que o erro de digitação depois da raiz não deixe a
            # condição sempre falsa.
            missing = check_dependencies_exist([condition["field"]], pydantic_model)
        if missing:
            msg = f"Campo '{field_name}' depende de campos inexistentes: {missing}"
            raise ValueError(msg)

        dependencies[field_name] = depends_on

    ordered = topological_sort(dependencies)

    return ordered, dependencies


def get_group_execution_units(
    pydantic_model: type[BaseModel],
    groups: dict[str, SearchGroupConfig],
    dependencies: dict[str, list[str]],
) -> tuple[list[tuple[str, str, SearchGroupConfig | None]], dict[str, str], dict[str, list[str]]]:
    """Monta as unidades de execução do modo por grupo e suas dependências.

    Cada grupo e cada campo fora de grupo é uma unidade. As chaves são índices
    em texto porque topological_sort interpreta '.' como caminho aninhado, e
    nome de grupo é livre.

    Returns:
        Tupla (units, unit_of_field, unit_dependencies): a lista de
        (tipo, nome, config do grupo ou None), o índice da unidade de cada
        campo e o grafo de dependências entre unidades.

    Raises:
        ValueError: Se há ciclo entre unidades, inclusive entre um grupo e um
            campo de fora dele.
    """
    grouped_fields = set()
    for group_config in groups.values():
        grouped_fields.update(group_config.fields)

    units: list[tuple[str, str, SearchGroupConfig | None]] = [
        ("group", group_name, group_config) for group_name, group_config in groups.items()
    ]
    units += [
        # Só o rótulo "group" é comparado, e o teste de mutação troca à toa o
        # do campo, que serve de leitura.
        ("field", field_name, None)  # pragma: no mutate
        for field_name in pydantic_model.model_fields
        if field_name not in grouped_fields
    ]

    unit_of_field = {}
    for index, (_, name, group_config) in enumerate(units):
        for field_name in group_config.fields if group_config is not None else [name]:
            unit_of_field[field_name] = str(index)

    unit_dependencies = {str(index): [] for index in range(len(units))}
    for field_name, deps in dependencies.items():
        unit = unit_of_field[field_name]
        for dep in deps:
            dep_unit = unit_of_field[dep.split(".")[0]]
            if dep_unit != unit and dep_unit not in unit_dependencies[unit]:
                unit_dependencies[unit].append(dep_unit)

    cycle = detect_circular_dependencies(unit_dependencies)
    if bool(cycle):
        labels = [
            f"grupo '{units[int(key)][1]}'"
            if units[int(key)][0] == "group"
            else f"'{units[int(key)][1]}'"
            for key in cycle
        ]
        msg = f"Dependências circulares entre grupos e campos: {' -> '.join(labels)}"
        raise ValueError(msg)

    return units, unit_of_field, unit_dependencies


def should_skip_field(
    field_name: str, field_config: FieldConfig, field_data: dict[str, Any]
) -> bool:
    """Verifica se um campo deve ser pulado baseado em suas condições.

    Args:
        field_name: Nome do campo.
        field_config: Configuração do campo (com 'condition').
        field_data: Dados dos campos já processados.

    Returns:
        True se o campo deve ser pulado, False caso contrário.
    """
    # `is None`, e não falsidade, para concordar com evaluate_condition, que
    # trata o dict vazio como condição falsa. Pela API, a forma malformada
    # nem chega aqui: _check_condition a recusa antes de processar.
    condition = field_config.get("condition")
    if condition is None:
        return False

    # Se a condição não é satisfeita, pular o campo
    satisfied = evaluate_condition(condition, field_data, field_name)

    if not satisfied:
        logger.info("Campo '%s' pulado (condição não satisfeita)", field_name)

    return not satisfied
