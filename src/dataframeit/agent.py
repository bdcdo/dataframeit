"""Processamento baseado em agente com busca web.

Suporta múltiplos provedores de busca:
- Tavily: Motor de busca otimizado para IA
- Exa: Motor de busca semântico
"""

from __future__ import annotations

import json
import logging
import time
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypedDict, cast
from uuid import uuid4

from pydantic import BaseModel, ValidationError, create_model
from typing_extensions import override

from ._exceptions import (
    ProviderAbortError,
    ProviderOutputError,
    error_text,
    validation_error_summary,
)
from .conditional import (
    _CONDITIONAL_KEYS,
    _FIELD_CONFIG_KEYS,
    FieldConfig,
    _collect_configured_fields,
    _get_field_config,
    _model_field_configs,
    evaluate_condition,
    get_field_execution_order,
    get_group_execution_units,
    should_skip_field,
    topological_sort,
)
from .errors import dump_response, retry_with_backoff
from .llm import (
    _USAGE_COUNTERS,
    CacheMarker,
    LLMConfig,
    SearchConfig,
    SearchGroupConfig,
    Usage,
    _BuildOnce,
    _messages,
    _parse_usage_metadata,
    _ParserUsageCapture,
    _rejected_output,
    _set_failed_usage,
    _take_failed_usage,
    build_structured_llm,
    building,
    chat_model,
    forces_tool_choice,
    history_cache_settings,
    native_output_settings,
    native_structured_output,
    prompt_cache_marker,
    prompt_content,
    structured_attempt,
)
from .search import get_provider
from .utils import (
    _dropped_by_model_serializer,
    _excluded_fields,
    _skipping_model,
    is_list_of_pydantic_model,
    models_outside_lists,
    resolve_forward_refs,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from uuid import UUID

    from langchain.agents.middleware import AgentMiddleware, ModelRequest
    from langchain_core.messages import AnyMessage, BaseMessage
    from langchain_core.runnables import Runnable
    from pydantic.fields import FieldInfo

    from .conditional import ConfiguredField
    from .search import SearchProvider

logger = logging.getLogger(__name__)


class _AgentUsageCapture(_ParserUsageCapture):
    """Uso de chamadas terminadas antes de o agente levantar uma exceção."""

    def __init__(self, search_tool_name: str) -> None:
        super().__init__()
        self.search_tool_name = search_tool_name
        self._tool_runs: set[UUID] = set()
        self.search_count = 0

    @override
    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, *, run_id: UUID, **kwargs: Any
    ) -> None:
        del input_str
        if serialized.get("name") == self.search_tool_name:
            with self._lock:
                self._tool_runs.add(run_id)

    @override
    def on_tool_end(self, output: object, *, run_id: UUID, **kwargs: Any) -> None:
        del output
        with self._lock:
            if run_id in self._tool_runs:
                self._tool_runs.remove(run_id)
                self.search_count += 1


def _empty_usage() -> Usage:
    return {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
        "search_credits": 0,
        "search_count": 0,
    }


def _add_usage(total: Usage, usage: Usage) -> None:
    """Soma em `total` os contadores de `usage`; a chave ausente conta como zero."""
    for key in _USAGE_COUNTERS:
        total[key] = total.get(key, 0) + usage.get(key, 0)


_LIBRARY_EXTRA_KEYS = frozenset(_FIELD_CONFIG_KEYS + _CONDITIONAL_KEYS)

# Campos simples do item que entram no contexto da busca por item.
_MAX_CONTEXT_FIELDS = 3


def _search_config(config: LLMConfig) -> SearchConfig:
    """SearchConfig da execução com busca.

    O core só chama os modos de busca com use_search=True, e é nesse caso que
    ele monta a SearchConfig; o cast apenas registra essa garantia para o ty.
    """
    return cast("SearchConfig", config.search_config)


def _query_model(name: str, fields: dict[str, tuple[Any, FieldInfo]]) -> type[BaseModel]:
    """Modelo Pydantic montado na hora com os campos pedidos numa chamada."""
    # Os campos chegam por **kwargs, e o ty não casa esse dict com as
    # sobrecargas de create_model.
    return create_model(name, **fields)  # ty: ignore[no-matching-overload]


def _field_model(owner: type[BaseModel], field_name: str) -> type[BaseModel]:
    """O modelo com só o campo `field_name` de `owner`, com que a extração por campo o pede."""
    return _query_model(
        f"{owner.__name__}_{field_name}",
        {field_name: _llm_field_spec(owner.model_fields[field_name], owner)},
    )


def _llm_field(field_info: FieldInfo) -> FieldInfo:
    """Cópia do FieldInfo sem as chaves de configuração da biblioteca.

    `condition`, `depends_on` e as chaves de busca por campo servem ao
    dataframeit e não descrevem o campo para o LLM. Elas iriam no JSON Schema
    do modelo montado para a chamada, e uma `condition` callable nem
    serializa. O FieldInfo original fica intacto, porque é do modelo do
    usuário e é relido a cada linha. Um json_schema_extra callable é do
    usuário e não carrega essas chaves, então passa como está.

    Só o campo extraído é limpo. Num modelo aninhado, as chaves de busca dos
    campos internos seguem no $defs do schema como metadado; `condition` e
    `depends_on` ali são recusados antes do processamento.
    """
    extra = field_info.json_schema_extra
    if not isinstance(extra, dict) or not (_LIBRARY_EXTRA_KEYS & extra.keys()):
        return field_info

    cleaned = copy(field_info)
    cleaned.json_schema_extra = {
        key: value for key, value in extra.items() if key not in _LIBRARY_EXTRA_KEYS
    } or None
    # copy() compartilha _attributes_set, de onde o Pydantic remonta o campo
    # ao mesclar FieldInfo; sem ajustar, a condition voltaria por ali.
    attributes = dict(getattr(field_info, "_attributes_set", {}))
    if cleaned.json_schema_extra is None:
        attributes.pop("json_schema_extra", None)
    else:
        attributes["json_schema_extra"] = cleaned.json_schema_extra
    cleaned._attributes_set = attributes  # noqa: SLF001 (ver o comentário acima)
    return cleaned


def _llm_field_spec(field_info: FieldInfo, owner: type[BaseModel]) -> tuple[Any, FieldInfo]:
    """Par (anotação, FieldInfo) para create_model de um campo do modelo `owner`.

    A anotação vai com as referências adiantadas resolvidas: fora do modelo
    dono, `list['Item']` não se resolve, e o Pydantic recusa o modelo novo.
    """
    return resolve_forward_refs(field_info.annotation, owner), _llm_field(field_info)


def _with_text_placeholder(prompt: str) -> str:
    """Garante que o prompt leve o texto da linha, como o prompt principal."""
    if "{texto}" in prompt:
        return prompt
    return f"{prompt.rstrip()}\n\nTexto a analisar:\n{{texto}}"


def _build_field_prompt(
    user_prompt: str, field_name: str, field_description: str | None, field_config: FieldConfig
) -> str:
    """Constrói o prompt para um campo específico.

    Args:
        user_prompt: Template do prompt base do usuário.
        field_name: Nome do campo sendo processado.
        field_description: Descrição do campo (opcional).
        field_config: Configurações extraídas do json_schema_extra.

    Returns:
        Prompt construído para o campo.
    """
    prompt_replace = field_config.get("prompt")
    prompt_append = field_config.get("prompt_append")

    if bool(prompt_replace):
        # Substitui o prompt do usuário, que é quem levava o {texto}
        return _with_text_placeholder(prompt_replace)

    # Base: prompt original + instrução do campo
    base_prompt = f"{user_prompt}\n\nResponda APENAS o campo: {field_name}"
    if bool(field_description):
        base_prompt += f" ({field_description})"

    if bool(prompt_append):
        # Adiciona texto customizado
        base_prompt += f"\n\n{prompt_append}"

    return base_prompt


def _with_search_overrides(
    config: LLMConfig,
    search_depth: str | None = None,
    max_results: int | None = None,
    max_search_calls: int | None = None,
) -> LLMConfig:
    """Cria novo LLMConfig com os overrides de busca de um campo ou grupo.

    Args:
        config: Configuração base do LLM.
        search_depth: Profundidade que substitui a global, ou None.
        max_results: Número de resultados que substitui o global, ou None.
        max_search_calls: Teto de buscas que substitui o global, ou None.

    Returns:
        LLMConfig original se não há overrides, ou cópia com a SearchConfig
        sobrescrita. A config original nunca é mutada, porque é compartilhada
        entre linhas e threads.
    """
    if search_depth is None and max_results is None and max_search_calls is None:
        return config

    new_config = copy(config)
    new_search_config = copy(_search_config(config))

    if search_depth is not None:
        new_search_config.search_depth = search_depth
    if max_results is not None:
        new_search_config.max_results = max_results
    if max_search_calls is not None:
        new_search_config.max_search_calls = max_search_calls

    new_config.search_config = new_search_config
    return new_config


def _with_field_overrides(config: LLMConfig, field_config: FieldConfig) -> LLMConfig:
    """Aplica os overrides de busca de um campo, lidos de _get_field_config."""
    return _with_search_overrides(
        config,
        field_config.get("search_depth"),
        field_config.get("max_results"),
        field_config.get("max_search_calls"),
    )


class _ListSearch(TypedDict):
    """Campo List[Model] cujo modelo interno tem campos com configuração de busca."""

    inner_model: type[BaseModel]
    search_fields: list[ConfiguredField]


def _get_list_fields_with_nested_search(
    pydantic_model: type[BaseModel],
) -> dict[str, _ListSearch]:
    """Identifica campos List[Model] que têm configuração de busca em modelos internos.

    Args:
        pydantic_model: Modelo Pydantic a analisar.

    Returns:
        Dicionário do nome do campo para o modelo interno e os campos de busca dele.
    """
    list_fields_with_search: dict[str, _ListSearch] = {}

    for field_name, field_info in pydantic_model.model_fields.items():
        annotation = resolve_forward_refs(field_info.annotation, pydantic_model)
        is_list, inner_model = is_list_of_pydantic_model(annotation)

        if is_list and inner_model:
            # Coletar campos de busca dentro do modelo interno
            inner_search_fields = _collect_configured_fields(inner_model)

            # O valor que pode ser modelo com campo de busca fora da lista, como
            # o B de `list[A] | B`, não tem item onde gravar essa busca: os campos
            # de busca do campo seguem a busca aninhada da linha.
            if inner_search_fields and not any(
                map(_collect_configured_fields, models_outside_lists(annotation))
            ):
                list_fields_with_search[field_name] = {
                    "inner_model": inner_model,
                    "search_fields": inner_search_fields,
                }

    return list_fields_with_search


def _enrich_list_items_with_search(  # noqa: PLR0913, PLR0917 (laço por item e por campo)
    list_items: list[Any],
    inner_model: type[BaseModel],
    search_fields: list[ConfiguredField],
    text: str,
    config: LLMConfig,
    usage: Usage,
    save_trace: str | None = None,
) -> tuple[list[Any], list[Any] | None]:
    """Enriquece cada item de uma lista com buscas específicas.

    Args:
        list_items: Lista de dicionários (items extraídos pelo LLM).
        inner_model: Modelo Pydantic do item interno.
        search_fields: Lista de ConfiguredField.
        text: Texto original sendo processado.
        config: Configuração do LLM.
        usage: Uso da linha, em que cada chamada soma o seu assim que volta.
        save_trace: Modo de trace.

    Returns:
        Tupla (enriched_items, traces).
    """
    enriched_items = []
    traces = [] if bool(save_trace) else None

    for item_idx, item in enumerate(list_items or []):
        # A resposta do agente passa por model_dump, e cada item de List[Model]
        # chega como dicionário. Outro valor, como o None de list[Item | None],
        # não tem campos onde gravar a busca.
        if not isinstance(item, dict):
            enriched_items.append(item)
            continue
        item_dict = item.copy()

        item_traces = {} if bool(save_trace) else None

        # Construir contexto do item para a busca
        item_context = _build_item_context(item_dict, inner_model)

        # Para cada campo de busca no modelo interno
        for path, field_name, field_info, parent_model, _ in search_fields:
            extra = field_info.json_schema_extra
            field_config = _get_field_config(extra) if isinstance(extra, dict) else {}

            # Criar modelo temporário para a busca
            single_field_model = _query_model(
                f"ItemSearch_{item_idx}_{path.replace('.', '_')}",
                {field_name: _llm_field_spec(field_info, parent_model)},
            )

            # Construir prompt para busca do campo com contexto do item
            field_prompt = _build_field_prompt(
                f"Pesquise informações para: {item_context}",
                field_name,
                field_info.description,
                field_config,
            )

            # Criar config com overrides do campo
            effective_config = _with_field_overrides(config, field_config)

            # Chamar agente para buscar informações
            result = call_agent(
                text, single_field_model, field_prompt, effective_config, save_trace
            )

            # Atualizar o item com o resultado da busca
            search_result = result["data"].get(field_name)
            _set_nested_value(item_dict, path, search_result)

            _add_usage(usage, result.get("usage") or {})

            # Coletar trace
            if item_traces is not None and result.get("trace"):
                item_traces[path] = result["trace"]

        enriched_items.append(item_dict)

        if traces is not None and bool(item_traces):
            traces.append(item_traces)

    return enriched_items, traces


def _build_item_context(item_dict: dict[str, Any], inner_model: type[BaseModel]) -> str:
    """Constrói uma string de contexto para um item de lista.

    Usa os primeiros campos não-nulos do item para criar contexto.
    """
    context_parts = []

    for field_name in inner_model.model_fields:
        value = item_dict.get(field_name)
        if value is not None and not isinstance(value, (dict, list)):
            # Usar apenas valores simples (strings, números)
            context_parts.append(f"{field_name}: {value}")
            if len(context_parts) >= _MAX_CONTEXT_FIELDS:
                break

    return ", ".join(context_parts) if context_parts else "item"


def _set_nested_value(obj: dict[str, Any], path: str, value: object) -> None:
    """Define um valor em um caminho aninhado de um dicionário.

    Args:
        obj: Dicionário a modificar.
        path: Caminho no formato "a.b.c".
        value: Valor a definir.
    """
    parts = path.split(".")
    current = obj

    for part in parts[:-1]:
        if part not in current or not isinstance(current[part], dict):
            current[part] = {}
        current = current[part]

    current[parts[-1]] = value


def _recursion_limit(max_search_calls: int) -> int:
    """Passos do grafo que uma execução do agente pode dar.

    Cada busca custa 3 passos (modelo, middleware do teto, ferramenta), e a
    resposta final, outros 3. Um modelo que insiste em buscar depois do teto
    gasta 2 passos por insistência, e sem este limite chegaria ao do LangGraph,
    com milhares de chamadas ao modelo. A folga de 20 cobre umas oito
    insistências ou novas tentativas do structured output.
    """
    return 3 * max_search_calls + 20


def _raise_if_out_of_steps(error: Exception, max_search_calls: int) -> None:
    """Converte o estouro de ``_recursion_limit`` em falha definitiva da linha.

    O limite para o modelo que insiste em buscar, e uma nova execução do agente
    pagaria as buscas de novo.
    """
    from langgraph.errors import GraphRecursionError  # noqa: PLC0415

    if isinstance(error, GraphRecursionError):
        msg = (
            f"O agente de busca atingiu o limite de {_recursion_limit(max_search_calls)} passos "
            "sem responder: insistiu em buscar depois do teto de buscas ou em responder fora do "
            f"modelo Pydantic. Aumente max_search_calls (atual: {max_search_calls}), peça no "
            "prompt que ele responda com o que encontrou ou troque de modelo."
        )
        raise ProviderOutputError(msg) from error


# System prompt do agente que só busca, quando a resposta sai da chamada final.
_SEARCH_SCHEMA_PROMPT = (
    "Busque o que for preciso para responder ao pedido do usuário. Depois das "
    "buscas, a resposta vai preencher este esquema JSON:\n{schema}"
)


@dataclass(frozen=True)
class SearchAgent:
    """Agente de busca montado para um modelo Pydantic e uma SearchConfig.

    Com ``final_answer``, o agente só busca, e a resposta estruturada sai de
    uma chamada final a esse modelo (ver ``build_search_agent``).
    ``cache_marker`` diz como o prompt marca a parte fixa para o cache
    (``prompt_cache_marker``).
    """

    agent: Runnable[Any, Any]
    provider: SearchProvider
    tool_name: str
    final_answer: Runnable[Any, Any] | None = None
    cache_marker: CacheMarker | None = None


def build_search_agent(pydantic_model: type[BaseModel], config: LLMConfig) -> SearchAgent:
    """Monta o agente com a ferramenta de busca e o teto de buscas.

    O agente compilado pode ser compartilhado entre linhas e threads: o
    ToolCallLimitMiddleware conta as chamadas no estado de cada invocação, e
    não na instância.
    """
    # Resolvidos na chamada: o import do pacote fica leve e create_agent pode
    # ser trocado em langchain.agents.
    from langchain.agents import create_agent  # noqa: PLC0415
    from langchain.agents.middleware import ToolCallLimitMiddleware  # noqa: PLC0415
    from langchain.agents.structured_output import ProviderStrategy, ToolStrategy  # noqa: PLC0415

    search_config = _search_config(config)

    # Criar ferramenta de busca via factory (suporta Tavily, Exa, etc.)
    provider = get_provider(search_config.provider)
    search_tool = provider.create_tool(
        max_results=search_config.max_results,
        search_depth=search_config.search_depth,
    )

    # Sem teto, um modelo que insiste em buscar gasta créditos até o limite de
    # recursão do grafo. "continue" bloqueia as buscas excedentes e deixa o
    # modelo responder com o que já tem.
    middleware: list[Any] = [
        ToolCallLimitMiddleware(
            tool_name=search_tool.name,
            run_limit=search_config.max_search_calls,
            exit_behavior="continue",
        )
    ]
    # O ProviderStrategy usa a saída estruturada nativa, e a busca segue com
    # tool_choice livre. O ToolStrategy força a ferramenta da resposta
    # (tool_choice "any"), só quando forces_tool_choice permite, a mesma regra
    # da chamada direta, o que exclui o Claude. Sem nenhum dos dois, o agente
    # só busca, e a resposta sai da chamada final, com a ferramenta do esquema
    # sem forçar e o pedido de correção de call_langchain. O agente e a chamada
    # final usam o mesmo modelo.
    llm = chat_model(config)
    final_answer = None
    system_prompt = None
    if native_structured_output(pydantic_model, llm):
        response_format: Any = ProviderStrategy(pydantic_model)
        middleware.append(_native_output_correction(pydantic_model, config.max_retries))
        if settings := native_output_settings(pydantic_model, llm):
            middleware.append(_with_model_settings(settings))
    elif forces_tool_choice(llm):
        response_format = ToolStrategy(pydantic_model)
    else:
        response_format = None
        final_answer = build_structured_llm(pydantic_model, config, llm)
        # Sem o esquema na chamada, o agente não saberia o que buscar.
        system_prompt = _SEARCH_SCHEMA_PROMPT.format(
            schema=json.dumps(
                pydantic_model.model_json_schema(), ensure_ascii=False, separators=(",", ":")
            )
        )
    if cache_settings := history_cache_settings(llm):
        middleware.append(_with_model_settings(cache_settings))
    agent = create_agent(
        model=llm,
        tools=[search_tool],
        system_prompt=system_prompt,
        response_format=response_format,
        # A última da lista é a mais próxima do modelo: repete só a chamada.
        middleware=[*middleware, _model_call_retry(config)],
    )
    return SearchAgent(
        agent=agent,
        provider=provider,
        tool_name=search_tool.name,
        final_answer=final_answer,
        cache_marker=prompt_cache_marker(llm),
    )


def call_agent(  # noqa: PLR0913, PLR0917 (assinatura comum aos modos de busca, chamada pelo core)
    text: str,
    pydantic_model: type[BaseModel],
    user_prompt: str,
    config: LLMConfig,
    save_trace: str | None = None,
    search_agent: _BuildOnce[SearchAgent] | None = None,
) -> dict[str, Any]:
    """Processa texto usando agente LangChain com busca web.

    Args:
        text: Texto a ser processado (ex: nome do medicamento, país, etc.).
        pydantic_model: Modelo Pydantic para estruturar resposta.
        user_prompt: Template do prompt do usuário.
        config: Configuração do LLM incluindo SearchConfig.
        save_trace: Modo de trace ("full", "minimal") ou None para desabilitar.
        search_agent: Agente compartilhado pela execução. Se None, é montado
            nesta chamada, como nos modos por campo e por grupo, em que o
            modelo Pydantic de cada chamada é criado na hora.

    Returns:
        Dicionário com 'data' (dados extraídos), 'usage' (metadata incluindo
        search_credits e search_count) e 'trace' (se save_trace habilitado).
    """
    with building("do agente de busca"):
        if search_agent is not None:
            built = search_agent()
        else:
            built = build_search_agent(pydantic_model, config)
    provider, tool_name = built.provider, built.tool_name
    usage_total: Usage = {}
    # Com a chamada final, as mensagens do agente ficam para as tentativas
    # seguintes da linha: uma resposta final recusada volta ao modelo com o
    # pedido de correção, sem pagar as buscas de novo.
    searched: list[BaseMessage] = []
    correction: dict[str, str | None] = {"ai": None, "human": None}
    # Duração da execução do agente guardada em `searched`.
    search_duration = 0.0

    def _attempt() -> tuple[Any, list[BaseMessage]]:
        nonlocal search_duration
        if built.final_answer is None:
            result = _run_agent(built, user_prompt, text, config, usage_total)
            return result.get("structured_response"), result["messages"]
        if not searched:
            start_time = time.perf_counter()
            result = _run_agent(built, user_prompt, text, config, usage_total)
            searched.extend(_without_thinking(result["messages"]))
            search_duration = time.perf_counter() - start_time
        return _final_answer(built.final_answer, pydantic_model, searched, correction, usage_total)

    def _call() -> dict[str, Any]:
        # A duração é a da tentativa, mais a da execução do agente que ela
        # reaproveita de uma tentativa anterior.
        start_time = time.perf_counter() - search_duration
        structured, messages = _attempt()
        duration = time.perf_counter() - start_time

        if structured is None:
            msg = "Agente não retornou resposta estruturada"
            raise ValueError(msg)

        data = dump_response(structured) if hasattr(structured, "model_dump") else structured

        response = {"data": data, "usage": {**usage_total, "search_provider": provider.name}}

        # Extrair trace se habilitado
        if bool(save_trace):
            response["trace"] = _extract_trace(
                {"messages": messages}, config.model, duration, save_trace, provider, tool_name
            )

        return response

    def _on_failure(error: Exception, attempts: int) -> None:
        _set_failed_usage(error, usage_total, attempts=attempts)

    return _retry_agent(_call, config, usage_total, _on_failure)


def _retry_agent(
    call: Callable[[], dict[str, Any]],
    config: LLMConfig,
    usage_total: Usage,
    on_failure: Callable[[Exception, int], None],
) -> dict[str, Any]:
    """O ``retry_with_backoff`` de uma linha do agente, com as tentativas de ``_model_call_retry``.

    A falha da chamada ao modelo que já esgotou as tentativas dela sai sem
    nova execução do agente, e as novas tentativas das chamadas entram nas da
    linha, no sucesso e na falha.
    """
    retries = _ModelCallRetries()
    token = _model_call_retries.set(retries)
    row_attempts = 1

    def record_failure(error: Exception, attempts: int) -> None:
        nonlocal row_attempts
        row_attempts = attempts
        on_failure(error, attempts)

    try:
        response = retry_with_backoff(
            call, config.max_retries, config.base_delay, config.max_delay, on_failure=record_failure
        )
    except _ModelCallError as failed:
        failure = failed
    else:
        response["_retry_info"]["retries"] += retries.count
        return response
    finally:
        _model_call_retries.reset(token)
    # Levantado fora do except, o erro da chamada não ganha o embrulho como contexto.
    attempts = row_attempts + retries.count + failure.attempts - 1
    _set_failed_usage(failure.error, usage_total, attempts=attempts)
    raise failure.error


def _run_agent(
    built: SearchAgent, user_prompt: str, text: str, config: LLMConfig, usage_total: Usage
) -> dict[str, Any]:
    """Uma execução do agente com o prompt da linha; o uso dela entra em ``usage_total``."""
    search_config = _search_config(config)
    provider, tool_name = built.provider, built.tool_name
    prompt = prompt_content(user_prompt, text, cache=built.cache_marker)
    capture = _AgentUsageCapture(tool_name)
    try:
        result = built.agent.invoke(
            {"messages": [{"role": "user", "content": prompt}]},
            config={
                "recursion_limit": _recursion_limit(search_config.max_search_calls),
                "callbacks": [capture],
            },
        )
    except Exception as error:
        # O agente não devolve as mensagens já cobradas quando uma ferramenta
        # ou o modelo levanta. O callback recebeu as chamadas concluídas.
        _add_usage(usage_total, capture.usage)
        if capture.search_count:
            usage_total["search_count"] = usage_total.get("search_count", 0) + capture.search_count
            search_credits = provider.calculate_credits(
                search_count=capture.search_count,
                search_depth=search_config.search_depth,
                max_results=search_config.max_results,
            )
            usage_total["search_credits"] = usage_total.get("search_credits", 0) + search_credits
        _raise_if_out_of_steps(error, search_config.max_search_calls)
        raise
    # A tentativa consumiu tokens e créditos mesmo sem resposta estruturada.
    _add_usage(usage_total, _extract_usage(result, provider, search_config, tool_name))
    return result


# Pedido da chamada final, depois das buscas do agente. A mensagem de sistema
# de build_structured_llm nomeia a ferramenta da resposta.
_FINAL_ANSWER_REQUEST = (
    "Com base no pedido original e nos resultados das buscas acima, registre a resposta completa."
)
# Blocos de raciocínio do Claude numa mensagem do modelo: os da Messages API e
# o `reasoning_content` do ChatBedrockConverse, além do `reasoning` do formato
# padrão do langchain-core.
_THINKING_BLOCKS = frozenset({"thinking", "redacted_thinking", "reasoning_content", "reasoning"})
# Resposta do modelo que fecha as buscas quando a do agente sai vazia.
_SEARCHES_DONE = "Buscas concluídas."


def _final_answer(
    model: Runnable[Any, Any],
    pydantic_model: type[BaseModel],
    searched: list[BaseMessage],
    correction: dict[str, str | None],
    usage_total: Usage,
) -> tuple[BaseModel, list[BaseMessage]]:
    """A resposta estruturada da chamada final e as mensagens da linha, para o trace.

    ``searched`` é o histórico do agente já sem os blocos de raciocínio (ver
    ``_without_thinking``).
    """
    from langchain_core.messages import convert_to_messages  # noqa: PLC0415

    sent = convert_to_messages(_messages(_FINAL_ANSWER_REQUEST, correction, searched))
    parsed, raw_message = structured_attempt(model, pydantic_model, sent, correction, usage_total)
    return parsed, [*sent, raw_message]


def _without_thinking(messages: list[BaseMessage]) -> list[BaseMessage]:
    """As mensagens sem os blocos de raciocínio; a do modelo que fica vazia sai.

    A assinatura de cada bloco registra as ferramentas da chamada que o
    produziu, e a chamada final leva a ferramenta do esquema no lugar da de
    busca. Os modelos com raciocínio preservado recusam o bloco reenviado com
    outro conjunto de ferramentas, e tirá-los do começo do histórico é
    permitido. Se a última mensagem que fica é um resultado de busca, uma resposta do
    modelo só com texto fecha o laço de ferramentas: com o resultado e o pedido
    final na mesma mensagem do usuário, a API exigiria o bloco de raciocínio na
    chamada de ferramenta anterior.
    """
    from langchain_core.messages import AIMessage  # noqa: PLC0415

    kept: list[BaseMessage] = []
    for message in messages:
        if not isinstance(message, AIMessage):
            kept.append(message)
            continue
        content = message.content
        if isinstance(content, list):
            content = [
                block
                for block in content
                if not (isinstance(block, dict) and block.get("type") in _THINKING_BLOCKS)
            ]
        if content or message.tool_calls:
            kept.append(message.model_copy(update={"content": content}))
    if kept[-1].type == "tool":
        kept.append(AIMessage(content=_SEARCHES_DONE))
    return kept


# Prefixo do id dos pedidos de correção da saída nativa no estado do agente.
_CORRECTION_ID = "dataframeit-correcao-"


@dataclass
class _ModelCallRetries:
    """As novas tentativas das chamadas ao modelo numa linha do agente."""

    count: int = 0


# O agente compilado é compartilhado entre linhas e threads; a contagem é a da
# chamada de call_agent em curso.
_model_call_retries: ContextVar[_ModelCallRetries | None] = ContextVar(
    "_model_call_retries", default=None
)


class _ModelCallError(ProviderAbortError):
    """Falha de uma chamada ao modelo do agente que já passou pelas tentativas.

    Atravessa o laço de call_agent sem nova tentativa, como toda
    ProviderAbortError, e call_agent levanta no lugar dela o erro da chamada.
    """

    def __init__(self, error: Exception, attempts: int) -> None:
        super().__init__()
        self.error = error
        self.attempts = attempts


def _model_call_retry(config: LLMConfig) -> AgentMiddleware[Any, Any]:
    """Middleware que aplica o ``max_retries`` a cada chamada ao modelo do agente.

    O SDK faz uma chamada por tentativa (``_sdk_single_attempt``), e repetir a
    execução inteira do agente pagaria as buscas de novo: a nova tentativa
    repete só a chamada que falhou, com a espera de ``retry_with_backoff``. A
    resposta fora do schema não é falha da chamada e sai sem nova tentativa,
    para a correção de ``_native_output_correction``.
    """
    from langchain.agents.middleware import ModelResponse, wrap_model_call  # noqa: PLC0415
    from langchain.agents.structured_output import (  # noqa: PLC0415
        StructuredOutputValidationError,
    )

    @wrap_model_call
    def tentar(
        request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], ModelResponse[Any]]
    ) -> ModelResponse[Any]:
        retries = _model_call_retries.get()
        if retries is None:
            # Fora de call_agent, sem o laço da linha, a chamada vai direto.
            return handler(request)
        attempts = 0

        def call() -> dict[str, Any]:
            nonlocal attempts
            attempts += 1
            try:
                return {"response": handler(request)}
            except StructuredOutputValidationError as error:
                return {"output_error": error}

        try:
            result = retry_with_backoff(
                call, config.max_retries, config.base_delay, config.max_delay
            )
        except ProviderAbortError:
            raise
        except Exception as error:
            raise _ModelCallError(error, attempts) from error
        retries.count += result["_retry_info"]["retries"]
        if "output_error" in result:
            raise result["output_error"]
        return result["response"]

    return tentar


def _with_model_settings(settings: dict[str, Any]) -> AgentMiddleware[Any, Any]:
    """Middleware que manda ``settings`` em toda chamada ao modelo.

    O agente liga ao modelo os ``model_settings`` da chamada depois do
    ``response_format`` do ProviderStrategy, e eles vencem: assim o
    ChatBedrockConverse recebe o ``outputConfig`` de ``native_output_settings``
    no lugar do que ele montaria do ``response_format``.
    """
    from langchain.agents.middleware import ModelResponse, wrap_model_call  # noqa: PLC0415

    @wrap_model_call
    def configurar(
        request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], ModelResponse[Any]]
    ) -> ModelResponse[Any]:
        return handler(request.override(model_settings={**request.model_settings, **settings}))

    return configurar


def _native_output_correction(
    pydantic_model: type[BaseModel], attempts: int
) -> AgentMiddleware[Any, Any]:
    """Middleware que devolve ao modelo a resposta nativa recusada, com o pedido de correção.

    O ToolStrategy devolve o erro de validação ao modelo dentro da mesma
    execução; o ProviderStrategy levanta StructuredOutputValidationError. Aqui a
    correção acontece dentro da execução, com os resultados das buscas no
    contexto, e a resposta recusada e o pedido entram no estado do agente, de
    onde saem o uso e o trace. As recusas se contam pelos pedidos de correção já
    no estado, porque o modelo pode buscar de novo entre uma e outra. Depois de
    ``attempts`` respostas recusadas na linha, o erro é definitivo: tentar a
    linha de novo do zero pagaria as buscas outra vez. A mensagem leva o caminho
    e a regra de cada erro, sem o valor recusado.
    """
    from langchain.agents.middleware import ModelResponse, wrap_model_call  # noqa: PLC0415
    from langchain.agents.structured_output import (  # noqa: PLC0415
        StructuredOutputValidationError,
    )
    from langchain_core.messages import HumanMessage  # noqa: PLC0415

    @wrap_model_call
    def corrigir(
        request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], ModelResponse[Any]]
    ) -> ModelResponse[Any]:
        added: list[AnyMessage] = []
        rejections = sum(str(message.id).startswith(_CORRECTION_ID) for message in request.messages)
        while True:
            try:
                response = handler(request.override(messages=[*request.messages, *added]))
            except StructuredOutputValidationError as error:
                rejections += 1
                correction, message = _rejected_output(pydantic_model, error.source, None)
                if rejections >= attempts:
                    raise ProviderOutputError(message) from error
                request_id = f"{_CORRECTION_ID}{uuid4().hex}"
                added += [error.ai_message, HumanMessage(content=correction, id=request_id)]
            else:
                return ModelResponse(
                    result=[*added, *response.result],
                    structured_response=response.structured_response,
                )

    return corrigir


def _run_nested_searches(
    text: str,
    nested_fields: list[ConfiguredField],
    config: LLMConfig,
    usage: Usage,
    save_trace: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Executa buscas para campos configurados em modelos aninhados.

    Args:
        text: Texto a ser processado.
        nested_fields: Lista de ConfiguredField.
        config: Configuração do LLM.
        usage: Uso da linha, em que cada chamada soma o seu assim que volta.
        save_trace: Modo de trace.

    Returns:
        Tupla (search_context: dict, traces: dict).
        search_context mapeia path -> resultado da busca.
    """
    search_context = {}
    traces = {} if bool(save_trace) else None

    for path, field_name, field_info, parent_model, _ in nested_fields:
        # Extrair configurações do campo
        extra = field_info.json_schema_extra
        field_config = _get_field_config(extra) if isinstance(extra, dict) else {}

        # Criar modelo temporário para a busca
        single_field_model = _query_model(
            f"NestedSearch_{path.replace('.', '_')}",
            {field_name: _llm_field_spec(field_info, parent_model)},
        )

        # Construir prompt para busca do campo aninhado
        field_prompt = _build_field_prompt(
            f"Pesquise informações para preencher o campo '{path}'",
            field_name,
            field_info.description,
            field_config,
        )

        # Criar config com overrides do campo (se houver)
        effective_config = _with_field_overrides(config, field_config)

        # Chamar agente para buscar informações
        result = call_agent(text, single_field_model, field_prompt, effective_config, save_trace)

        # Armazenar contexto de busca
        search_context[path] = result["data"].get(field_name)

        _add_usage(usage, result.get("usage") or {})

        # Coletar trace
        if traces is not None and result.get("trace"):
            traces[path] = result["trace"]

    return search_context, traces


@dataclass(frozen=True)
class _Unit:
    """Uma chamada ao agente na extração: um grupo de search_groups ou um campo fora de grupo.

    `key` é o nome do grupo ou do campo, e vira a chave do trace da chamada.
    """

    key: str
    fields: tuple[str, ...]
    group: SearchGroupConfig | None


@dataclass
class _Row:
    """O que a extração de uma linha acumula entre as chamadas ao agente."""

    text: str
    only_fields: set[str] | None
    known: dict[str, Any]
    traces: dict[str, Any] | None
    data: dict[str, Any] = field(default_factory=dict)
    usage: Usage = field(default_factory=_empty_usage)
    nested_context: dict[str, Any] = field(default_factory=dict)
    # Os campos que o model_dump do modelo da chamada tirou da resposta.
    dropped: set[str] = field(default_factory=set)
    # Os campos anulados por condição falsa, antes ou depois da chamada.
    skipped: set[str] = field(default_factory=set)
    # O que as condições leem: o valor de `data` com os validadores do modelo,
    # que é o que a execução grava e a retomada relê (_update_view).
    view: dict[str, Any] = field(default_factory=dict)

    def wants(self, field_name: str) -> bool:
        return self.only_fields is None or field_name in self.only_fields

    def add_trace(self, key: str, trace: object) -> None:
        # traces é None quando save_trace está desligado, e aí nenhuma
        # chamada devolve trace.
        if self.traces is not None and trace:
            self.traces[key] = trace

    def add_result(self, result: dict[str, Any], key: str) -> None:
        _add_usage(self.usage, result.get("usage") or {})
        self.add_trace(key, result.get("trace"))


def _nested_context_note(nested_context: dict[str, Any], field_names: list[str]) -> str:
    """Resultado das buscas aninhadas dos campos pedidos, para o fim do prompt."""
    lines = [
        f"- {path}: {value}"
        for path, value in nested_context.items()
        if path.split(".")[0] in field_names
    ]
    if not lines:
        return ""
    return "\n\nContexto de buscas realizadas para campos aninhados:\n" + "\n".join(lines)


@dataclass(frozen=True)
class _FieldExtractor:
    """Extração com busca por campo ou por grupo, montada uma vez por execução.

    O que depende só do modelo e da config (ordem de execução, unidades,
    campos aninhados com busca) é calculado na montagem. O estado de cada
    linha fica em _Row, e a instância pode ser compartilhada entre threads.
    """

    pydantic_model: type[BaseModel]
    user_prompt: str
    config: LLMConfig
    save_trace: str | None
    field_configs: dict[str, FieldConfig]
    execution_order: list[str]
    dependencies: dict[str, list[str]]
    units: tuple[_Unit, ...]
    list_fields: dict[str, _ListSearch]
    nested_fields: tuple[ConfiguredField, ...]
    excluded_fields: frozenset[str]
    omitted_fields: frozenset[str]
    # Os campos que alguma condição lê, os únicos que ela lê validados (_update_view).
    condition_inputs: frozenset[str]

    def __call__(
        self, text: str, only_fields: set[str] | None = None, known: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        row = _Row(text, only_fields, known or {}, traces={} if bool(self.save_trace) else None)
        try:
            self._search_nested_fields(row)
            for unit in self.units:
                self._run_unit(row, unit)
            data = self._validated_data(row)
            self._check_skipped(row, data)
        except Exception as error:
            # A linha falhou, mas as chamadas já feitas foram cobradas; o core
            # soma esse uso ao resumo.
            failed = _take_failed_usage(error)
            if failed is not None:
                _add_usage(row.usage, failed.usage)
            _set_failed_usage(error, row.usage, failed.attempts if failed is not None else None)
            raise
        response = {
            "data": data,
            "usage": {**row.usage, "search_provider": _search_config(self.config).provider},
        }
        if bool(self.save_trace):
            response["traces"] = row.traces
        return response

    def _validate_row(self, row: _Row) -> tuple[dict[str, Any], dict[str, Any]]:
        """Os valores da linha montada até aqui e o model_dump dela validada pelo modelo do usuário.

        Cada chamada valida a resposta só pelo campo, e os validadores do
        modelo (`field_validator`, `model_validator`) rodam aqui, sobre a linha,
        como nos outros modos e na retomada. Fica fora da validação o campo sem
        resposta: o pulado pela condição, o ainda não extraído e o None de um
        campo não pedido, que veio de `known`, como o pulado na retomada, e o
        que o dump da chamada tirou ou tira (exclude, exclude_if), como o
        obrigatório fora do dump na retomada (`_skipping_model`). Levanta o
        erro da validação ou a exceção do validador ou do serializador.
        """
        skipped = frozenset(
            row.skipped
            | (self.pydantic_model.model_fields.keys() - row.data.keys())
            | {name for name, value in row.data.items() if value is None and not row.wants(name)}
        )
        hidden = frozenset(row.dropped | self.excluded_fields) - skipped
        values = {
            name: row.data[name]
            for name in self.pydantic_model.model_fields
            if name not in skipped and name not in hidden
        }
        dumped = dump_response(
            _skipping_model(self.pydantic_model, skipped, hidden).model_validate(
                values, strict=False, by_alias=False, by_name=True
            )
        )
        return values, dumped

    def _validated_data(self, row: _Row) -> dict[str, Any]:
        """A resposta da linha montada, validada pelo modelo do usuário, na ordem do modelo.

        O campo fora da validação (`_validate_row`) fica com o valor que tinha,
        e o validado que o dump da linha tira, como pelo exclude_if do valor
        validado, sai da resposta. A linha recusada levanta
        ProviderOutputError, com o caminho e a regra de cada erro, ou com a
        exceção que o validador levantou; o ProviderAbortError do dump segue
        como veio.
        """
        try:
            values, dumped = self._validate_row(row)
        except ValidationError as error:
            msg = f"Linha recusada pelo modelo: {validation_error_summary(error)}"
            raise ProviderOutputError(msg) from error
        except ProviderAbortError:
            # O dump que cai com a resposta deste modelo cai em toda linha
            # (`dump_response`), e a execução para, como nos outros modos.
            raise
        except Exception as error:
            msg = f"Linha recusada pelo modelo: {error_text(error)}"
            raise ProviderOutputError(msg) from error
        # Como o model_dump dos outros modos, a resposta deixa de fora o campo
        # que o dump tira, e a execução não o grava. O dump do modelo de cada
        # chamada, que copia o exclude e o exclude_if do campo, tira o campo
        # respondido (row.dropped); omitted_fields traz o que o
        # @model_serializer tira e o campo com exclude=True, também quando ele
        # não foi à chamada, como o de `known` ou o pulado pela condição.
        return {
            name: dumped[name] if name in values else row.data.get(name)
            for name in self.pydantic_model.model_fields
            if (name not in values or name in dumped)
            and name not in self.omitted_fields
            and name not in row.dropped
        }

    def _check_skipped(self, row: _Row, data: dict[str, Any]) -> None:
        """Recusa a linha em que a condição de um campo pulado é verdadeira com a linha completa.

        A condição avaliada durante a extração lê a linha montada até ali. A
        que depende de um campo extraído depois dela, direto (a callable sem
        depends_on) ou por um model_validator que muda o campo lido conforme
        ele, pode pular o campo que a linha completa pede, e a retomada, que
        relê a linha gravada, discordaria da execução. Levanta ProviderOutputError.
        """
        for name in self.execution_order:
            if name in row.skipped and evaluate_condition(
                self.field_configs[name].get("condition"), data, name
            ):
                msg = (
                    f"Linha recusada pelo modelo: o campo '{name}' foi pulado pela condição, "
                    "que é verdadeira com a linha completa: ela leu a linha antes da "
                    "extração de um campo de que depende, por ela ou por um model_validator. "
                    f"Declare esse campo em depends_on de '{name}'."
                )
                raise ProviderOutputError(msg)

    def _search_nested_fields(self, row: _Row) -> None:
        """Busca os campos aninhados com configuração própria antes das unidades.

        Campo dentro de List[Model] fica de fora: ele só existe depois que a
        lista é extraída, e é buscado item a item em _enrich_items.
        """
        nested_fields = [path for path in self.nested_fields if row.wants(path[0].split(".")[0])]
        if not nested_fields:
            return
        context, traces = _run_nested_searches(
            row.text, nested_fields, self.config, row.usage, self.save_trace
        )
        row.nested_context = context
        for path, trace in (traces or {}).items():
            row.add_trace(path, trace)

    def _run_unit(self, row: _Row, unit: _Unit) -> None:
        requested = [name for name in unit.fields if row.wants(name)]
        for name in unit.fields:
            if name not in requested:
                row.data[name] = row.view[name] = row.known.get(name)

        active, post_call = self._active_fields(row, requested)
        if not active:
            return

        if unit.group is None:
            model, prompt, config = self._field_request(unit.key)
        else:
            model, prompt, config = self._group_request(unit.key, unit.group, active)
        prompt += _nested_context_note(row.nested_context, active)

        result = call_agent(row.text, model, prompt, config, self.save_trace)
        row.add_result(result, unit.key)
        for name in active:
            row.data[name] = result["data"].get(name)
            if name not in result["data"]:
                row.dropped.add(name)
        self._update_view(row, active)
        self._settle_answers(row, active, post_call)

    def _settle_answers(self, row: _Row, active: list[str], post_call: list[str]) -> None:
        """Avalia as condições de `post_call` e enriquece as listas da resposta.

        Em ordem de dependência, para que a condição avaliada depois da
        resposta leia a lista já enriquecida e o campo anulado aqui, como a
        linha completa; o campo anulado não é enriquecido.
        """
        for name in self.execution_order:
            if name not in active:
                continue
            if name in post_call and should_skip_field(name, self.field_configs[name], row.view):
                row.data[name] = row.view[name] = None
                row.skipped.add(name)
            elif self._enrich_items(row, name):
                self._update_view(row, [name])

    def _update_view(self, row: _Row, names: list[str]) -> None:
        """Atualiza o que as condições leem, depois que os campos `names` entraram em row.data.

        Os campos que alguma condição lê entram, todos, com o valor da linha
        montada até aqui validada pelo modelo do usuário (`_validate_row`),
        que é o que a execução grava e a retomada relê: a resposta nova pode
        mudar, por um model_validator, o valor de um campo já lido. Se a linha
        parcial não passa no modelo, a condição lê a resposta como veio; o
        campo que o dump tira, ela lê como None, como a retomada.
        """
        for name in names:
            row.view[name] = None if name in row.dropped else row.data[name]
        inputs = [
            name
            for name in self.condition_inputs
            if name in row.data and name not in row.dropped and name not in row.skipped
        ]
        if not inputs:
            return
        try:
            _, dumped = self._validate_row(row)
        except ProviderAbortError:
            # O dump que cai aqui cai em toda linha: a execução para antes das
            # chamadas que faltam nesta (`_validated_data`).
            raise
        except Exception:  # noqa: BLE001 (o validador e o serializador são do usuário)
            return
        for name in inputs:
            row.view[name] = dumped.get(name)

    def _active_fields(self, row: _Row, requested: list[str]) -> tuple[list[str], list[str]]:
        """Campos pedidos ao agente e, entre eles, os de condição avaliada depois da resposta.

        A condição que depende só de campos de outras unidades já pode ser
        avaliada, e o campo pulado nem vai ao agente. A que depende de outro
        campo da mesma chamada só pode ser avaliada com a resposta.
        """
        active, post_call = [], set()
        for name in requested:
            if any(dep.split(".")[0] in requested for dep in self.dependencies[name]):
                active.append(name)
                post_call.add(name)
            elif should_skip_field(name, self.field_configs[name], row.view):
                row.data[name] = row.view[name] = None
                row.skipped.add(name)
            else:
                active.append(name)
        return active, [name for name in self.execution_order if name in post_call]

    def _field_request(self, field_name: str) -> tuple[type[BaseModel], str, LLMConfig]:
        field_info = self.pydantic_model.model_fields[field_name]
        field_config = self.field_configs[field_name]
        model = _field_model(self.pydantic_model, field_name)
        prompt = _build_field_prompt(
            self.user_prompt, field_name, field_info.description, field_config
        )
        return model, prompt, _with_field_overrides(self.config, field_config)

    def _group_request(
        self, group_name: str, group: SearchGroupConfig, active: list[str]
    ) -> tuple[type[BaseModel], str, LLMConfig]:
        # O modelo e o prompt do grupo seguem a ordem de search_groups; a ordem
        # de dependência só importa para as condições avaliadas depois da resposta.
        model = _query_model(
            f"{self.pydantic_model.__name__}_group_{group_name}",
            {
                name: _llm_field_spec(self.pydantic_model.model_fields[name], self.pydantic_model)
                for name in active
            },
        )
        if bool(group.prompt):
            # {query} é sinônimo de {texto} no prompt de grupo
            prompt = _with_text_placeholder(group.prompt.replace("{query}", "{texto}"))
        else:
            prompt = f"{self.user_prompt}\n\nResponda os campos: {', '.join(active)}"
        config = _with_search_overrides(
            self.config, group.search_depth, group.max_results, group.max_search_calls
        )
        return model, prompt, config

    def _enrich_items(self, row: _Row, field_name: str) -> bool:
        """Busca, item a item, os campos configurados de um List[Model] já extraído.

        O valor que não é lista, como o texto de `Union[list[Item], str]`, não
        tem item onde gravar a busca e fica como o agente o devolveu. Devolve
        se a lista foi enriquecida.
        """
        spec = self.list_fields.get(field_name)
        items = row.data[field_name]
        if spec is None or not isinstance(items, list) or not items:
            return False
        enriched, traces = _enrich_list_items_with_search(
            items,
            spec["inner_model"],
            spec["search_fields"],
            row.text,
            self.config,
            row.usage,
            self.save_trace,
        )
        row.data[field_name] = enriched
        row.add_trace(f"{field_name}_items", traces)
        return True


def field_extractor(
    pydantic_model: type[BaseModel],
    user_prompt: str,
    config: LLMConfig,
    save_trace: str | None = None,
) -> _FieldExtractor:
    """Monta a extração com busca dos modos por campo e por grupo.

    Cada grupo de `search_groups` vira uma chamada ao agente com os campos do
    grupo, e cada campo fora de grupo, uma chamada só dele. Sem grupos, é o
    modo por campo. As chamadas seguem a ordem exigida pelas dependências de
    `condition`, e entre unidades independentes, a ordem do modelo. Campo com
    condição falsa fica None e não é pedido ao agente; se a condição depende
    de outro campo da mesma chamada, ele é anulado depois da resposta.

    Campos de modelos aninhados com configuração de busca própria são buscados
    antes, e o resultado entra no prompt da chamada que extrai o campo de
    primeiro nível. Os de um List[Model] são buscados item a item depois que
    a lista é extraída.

    A extração devolvida recebe `(text, only_fields=None, known=None)`.
    `only_fields` são os campos de primeiro nível a extrair (reprocess_columns);
    os demais voltam com o valor de `known`, que também alimenta as condições.
    Ela devolve 'data' (os campos que o model_dump do modelo traz, na ordem
    do modelo), 'usage' (soma das chamadas, com 'search_provider') e, com
    save_trace, 'traces', um por grupo, campo, caminho aninhado e lista
    enriquecida ('{campo}_items'). O campo pulado pela condição vem None,
    mesmo quando o exclude_if dele tiraria o None do dump.

    Raises:
        ValueError: Se há dependências inválidas ou circulares, inclusive entre
            um grupo e campos de fora dele.
    """
    field_configs = _model_field_configs(pydantic_model)
    execution_order, dependencies = get_field_execution_order(pydantic_model, field_configs)
    groups = _search_config(config).groups or {}
    units, _, unit_dependencies = get_group_execution_units(pydantic_model, groups, dependencies)

    ordered_units = []
    for key in topological_sort(unit_dependencies):
        _, name, group = units[int(key)]
        fields = tuple(group.fields) if group is not None else (name,)
        ordered_units.append(_Unit(key=name, fields=fields, group=group))

    list_fields = _get_list_fields_with_nested_search(pydantic_model)
    excluded_fields = _excluded_fields(pydantic_model)
    nested_fields = tuple(
        configured
        for configured in _collect_configured_fields(pydantic_model)
        if "." in configured[0] and configured[0].split(".")[0] not in list_fields
    )

    return _FieldExtractor(
        pydantic_model=pydantic_model,
        user_prompt=user_prompt,
        config=config,
        save_trace=save_trace,
        field_configs=field_configs,
        execution_order=execution_order,
        dependencies=dependencies,
        units=tuple(ordered_units),
        list_fields=list_fields,
        nested_fields=nested_fields,
        excluded_fields=excluded_fields,
        omitted_fields=excluded_fields
        | _dropped_by_model_serializer(pydantic_model, excluded_fields),
        condition_inputs=frozenset(
            path.split(".")[0] for paths in dependencies.values() for path in paths
        ),
    )


# Início do texto que o ToolCallLimitMiddleware grava na ToolMessage de uma
# chamada bloqueada ("Tool call limit exceeded. Do not call 'x' again.").
_TOOL_LIMIT_MESSAGE_PREFIX = "Tool call limit exceeded"


def _blocked_tool_call_ids(messages: list[Any]) -> set[str]:
    """Ids das chamadas de ferramenta que o teto de buscas bloqueou."""
    return {
        msg.tool_call_id
        for msg in messages
        if getattr(msg, "type", None) == "tool"
        and getattr(msg, "status", None) == "error"
        and str(getattr(msg, "content", "")).startswith(_TOOL_LIMIT_MESSAGE_PREFIX)
    }


def _extract_usage(  # noqa: C901 (o diagnóstico em DEBUG descreve cada mensagem)
    agent_result: dict[str, Any],
    provider: SearchProvider,
    search_config: SearchConfig,
    search_tool_name: str,
) -> Usage:
    """Extrai métricas de uso do resultado do agente.

    Args:
        agent_result: Resultado retornado pelo agent.invoke().
        provider: Instância do SearchProvider usado.
        search_config: Configuração de busca (SearchConfig).
        search_tool_name: Nome da ferramenta de busca passada ao agente.

    Returns:
        Dicionário com tokens e créditos de busca.
    """
    usage = _empty_usage()
    usage["search_provider"] = provider.name

    # Extrair token usage das mensagens
    messages = agent_result.get("messages", [])

    # Diagnóstico: logar detalhes de cada mensagem (ativado com logging.DEBUG)
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("[token_tracking] Total messages in agent result: %s", len(messages))
        for i, msg in enumerate(messages):
            msg_type = getattr(msg, "type", type(msg).__name__)
            has_metadata = hasattr(msg, "usage_metadata") and msg.usage_metadata is not None
            has_tool_calls = hasattr(msg, "tool_calls") and msg.tool_calls

            metadata_info = ""
            if has_metadata:
                parsed = _parse_usage_metadata(msg.usage_metadata)
                metadata_info = f"in={parsed['input_tokens']}, out={parsed['output_tokens']}"

            tool_info = ""
            if has_tool_calls:
                tool_names = []
                for tc in msg.tool_calls:
                    name = tc.get("name", "") if isinstance(tc, dict) else getattr(tc, "name", "")
                    tool_names.append(name)
                tool_info = f", tools={tool_names}"

            logger.debug(
                "[token_tracking]   [%s] %s: has_usage_metadata=%s%s%s",
                i,
                msg_type,
                has_metadata,
                f", {metadata_info}" if metadata_info else "",
                tool_info,
            )

    # Reasoning tokens (GPT-5, o-series, Claude thinking) já estão
    # contabilizados em output_tokens — output_token_details.reasoning é
    # apenas um breakdown.
    for msg in messages:
        if hasattr(msg, "usage_metadata") and msg.usage_metadata:
            parsed = _parse_usage_metadata(msg.usage_metadata)
            usage["input_tokens"] += parsed["input_tokens"]
            usage["cached_input_tokens"] += parsed["cached_input_tokens"]
            usage["output_tokens"] += parsed["output_tokens"]
            usage["total_tokens"] += parsed["total_tokens"]
            usage["reasoning_tokens"] += parsed["reasoning_tokens"]

    # Só a ferramenta de busca conta. O agente também recebe a ferramenta de
    # structured output do ToolStrategy, cujo nome é o do modelo Pydantic
    # (ex.: `NestedSearch_*`, `ResearchResult`), e por isso casar substring
    # como "search" inflaria search_count e search_credits.
    # Chamada bloqueada pelo teto de buscas não executa nem é cobrada.
    blocked = _blocked_tool_call_ids(messages)
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_name = tc.get("name", "") if isinstance(tc, dict) else getattr(tc, "name", "")
                tool_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                if tool_name == search_tool_name and tool_id not in blocked:
                    usage["search_count"] += 1

    # Calcular créditos usando método do provider
    usage["search_credits"] = provider.calculate_credits(
        search_count=usage["search_count"],
        search_depth=search_config.search_depth,
        max_results=search_config.max_results,
    )

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("[token_tracking] Final usage: %s", usage)

    return usage


def _extract_trace(  # noqa: PLR0913, PLR0917 (os dados do trace vêm de fontes distintas)
    agent_result: dict[str, Any],
    model: str | None,
    duration: float,
    mode: str,
    provider: SearchProvider | None = None,
    search_tool_name: str | None = None,
) -> dict[str, Any]:
    """Extrai trace do resultado do agente LangChain.

    Args:
        agent_result: Resultado de agent.invoke().
        model: Nome do modelo usado.
        duration: Tempo de execução em segundos.
        mode: "full" ou "minimal".
        provider: Instância do SearchProvider usado (opcional).
        search_tool_name: Nome da ferramenta de busca; só as chamadas dela
            executadas entram em search_queries.

    Returns:
        Dicionário com trace estruturado. total_tool_calls conta todas as
        chamadas de ferramenta, inclusive a de structured output quando a
        resposta vem por ferramenta (ToolStrategy ou chamada final).
    """
    messages = agent_result.get("messages", [])
    blocked = _blocked_tool_call_ids(messages)
    trace = {
        "messages": [],
        "search_queries": [],
        "total_tool_calls": 0,
        "duration_seconds": round(duration, 3),
        "model": model,
        "search_provider": provider.name if provider else None,
    }

    for msg in messages:
        msg_data = {"type": msg.type}

        # Content - omite para tool messages em modo minimal
        if msg.type == "tool" and mode == "minimal":
            msg_data["content"] = "[omitted]"
        elif msg.type == "human" and isinstance(msg.content, list):
            # O prompt vai em blocos para o cache da Anthropic; o trace guarda o
            # texto que o modelo leu, sem os marcadores.
            msg_data["content"] = "".join(
                block if isinstance(block, str) else block.get("text", "") for block in msg.content
            )
        else:
            msg_data["content"] = msg.content

        # Tool calls (AIMessage)
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            msg_data["tool_calls"] = []
            for tc in msg.tool_calls:
                msg_data["tool_calls"].append(
                    {
                        "name": tc.get("name", ""),
                        "args": tc.get("args", {}),
                        "id": tc.get("id", ""),
                        "type": tc.get("type", "tool_call"),
                    }
                )
                trace["total_tool_calls"] += 1
                if tc.get("name") == search_tool_name and tc.get("id") not in blocked:
                    query = tc.get("args", {}).get("query", "")
                    if query:
                        trace["search_queries"].append(query)

        # Tool call reference (ToolMessage)
        if hasattr(msg, "tool_call_id") and msg.tool_call_id:
            msg_data["tool_call_id"] = msg.tool_call_id

        trace["messages"].append(msg_data)

    return trace
