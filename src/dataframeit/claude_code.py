"""Integração com Claude Code SDK para usar créditos do Claude Code.

Este módulo permite usar o claude-agent-sdk como provider alternativo ao LangChain,
fazendo chamadas LLM via créditos do Claude Code em vez de créditos de API.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import ValidationError

from ._exceptions import (
    ProviderError,
    ProviderOverloadedError,
    ProviderTransientError,
    validation_error_summary,
)
from ._worker_pool import _wait_in_slices
from .errors import (
    _OVERLOADED_STATUSES,
    _http_error_status_or_none,
    _is_recoverable_http_status,
    dump_response,
    retry_with_backoff,
)
from .llm import (
    LLMConfig,
    Usage,
    _add_usage,
    _corrected_prompt,
    _parse_usage_metadata,
    _reject_response,
    _set_failed_usage,
    build_prompt,
)
from .utils import parse_json

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine

    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage
    from pydantic import BaseModel

T = TypeVar("T")

# Variável do CLI do Claude Code com o número de novas tentativas do pedido à API.
_MAX_RETRIES_ENV = "CLAUDE_CODE_MAX_RETRIES"

# Variáveis do CLI que valem em toda linha. Sem a primeira, o CLI manda o prompt
# inteiro num segundo pedido, só para dar título a uma sessão que ninguém reabre.
# A segunda põe os marcadores do CLI na mesma validade de 5 minutos do marcador
# de _user_message: na assinatura, os do CLI valem 1 hora, e a API não aceita um
# marcador de 5 minutos antes de um de 1 hora.
_ROW_ENV = {"CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1", "FORCE_PROMPT_CACHING_5M": "1"}

# Última palavra da parte fixa do prompt, com o espaço que a segue.
_LAST_WORD = re.compile(r"(?<!\S)[^\s/]\S*\s*\Z")


def _build_json_system_prompt(json_schema: dict[str, Any]) -> str:
    """Gera system prompt com instruções para output JSON estruturado.

    Args:
        json_schema: JSON Schema gerado por pydantic_model.model_json_schema().

    Returns:
        System prompt com schema e instruções de formatação.
    """
    schema_str = json.dumps(json_schema, indent=2, ensure_ascii=False)
    return (
        "Você é um assistente de extração de dados. "
        "Responda APENAS com JSON válido seguindo o schema abaixo.\n"
        "Não inclua texto antes ou depois do JSON. "
        "Não use blocos de código markdown.\n\n"
        f"JSON Schema:\n{schema_str}\n\n"
        "Responda com um único objeto JSON que corresponda exatamente a este schema."
    )


def _cache_disabled(model: str | None) -> bool:
    """Se o usuário desligou no ambiente o cache do CLI para este modelo.

    ``DISABLE_PROMPT_CACHING`` vale para todos, e a variante com o nome da
    família, como ``DISABLE_PROMPT_CACHING_HAIKU``, só para ela. As variáveis
    tiram os marcadores do CLI, e não o de ``_user_message``.
    """
    return any(
        name.startswith("DISABLE_PROMPT_CACHING")
        and value.strip().lower() in {"1", "true", "yes", "on"}
        and name.removeprefix("DISABLE_PROMPT_CACHING").strip("_").lower() in (model or "").lower()
        for name, value in os.environ.items()
    )


def _fixed_prefix(user_prompt: str) -> str:
    """A parte do template que se repete em toda linha e vai no bloco com cache.

    Vai até antes da última palavra que precede ``{texto}``. Essa palavra abre o
    bloco da linha porque o CLI anterior ao 2.1.248 lê como comando o bloco que
    começa com ``/``, e o texto da linha pode começar assim. Devolve ``""`` quando
    não há parte fixa a separar.
    """
    prefix, placeholder, _ = user_prompt.partition("{texto}")
    last_word = _LAST_WORD.search(prefix)
    if not placeholder or last_word is None:
        return ""
    fixed = prefix[: last_word.start()]
    return fixed if fixed.strip() else ""


async def _user_message(prompt: str, fixed_prefix: str) -> AsyncIterator[dict[str, Any]]:
    """O prompt como mensagem do SDK, com a parte fixa marcada para o cache.

    O CLI só marca o fim da mensagem, que inclui o texto da linha: sem um
    marcador próprio, a parte fixa é gravada no cache em toda linha e nunca lida.
    A API aceita quatro marcadores por pedido, e o CLI usa três, o que
    ``tests/test_claude_code_cli_real.py`` confere no CLI instalado.

    ``client_composed`` faz o CLI entregar o texto como veio. Sem ele, um
    ``@caminho`` no texto da linha anexa ao prompt o arquivo local, e a barra no
    começo vira comando. O CLI anterior ao 2.1.248 ignora o campo.
    """
    content: str | list[dict[str, Any]] = prompt
    if fixed_prefix:
        content = [
            {"type": "text", "text": fixed_prefix, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": prompt[len(fixed_prefix) :]},
        ]
    yield {
        "type": "user",
        "message": {"role": "user", "content": content},
        "parent_tool_use_id": None,
        "session_id": "",
        "client_composed": True,
    }


async def _async_query(
    prompt: str, fixed_prefix: str, options: ClaudeAgentOptions
) -> tuple[str, ResultMessage | None]:
    """Executa query assíncrona no claude-agent-sdk.

    Args:
        prompt: Prompt do usuário.
        fixed_prefix: Começo do prompt que se repete em toda linha (``_fixed_prefix``).
        options: ClaudeAgentOptions configurado.

    Returns:
        Tupla (response_text, result), em que ``result`` é o ``ResultMessage``
        final ou None quando o SDK não o envia.
    """
    from claude_agent_sdk import (  # noqa: PLC0415 (extra claude-code opcional)
        AssistantMessage,
        ResultMessage,
        TextBlock,
        query,
    )

    response_text = ""
    result = None

    try:
        async for message in query(prompt=_user_message(prompt, fixed_prefix), options=options):
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        response_text += block.text
            elif isinstance(message, ResultMessage):
                result = message
    except Exception:
        # O CLI termina a chamada recusada com um ResultMessage de erro e sai com
        # código não zero, e o SDK levanta essa saída como exceção (ResultError
        # nas versões recentes, Exception com o texto nas antigas) depois de
        # entregar a mensagem. A mensagem já recebida traz o custo da tentativa
        # e o status da API; quem a classifica é _raise_for_result_error, e a
        # exceção, repassada, seria classificada pelo texto.
        if not getattr(result, "is_error", False):
            raise

    return response_text, result


# Subtipos de ResultMessage que repetir não resolve: o limite configurado é o mesmo.
_FINAL_RESULT_SUBTYPES = frozenset({"error_max_budget_usd", "error_max_turns"})


def _api_error_status(value: object) -> int | None:
    """Converte o api_error_status do SDK em int, ou None quando não é um status.

    O SDK repassa o campo do JSON do CLI sem conferir o tipo, e o mesmo número
    pode chegar como int, como texto de dígitos ou como float inteiro. O bool sai
    antes do int, porque é subclasse dele e True passaria como status 1. O texto
    só vale com dígitos ASCII: str.isdigit aceita outros dígitos Unicode, alguns
    que int() recusa, como o sobrescrito.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.isascii() and value.isdigit():
        return int(value)
    return None


def _raise_for_result_error(result: object) -> None:
    """Converte um ResultMessage com is_error na exceção que o retry entende.

    Sem isso, o erro virava "resposta vazia", que é re-tentada. Estouro de
    orçamento ou de turnos é definitivo; o status da API, quando o SDK o
    informa, decide entre sobrecarga (reduz o paralelismo), falha transitória
    e falha definitiva, com a regra de _is_recoverable_http_status que vale
    para os erros que chegam pelo LangChain. Erro de execução sem status é
    tratado como transitório.

    O status vai também no `status_code` da exceção, qualquer que seja a classe.
    A mensagem leva o `result` do SDK, que pode ser texto do modelo, e a caixa
    amigável sai do status, e não dela.
    """
    if result is None or not getattr(result, "is_error", False):
        return

    subtype = getattr(result, "subtype", None)
    status = getattr(result, "api_error_status", None)
    status_code = _http_error_status_or_none(_api_error_status(status))
    detail = getattr(result, "errors", None) or getattr(result, "result", None) or ""
    message = f"Claude Code SDK retornou erro ({subtype}, status {status}): {detail}".strip()

    if subtype in _FINAL_RESULT_SUBTYPES:
        error_class = ProviderError
    elif status_code in _OVERLOADED_STATUSES:
        error_class = ProviderOverloadedError
    elif status_code is None or _is_recoverable_http_status(status_code):
        error_class = ProviderTransientError
    else:
        error_class = ProviderError
    raise error_class(message, status_code=status_code)


def _run_coroutine(coroutine_function: Callable[..., Coroutine[Any, Any, T]], *args: Any) -> T:
    """Executa ``coroutine_function(*args)`` até o fim a partir de código síncrono.

    ``asyncio.run`` recusa rodar quando o thread atual já tem um event loop
    ativo, caso do Jupyter. Nesse caso a corrotina roda num thread próprio,
    com loop novo, e este thread espera o resultado por ``_wait_in_slices``: o
    Ctrl-C sai na hora para o chamador, e a query já em curso termina sozinha
    no outro thread.
    """

    def run() -> T:
        return asyncio.run(coroutine_function(*args))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return run()
    return _wait_in_slices("dataframeit-claude-code", run)


def _usage_from_sdk(usage: dict[str, Any] | None) -> Usage | None:
    """Converte ``ResultMessage.usage`` para o formato de tokens do core.

    O SDK repassa o usage da API da Anthropic, em que ``input_tokens`` exclui
    os tokens lidos do cache e os gravados nele. O core espera ``input_tokens``
    com o cache incluído e ``cached_input_tokens`` como a parcela lida do
    cache, a mesma convenção do provider LangChain.
    """
    if not bool(usage):
        return None

    cache_read = usage.get("cache_read_input_tokens") or 0
    cache_creation = usage.get("cache_creation_input_tokens") or 0
    input_tokens = (usage.get("input_tokens") or 0) + cache_read + cache_creation
    output_tokens = usage.get("output_tokens") or 0

    return _parse_usage_metadata(
        {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_token_details": {"cache_read": cache_read},
        }
    )


def call_claude_code(
    text: str, pydantic_model: type[BaseModel], user_prompt: str, config: LLMConfig
) -> dict[str, Any]:
    """Processa texto usando Claude Code SDK com structured output via JSON schema.

    Args:
        text: Texto a ser processado.
        pydantic_model: Modelo Pydantic para estruturar resposta.
        user_prompt: Template do prompt do usuário.
        config: Configuração do LLM.

    Returns:
        Dicionário com 'data' (dados extraídos) e 'usage' (metadata).
    """
    from claude_agent_sdk import ClaudeAgentOptions  # noqa: PLC0415 (extra claude-code opcional)

    # Construir prompt e schema
    prompt = build_prompt(user_prompt, text)
    fixed_prefix = "" if _cache_disabled(config.model) else _fixed_prefix(user_prompt)
    json_schema = pydantic_model.model_json_schema()
    system_prompt = _build_json_system_prompt(json_schema)

    # Construir options a partir de config
    model_kwargs = config.model_kwargs or {}

    # O texto das linhas é conteúdo não confiável e pode conter instruções
    # injetadas. `tools=[]` remove todas as ferramentas embutidas do contexto
    # do modelo (`allowed_tools` só pré-aprova ferramentas, não restringe).
    # `permission_mode="default"` explícito sobrepõe um `defaultMode` vindo
    # dos settings do usuário. Como nenhum `can_use_tool` é registrado, o SDK
    # não liga canal de pergunta ao CLI, e pedido de permissão é negado.
    # `setting_sources=[]` e `strict_mcp_config` impedem que settings de
    # usuário e de projeto tragam servidores MCP ou regras `permissions.allow`
    # que os pré-aprovem.
    options_kwargs: dict[str, Any] = {
        "system_prompt": system_prompt,
        "tools": [],
        "setting_sources": [],
        "strict_mcp_config": True,
        "permission_mode": "default",
        "max_turns": model_kwargs.get("max_turns", 1),
        "max_budget_usd": model_kwargs.get("max_budget_usd", 0.50),
    }

    if bool(config.model):
        options_kwargs["model"] = config.model

    effort = model_kwargs.get("effort")
    if effort:
        options_kwargs["effort"] = effort

    # O CLI repete o pedido à API até CLAUDE_CODE_MAX_RETRIES vezes (10 por
    # padrão) dentro de cada tentativa da linha; com 0, a única camada de nova
    # tentativa é o retry_with_backoff. A variável que o usuário já definiu no
    # ambiente prevalece; vazia, o CLI a trata como ausente.
    options_kwargs["env"] = dict(_ROW_ENV)
    if os.environ.get(_MAX_RETRIES_ENV, "") == "":
        options_kwargs["env"][_MAX_RETRIES_ENV] = "0"

    options = ClaudeAgentOptions(**options_kwargs)

    # Custo de todas as tentativas da linha: uma tentativa re-tentada ou que
    # estourou o orçamento também foi cobrada.
    spent = 0.0
    usage_total: Usage = {}
    # O pedido de correção que a resposta recusada deixa para a tentativa seguinte.
    correction: dict[str, str | None] = {"ai": None, "human": None}

    def _call() -> dict[str, Any]:
        nonlocal spent
        response_text, result = _run_coroutine(
            _async_query, _corrected_prompt(prompt, correction), fixed_prefix, options
        )
        spent += getattr(result, "total_cost_usd", None) or 0
        attempt_usage = _usage_from_sdk(getattr(result, "usage", None))
        if attempt_usage is not None:
            _add_usage(usage_total, attempt_usage)
        _raise_for_result_error(result)

        if not response_text.strip():
            msg = "Claude Code SDK retornou resposta vazia"
            _reject_response(pydantic_model, msg, correction)

        # A recusa sai como ProviderRejectedOutputError, transitória pela classe.
        # A mensagem não leva o valor recusado, mas na falha de validação o
        # caminho e a regra trazem texto da resposta quando o Pydantic o põe
        # ali (ver validation_error_summary).
        try:
            parsed = parse_json(response_text)
        except ValueError as err:
            msg = "Falha no parsing da resposta: o texto não contém um JSON válido"
            _reject_response(pydantic_model, msg, correction, response_text, err)
        try:
            validated = pydantic_model.model_validate(parsed)
        except ValidationError as err:
            msg = f"Falha na validação da resposta: {validation_error_summary(err)}"
            _reject_response(pydantic_model, msg, correction, response_text, err)

        usage = {**usage_total, "cost_usd": spent} if spent else dict(usage_total) or None
        return {"data": dump_response(validated), "usage": usage}

    def _on_failure(error: Exception, attempts: int) -> None:
        _set_failed_usage(error, {**usage_total, "cost_usd": spent}, attempts)

    return retry_with_backoff(
        _call,
        config.max_retries,
        config.base_delay,
        config.max_delay,
        on_failure=_on_failure,
    )
