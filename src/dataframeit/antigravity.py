"""Backend que usa o CLI do Antigravity (`agy`) com a cota da assinatura.

Cada linha é uma chamada do CLI em modo de impressão, com o prompt pelo stdin
(formato stream-json, sem o limite de tamanho de argumento da linha de comando)
e o schema em `--json-schema`. A resposta estruturada vem no evento `result`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from typing import TYPE_CHECKING, Any, NoReturn

from pydantic import ValidationError

from ._exceptions import (
    ProviderConfigurationError,
    ProviderError,
    ProviderOverloadedError,
    ProviderTransientError,
    ProviderUsageLimitError,
    validation_error_summary,
)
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

if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic import BaseModel

# Caminho do executável, quando ele não está no PATH ou tem outro nome (o do T3,
# por exemplo, fica fora dele). No PATH, só `agy`: `antigravity` pode ser o
# lançador da IDE.
CLI_ENV_VAR = "DATAFRAMEIT_ANTIGRAVITY_CLI"
_CLI_NAME = "agy"
# Prazo, em segundos, de `agy login --status` na abertura do backend.
_LOGIN_CHECK_TIMEOUT = 30

_ALLOWED_MODEL_KWARGS = frozenset({"effort", "timeout"})
_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
# Prazo de cada tentativa, em segundos, quando model_kwargs não traz `timeout`.
_DEFAULT_TIMEOUT = 600

# O texto das linhas é conteúdo não confiável e pode conter instruções
# injetadas. O CLI não tem opção para tirar as ferramentas do agente; no modo
# `plan`, as que leem arquivos, abrem URLs ou rodam comandos pedem permissão, e
# o modo sem terminal nega o pedido. `permissions.allow` vazio anula as regras
# de liberação das configurações do usuário só nesta chamada. A busca na web
# segue disponível ao agente; ela não alcança arquivos locais. A pasta de
# trabalho é um diretório temporário vazio. `--disable-slash-commands` fica de
# fora: com ele, o CLI ignora o `--mode plan`.
_SANDBOX_ARGS = ("--mode", "plan", "--settings", json.dumps({"permissions": {"allow": []}}))
_STDERR_TAIL = 500
_HTTP_TOO_MANY_REQUESTS = 429
_AGY_ERROR_PREFIX = "AGY_ERROR:"


def find_antigravity_cli() -> str | None:
    """Executável do CLI: o da variável de ambiente, ou `agy` no PATH.

    O `shutil.which` confere que o caminho da variável existe e é executável.
    """
    configured = os.environ.get(CLI_ENV_VAR)
    return shutil.which(configured if bool(configured) else _CLI_NAME)


MISSING_CLI_MESSAGE = (
    "CLI do Antigravity não encontrado. Instale o CLI do Antigravity e rode "
    "`agy install` para pôr o `agy` no PATH, ou aponte "
    f"{CLI_ENV_VAR} para o executável. Depois, autentique com `agy login`."
)


def _check_login(cli: str) -> None:
    """Falha antes da primeira linha se o CLI não roda ou não tem login."""
    try:
        completed = subprocess.run(  # noqa: S603 (comando montado aqui, sem shell)
            [cli, "login", "--status"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_LOGIN_CHECK_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired as err:
        msg = f"`agy login --status` não respondeu em {_LOGIN_CHECK_TIMEOUT} s"
        raise ProviderConfigurationError(msg) from err
    if completed.returncode != 0:
        msg = (
            "O CLI do Antigravity não está autenticado ou não rodou "
            f"(`agy login --status` saiu com {completed.returncode}). Rode `agy login`."
        )
        raise ProviderConfigurationError(msg)


def _validate_config(config: LLMConfig) -> tuple[str | None, float | None]:
    """Esforço e prazo de cada tentativa, conferidos antes da primeira linha."""
    if bool(config.api_key):
        msg = "provider='antigravity' usa a autenticação do Antigravity; não passe api_key"
        raise ProviderConfigurationError(msg)
    model_kwargs = config.model_kwargs or {}
    unknown = sorted(set(model_kwargs) - _ALLOWED_MODEL_KWARGS)
    if unknown:
        raise ProviderConfigurationError(
            "Parâmetros não suportados em model_kwargs para provider='antigravity': "
            + ", ".join(unknown)
        )
    effort = model_kwargs.get("effort")
    if effort is not None and effort not in _EFFORTS:
        msg = f"effort inválido para provider='antigravity': {effort!r}. Use: {', '.join(_EFFORTS)}"
        raise ProviderConfigurationError(msg)
    timeout = model_kwargs.get("timeout", _DEFAULT_TIMEOUT)
    # bool é subclasse de int, e `True` viraria um prazo de um segundo.
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not 0 < timeout <= threading.TIMEOUT_MAX
    ):
        msg = (
            f"timeout inválido para provider='antigravity': {timeout!r}. "
            "Use um número de segundos maior que zero, ou None para não ter prazo."
        )
        raise ProviderConfigurationError(msg)
    return effort, timeout


def _command(cli: str, config: LLMConfig, schema: str, effort: str | None) -> list[str]:
    command = [
        cli,
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--json-schema",
        schema,
        *_SANDBOX_ARGS,
    ]
    if bool(config.model):
        command += ["--model", str(config.model)]
    if effort is not None:
        command += ["--effort", effort]
    return command


def _stdin_message(prompt: str) -> str:
    message = {"event": "user", "message": {"role": "user", "content": prompt}}
    return json.dumps(message, ensure_ascii=False) + "\n"


def _result_event(stdout: str) -> dict[str, Any] | None:
    """O último evento `result` da saída, que traz status, resposta e uso."""
    result = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("event") == "result":
            payload = event.get("result")
            if isinstance(payload, dict):
                result = payload
    return result


def _agy_error(stderr: str) -> dict[str, Any]:
    """O erro estruturado que o CLI escreve no stderr, ou vazio."""
    for line in reversed(stderr.splitlines()):
        if line.startswith(_AGY_ERROR_PREFIX):
            try:
                error = json.loads(line.removeprefix(_AGY_ERROR_PREFIX))
            except ValueError:
                return {}
            return error if isinstance(error, dict) else {}
    return {}


def _raise_for_error(result: dict[str, Any] | None, stderr: str, returncode: int) -> NoReturn:
    """Converte a falha do CLI na exceção que o retry entende.

    Cota esgotada interrompe a execução (a linha e as seguintes ficam para o
    `resume`); 429 sem cota e sobrecarga reduzem o paralelismo; o resto segue a
    regra de status de _is_recoverable_http_status, e falha sem status é
    transitória. A caixa amigável sai da classe e do status, e não do texto.
    """
    error = _agy_error(stderr)
    status_code = _http_error_status_or_none(error.get("error_code"))
    detail = error.get("short_error") or (result or {}).get("error") or stderr[-_STDERR_TAIL:]
    message = f"Antigravity CLI retornou erro (status {status_code}, saída {returncode}): {detail}"
    # O limite da assinatura chega como 429 "Individual quota reached"; o 429 de
    # taxa, que passa em segundos, reduz os workers em vez de parar a execução.
    if status_code == _HTTP_TOO_MANY_REQUESTS and "quota reached" in str(detail).lower():
        msg = f"cota do Antigravity esgotada; espere a renovação e use resume=True ({detail})"
        raise ProviderUsageLimitError(msg, status_code=status_code)
    if status_code in _OVERLOADED_STATUSES:
        raise ProviderOverloadedError(message, status_code=status_code)
    if status_code is None or _is_recoverable_http_status(status_code):
        raise ProviderTransientError(message, status_code=status_code)
    raise ProviderError(message, status_code=status_code)


def _usage(result: dict[str, Any]) -> Usage | None:
    """Converte o uso do CLI para o formato do core.

    O `input_tokens` do CLI já inclui os tokens lidos do cache
    (`cache_read_tokens`), a convenção que o core espera.
    """
    usage = result.get("usage")
    if not isinstance(usage, dict) or not any(usage.values()):
        return None
    input_tokens = usage.get("input_tokens") or 0
    output_tokens = usage.get("output_tokens") or 0
    return _parse_usage_metadata(
        {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": usage.get("total_tokens") or input_tokens + output_tokens,
            "input_token_details": {"cache_read": usage.get("cache_read_tokens") or 0},
            "output_token_details": {"reasoning": usage.get("thinking_tokens") or 0},
        }
    )


def antigravity_backend(
    config: LLMConfig, pydantic_model: type[BaseModel], user_prompt: str
) -> Callable[[str], dict[str, Any]]:
    """Confere a configuração e o CLI uma vez e devolve a função de cada linha.

    A conferência roda ao abrir o backend, antes de qualquer mudança no
    DataFrame. A função devolvida recebe o texto da linha e retorna um dict com
    'data' (dados extraídos) e 'usage' (tokens).
    """
    effort, timeout = _validate_config(config)
    cli = find_antigravity_cli()
    if cli is None:
        raise ProviderConfigurationError(MISSING_CLI_MESSAGE)
    _check_login(cli)
    schema = json.dumps(pydantic_model.model_json_schema(), ensure_ascii=False)
    command = _command(cli, config, schema, effort)

    def invoke(text: str) -> dict[str, Any]:
        prompt = build_prompt(user_prompt, text)
        usage_total: Usage = {}
        # O pedido de correção que a resposta recusada deixa para a tentativa seguinte.
        correction: dict[str, str | None] = {"ai": None, "human": None}

        def _call() -> dict[str, Any]:
            stdin = _stdin_message(_corrected_prompt(prompt, correction))
            completed = _run(command, stdin, timeout)
            return _validated_result(completed, pydantic_model, usage_total, correction)

        def _on_failure(error: Exception, attempts: int) -> None:
            _set_failed_usage(error, usage_total, attempts=attempts)

        return retry_with_backoff(
            _call,
            config.max_retries,
            config.base_delay,
            config.max_delay,
            on_failure=_on_failure,
        )

    return invoke


def _run(command: list[str], stdin: str, timeout: float | None) -> subprocess.CompletedProcess[str]:
    """Roda o CLI numa pasta temporária vazia, que some ao fim da chamada."""
    with tempfile.TemporaryDirectory(prefix="dataframeit-agy-") as workdir:
        try:
            return subprocess.run(  # noqa: S603 (comando montado aqui, sem shell)
                command,
                input=stdin,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=workdir,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as err:
            msg = f"Antigravity CLI não terminou em {timeout} s"
            raise ProviderTransientError(msg) from err


def _validated_result(
    completed: subprocess.CompletedProcess[str],
    pydantic_model: type[BaseModel],
    usage_total: Usage,
    correction: dict[str, str | None],
) -> dict[str, Any]:
    """Soma o uso de uma tentativa e valida a resposta estruturada dela."""
    result = _result_event(completed.stdout)
    if result is not None:
        attempt_usage = _usage(result)
        if attempt_usage is not None:
            _add_usage(usage_total, attempt_usage)
    if result is None or result.get("status") != "SUCCESS":
        _raise_for_error(result, completed.stderr, completed.returncode)

    structured = result.get("structured_output")
    if not isinstance(structured, dict):
        msg = "Antigravity CLI terminou sem resposta estruturada"
        if "auto-denied" in completed.stderr:
            msg += " (o agente pediu uma ferramenta que o modo plan nega)"
        _reject_response(pydantic_model, msg, correction)
    try:
        validated = pydantic_model.model_validate(structured)
    except ValidationError as err:
        msg = f"Falha na validação da resposta: {validation_error_summary(err)}"
        response = json.dumps(structured, ensure_ascii=False)
        _reject_response(pydantic_model, msg, correction, response, err)
    return {"data": dump_response(validated), "usage": dict(usage_total) or None}
