"""Integração local com o runtime empacotado pelo SDK Codex."""

import asyncio
import base64
import concurrent.futures
import contextlib
import dataclasses
import functools
import gc
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest
from auxiliares_de_recursos import confere_recursos_por_lote
from pydantic import BaseModel
from typing_extensions import override
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from dataframeit import codex as codex_provider
from dataframeit import dataframeit
from dataframeit.codex import _CODEX_CONFIG_OVERRIDES
from dataframeit.errors import ProviderAbortError, ProviderError, ProviderTransientError
from dataframeit.llm import LLMConfig

openai_codex = pytest.importorskip("openai_codex")

# Flags que o runtime fixado deixa ligadas com `_CODEX_CONFIG_OVERRIDES` aplicado.
# Desligar qualquer uma delas não muda o request que o provider envia ao modelo,
# e por isso ficam como o runtime as traz. `unified_exec` continua ligada apesar
# do override, mas nenhuma ferramenta de execução de comandos chega ao request.
# Trocar o pin do SDK muda esta lista, e a flag nova só entra aqui
# depois de conferido se ela expõe ferramenta ou prende o turno; se fizer
# um dos dois, vai desligada em `_CODEX_CONFIG_OVERRIDES`.
_REVIEWED_ENABLED_FEATURES = frozenset(
    {
        "analytics_plan_history",
        "api_key_model_discovery",
        "auth_elicitation",
        "bedrock_setup_wizard",
        "browser_annotation_api",
        "browser_use_external",
        "browser_use_full_cdp_access",
        "code_mode_host",
        "code_mode_host_output_truncation",
        "collaboration_modes",
        "command_sessions_world_state",
        "compaction_image_budget",
        "concurrent_reasoning_summaries",
        "content_item_kinds",
        "daemon_auto_start",
        "daemon_updates",
        "defer_async_user_messaging",
        "defer_goal_tools",
        "deferred_tool_world_state",
        "enable_request_compression",
        "external_agent_memory_import",
        "fast_mode",
        "gateway_setup_wizard",
        "gcp_setup_wizard",
        "guardian_approval",
        "guardian_include_additional_context",
        "guardian_reuse_parent_compaction",
        "hide_model_catalog_in_context",
        "in_app_browser",
        "in_app_chat",
        "in_app_dictation",
        "in_app_local_automation",
        "in_app_updates",
        "in_app_voice",
        "incremental_exec_tools",
        "incremental_tools",
        "incremental_tools_legacy",
        # Interrompe a amostragem quando chega entrada do usuário ao turno em
        # curso, como a de `turn/steer`. O provider manda um turno por thread e
        # não manda entrada depois dele, e o `turn/interrupt` do prazo cancela o
        # turno por outro caminho.
        "instant_interrupt",
        "item_ids",
        "mcp_connection_sharing",
        "mcp_lazy_stdio_startup",
        "mcp_oauth_refresh_coordination",
        "mcp_shared_repl_cwd",
        "mentions_v2",
        "model_catalog_in_context",
        "model_catalog_lookup",
        "omit_skill_descriptions",
        "pets",
        "pets_creation",
        "plugin_sharing",
        "prediction_preserve_parent_tools",
        "realtime_conversation",
        "resize_all_images",
        "retain_client_tool_outputs",
        "skill_mcp_dependency_install",
        "sqlite",
        "steer",
        "system_proxy_fallback",
        "terminal_resize_reflow",
        "tool_call_mcp_elicitation",
        "tool_search_always_defer_mcp_tools",
        "tool_suggest",
        "tui_app_server",
        "tui_extensions_statusline",
        "tui_multi_backend",
        "tui_workspace",
        # Só libera `service_tier="ultrafast"` quando a config o pede, como
        # `fast_mode` faz com `fast`; o provider não configura `service_tier`.
        "ultrafast_mode",
        "unified_exec",
        "unified_exec_tty",
        "unified_image_budget",
        # Muda só a forma do contexto não confiável que o cliente envia à parte;
        # o provider manda a linha no prompt, e o request segue sem ferramentas.
        "untrusted_as_tool_output",
        "workspace_dependencies",
        "worktrees",
        "write_stdin_approval",
    }
)


# Ferramentas e namespaces que o request de uma linha oferece ao modelo, com
# `_CODEX_CONFIG_OVERRIDES` aplicado e o catálogo de `_write_model_catalog`.
# Trocar o pin do SDK pode mudar este conjunto, e o nome novo só entra aqui
# depois de conferido o que ele alcança; se alcançar arquivo, rede, processo ou
# outro agente, a config ou o campo do catálogo que o liga vai desligado no
# provider.
_REVIEWED_MODEL_TOOLS = frozenset()


# Efforts que o catálogo do runtime anuncia, o SDK não declara e o provider recusa.
# `persistent` mantém o modelo trabalhando em tarefa longa, sem uso na extração de
# uma linha.
_REFUSED_EFFORTS = frozenset({"persistent"})


def _isolated_config(tmp_path):
    workspace = tmp_path / "workspace"
    codex_home = tmp_path / "codex-home"
    workspace.mkdir()
    codex_home.mkdir()
    config = openai_codex.CodexConfig(
        cwd=str(workspace),
        config_overrides=_CODEX_CONFIG_OVERRIDES,
        env={
            "CODEX_HOME": str(codex_home),
            "CODEX_SQLITE_HOME": str(codex_home),
        },
    )
    return config, workspace


def _feature_states(tmp_path):
    """Estado efetivo de cada flag no runtime fixado, com os overrides do provider."""
    from codex_cli_bin import bundled_codex_path  # noqa: PLC0415 (extra codex opcional)

    home = tmp_path / "home"
    home.mkdir()
    command = [os.fspath(bundled_codex_path())]
    for config_override in _CODEX_CONFIG_OVERRIDES:
        command += ["-c", config_override]
    command += ["features", "list"]
    env = {
        **os.environ,
        "CODEX_HOME": os.fspath(home),
        "HOME": os.fspath(home),
        "USERPROFILE": os.fspath(home),
    }
    listing = subprocess.run(  # noqa: S603 (binário empacotado, argumentos fixos)
        command, capture_output=True, text=True, env=env, check=True, timeout=60
    )
    states = {}
    for line in listing.stdout.splitlines():
        fields = line.split()
        if fields:
            states[fields[0]] = fields[-1] == "true"
    return states


def test_bundled_runtime_efforts_are_declared_by_sdk(tmp_path):
    """Todo effort que o catálogo anuncia é declarado no enum do SDK ou recusado de propósito.

    A validação de `effort` aceita só os membros declarados, porque o enum do SDK
    cria membro para qualquer texto. Um effort novo no catálogo, fora da lista
    declarada, é recusado antes da primeira linha, e só entra em
    `_REFUSED_EFFORTS` depois de conferido o que ele faz.
    """
    from openai_codex.types import ReasoningEffort  # noqa: PLC0415 (extra codex opcional)

    config, workspace = _isolated_config(tmp_path)

    assert config.codex_bin is None
    client = openai_codex.Codex(config)
    try:
        catalog = client.models(include_hidden=True)
    finally:
        codex_provider._close_client(client)

    declared = {member.value for member in ReasoningEffort}
    announced = {
        option.reasoning_effort.value
        for item in catalog.data
        for option in item.supported_reasoning_efforts
    }
    assert catalog.data
    assert announced
    assert announced - declared == _REFUSED_EFFORTS
    assert Path(config.cwd) == workspace


def test_disabled_features_exist_in_bundled_runtime(tmp_path):
    """Cada flag que o provider desliga existe no runtime.

    O runtime ignora em silêncio um `features.<nome>` que não conhece, e a flag
    renomeada numa troca de pin voltaria ligada sem erro.
    """
    states = _feature_states(tmp_path)
    disabled = [
        override.removeprefix("features.").removesuffix("=false")
        for override in _CODEX_CONFIG_OVERRIDES
        if override.startswith("features.")
    ]

    assert disabled
    assert set(disabled) <= set(states)


def test_enabled_features_match_reviewed_list(tmp_path):
    enabled = {name for name, on in _feature_states(tmp_path).items() if on}
    expected = set(_REVIEWED_ENABLED_FEATURES)
    # `secret_auth_storage` é a única flag cujo padrão o runtime fixa pela
    # plataforma: vem ligada só no Windows.
    if sys.platform == "win32":
        expected.add("secret_auth_storage")

    assert enabled == expected


def test_model_catalog_keeps_every_model_without_tool_fields(tmp_path):
    """O catálogo gravado traz todo modelo do runtime, sem os campos de ferramentas.

    Sem conta, `codex debug models` devolve o catálogo embutido; a comparação
    com `--bundled` mostra que nenhum modelo some no caminho.
    """
    workspace = tmp_path / "workspace"
    home = tmp_path / "home"
    workspace.mkdir()
    home.mkdir()
    env = {
        "CODEX_HOME": os.fspath(home),
        "CODEX_SQLITE_HOME": os.fspath(home),
        "HOME": os.fspath(home),
    }

    path = codex_provider._write_model_catalog(workspace, env)
    bundled_models = _load_bundled_models()
    models = json.loads(path.read_text(encoding="utf-8"))["models"]

    assert path.parent == tmp_path
    assert [model["slug"] for model in models] == [model["slug"] for model in bundled_models]
    # Sem um modelo em code mode no catálogo embutido, o teste não prova a troca.
    assert any(model["tool_mode"] == "code_mode_only" for model in bundled_models)
    for model in models:
        for field, value in codex_provider._CATALOG_TOOL_FIELDS.items():
            assert model[field] == value


class _RecordingProvider(BaseHTTPRequestHandler):
    """Provider de modelo local: guarda cada corpo recebido e recusa o turno.

    Usa `HTTP/1.1` para que `426` no handshake WebSocket do turno faça o
    runtime cair de imediato no `POST` HTTP, sem os retries de backoff. O
    prewarm da thread recebe `500`: um `426` já no prewarm desligaria o
    WebSocket antes de o turno montar o `input` e pularia ramos que só rodam
    enquanto o WebSocket segue ativo. O prewarm recusado não fixa o effort da
    thread; o aceito é o de
    `test_prewarm_aceito_nao_troca_o_effort_do_turno`.
    """

    protocol_version = "HTTP/1.1"
    bodies: list[tuple[str | None, bytes]]

    def do_GET(self):
        metadata = json.loads(self.headers.get("x-codex-turn-metadata", "{}"))
        status = 500 if metadata.get("request_kind") == "prewarm" else 426
        self.send_response(status)
        self.send_header("content-length", "0")
        self.send_header("connection", "close")
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("content-length", 0))
        self.bodies.append((self.headers.get("content-encoding"), self.rfile.read(length)))
        payload = b'{"error":{"message":"mock","type":"invalid_request_error"}}'
        self.send_response(400)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.send_header("connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    @override
    def log_message(self, format, *args):
        pass


def _tool_lists(node, lists):
    """Toda lista `tools` do request, em qualquer profundidade."""
    if isinstance(node, dict):
        if isinstance(node.get("tools"), list):
            lists.append(node["tools"])
        for value in node.values():
            _tool_lists(value, lists)
    elif isinstance(node, list):
        for value in node:
            _tool_lists(value, lists)
    return lists


def _offered_tools(lists):
    """Cada entrada das listas `tools`, pelo nome ou, sem nome, pelo tipo.

    Contar pelo tipo faz uma ferramenta de tipo novo, como `tool_search` ou
    `web_search`, também entrar na comparação. Os namespaces entram ao lado das
    ferramentas que agrupam, porque as listas aninhadas também são lidas.
    """
    return {entry.get("name") or entry.get("type") for tools in lists for entry in tools}


class _Answer(BaseModel):
    resposta: str


def _without_override(override):
    """Os overrides do provider sem `override`, que precisa estar entre eles."""
    assert override in _CODEX_CONFIG_OVERRIDES
    return tuple(item for item in _CODEX_CONFIG_OVERRIDES if item != override)


def _use_local_model_provider(  # noqa: PLR0913 (cada argumento troca uma parte do cenário)
    monkeypatch,
    tmp_path,
    base_url,
    model="gpt-6-luna",
    overrides=_CODEX_CONFIG_OVERRIDES,
    *,
    openai=False,
):
    """Aponta o provider para um endpoint de modelo local, sem conta nem rede.

    O endpoint entra como provider do runtime ao lado dos demais overrides, e a
    abertura do backend é a mesma do provider. O runtime manda o request pelo
    proxy do ambiente mesmo para `127.0.0.1`, e um proxy herdado prenderia o
    turno; por isso as variáveis de proxy saem do ambiente. `overrides` troca os
    overrides do provider, para o teste que precisa de uma flag ligada.

    Com `openai`, o endpoint é o do provider OpenAI embutido no runtime, com uma
    chave de API fictícia no `auth.json`: é o provider dos turnos de verdade, o
    runtime tem ramos que o provider `mock` não alcança e não deixa redefinir o
    embutido em `model_providers`.
    """
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    # Acento e caractere fora do BMP no caminho exercitam a citação do
    # `model_catalog_json` que o provider passa ao app-server.
    source_home = tmp_path / "códex 😀"
    source_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", os.fspath(source_home))
    if openai:
        (source_home / "auth.json").write_text('{"OPENAI_API_KEY": "local"}')
        endpoint = (f'openai_base_url="{base_url}"',)
    else:
        (source_home / "auth.json").write_text("{}")
        monkeypatch.setenv("DATAFRAMEIT_MOCK_KEY", "local")
        provider = (
            f'{{name="mock",base_url="{base_url}",wire_api="responses",'
            'env_key="DATAFRAMEIT_MOCK_KEY",request_max_retries=0,stream_max_retries=0}'
        )
        endpoint = ('model_provider="mock"', f"model_providers.mock={provider}")
    monkeypatch.setattr(codex_provider, "_CODEX_CONFIG_OVERRIDES", (*overrides, *endpoint))
    return LLMConfig(
        model=model,
        provider="codex",
        api_key=None,
        max_retries=1,
        base_delay=0,
        max_delay=0,
        rate_limit_delay=0,
        model_kwargs={"effort": "low"},
    )


@functools.cache
def _load_bundled_models():
    """Catálogo embutido no runtime fixado, carregado sob demanda uma vez por processo."""
    from codex_cli_bin import bundled_codex_path  # noqa: PLC0415 (extra codex opcional)

    with tempfile.TemporaryDirectory() as home:
        listing = subprocess.run(  # noqa: S603 (binário empacotado, argumentos fixos)
            [os.fspath(bundled_codex_path()), "debug", "models", "--bundled"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**os.environ, "CODEX_HOME": home, "HOME": home},
            check=True,
            timeout=60,
        )
    return tuple(json.loads(listing.stdout)["models"])


def _bundled_slugs():
    slugs = tuple(model["slug"] for model in _load_bundled_models())
    assert slugs
    return slugs


def _one_model_per_request_shape():
    """Um modelo do catálogo embutido para cada forma de request.

    Com `use_responses_lite`, as ferramentas vão num item `additional_tools` do
    `input`; sem, na chave `tools` do topo.
    """
    one_per_shape = {}
    for model in _load_bundled_models():
        one_per_shape.setdefault(bool(model.get("use_responses_lite")), model["slug"])
    # Sem modelo de uma das formas no catálogo embutido, ela fica sem medida.
    assert set(one_per_shape) == {True, False}
    return tuple(one_per_shape.values())


def pytest_generate_tests(metafunc):
    """Parametriza os modelos sob demanda, sem subir o binário ao coletar outros testes."""
    if "bundled_slug" in metafunc.fixturenames:
        metafunc.parametrize("bundled_slug", _bundled_slugs())
    if "shape_slug" in metafunc.fixturenames:
        metafunc.parametrize("shape_slug", _one_model_per_request_shape())


def _request_to_model(
    tmp_path, monkeypatch, slug, overrides=_CODEX_CONFIG_OVERRIDES, *, openai=False
):
    """Corpo, em bytes, do primeiro request que uma linha manda ao modelo `slug`."""
    run_path = Path(tempfile.mkdtemp(prefix=f"{slug}-", dir=tmp_path))
    handler = type("Handler", (_RecordingProvider,), {"bodies": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    port = server.server_address[1]
    config = _use_local_model_provider(
        monkeypatch,
        run_path,
        f"http://127.0.0.1:{port}/v1",
        model=slug,
        overrides=overrides,
        openai=openai,
    )

    try:
        with (
            codex_provider.open_codex_backend(config, _Answer, "Responda: {texto}") as backend,
            pytest.warns(UserWarning, match="não-recuperável"),
            pytest.raises(ProviderError, match="mock"),
        ):
            backend.invoke("oi")
    finally:
        server.shutdown()
        server.server_close()
        monkeypatch.undo()

    assert handler.bodies, slug
    encoding, raw = handler.bodies[0]
    assert encoding is None
    assert json.loads(raw)["model"] == slug
    return raw


def _assert_only_reviewed_tools(raw, slug):
    assert _offered_tools(_tool_lists(json.loads(raw), [])) == _REVIEWED_MODEL_TOOLS, slug
    # O nome da ferramenta de sub-agente não aparece em parte alguma do corpo.
    # `collaboration` não serve para essa busca, porque aparece no texto das
    # instruções.
    assert b"spawn_agent" not in raw, slug


def _assert_only_user_prompt(raw, slug):
    """O modelo lê só o prompt da linha, sem texto do runtime nem do provider."""
    request = json.loads(raw)
    assert not request.get("instructions"), slug
    assert [
        (item["role"], [part["text"] for part in item["content"]]) for item in request["input"]
    ] == [
        ("user", ["Responda: oi"]),
    ], slug


def test_request_to_model_has_only_reviewed_tools_and_user_prompt(
    tmp_path, monkeypatch, bundled_slug
):
    """O request de uma linha leva só as ferramentas revisadas e o prompt do usuário.

    Vale para todo modelo do catálogo embutido, porque cada um traz os próprios
    campos de ferramentas. O catálogo liga o code mode e os sub-agentes para
    modelos como o `gpt-6-luna`; o catálogo de `_write_model_catalog` desliga o
    primeiro, e `agents.enabled=false`, os segundos.

    Sem ferramenta, o request dos modelos com `use_responses_lite` não traz
    lista alguma, porque o runtime só põe o item `additional_tools` no `input`
    quando há o que oferecer. Que a busca de `_tool_lists` alcança o lugar onde
    o runtime põe as ferramentas, quando há, é o que prova
    `test_tool_lists_find_tool_offered_by_runtime`.
    """
    raw = _request_to_model(tmp_path, monkeypatch, bundled_slug)
    _assert_only_reviewed_tools(raw, bundled_slug)
    _assert_only_user_prompt(raw, bundled_slug)


def test_tool_lists_find_tool_offered_by_runtime(tmp_path, monkeypatch, shape_slug):
    """Com uma ferramenta ligada, `_tool_lists` a acha no request.

    Sem este controle, a igualdade com o conjunto revisado, vazio, passaria
    também se o runtime mudasse o lugar onde põe as ferramentas. O controle
    tira o override de `view_image`, que oferece uma ferramenta, e roda um
    modelo de cada forma de request.
    """
    overrides = _without_override("features.view_image=false")
    raw = _request_to_model(tmp_path, monkeypatch, shape_slug, overrides=overrides)
    assert "view_image" in _offered_tools(_tool_lists(json.loads(raw), [])), shape_slug


@pytest.mark.parametrize(
    ("field", "tool", "context"),
    [
        (
            "defer_environment_context",
            "environment_info",
            "include_environment_context=false",
        ),
        ("pathless_host_skills", "skills", "skills.include_instructions=false"),
    ],
)
def test_catalog_field_off_removes_tool_offered_by_runtime(
    tmp_path, monkeypatch, field, tool, context
):
    """O campo que o provider zera no catálogo põe a ferramenta no request quando ligado.

    Nenhum modelo do catálogo embutido liga estes campos, e a varredura dos
    modelos não os alcança; o servidor pode mandá-los ligados. O texto de
    contexto que o provider desliga também tira a ferramenta, e por isso o teste
    o religa: sem isso, o campo não faria diferença.
    """
    slug = _one_model_per_request_shape()[0]
    assert codex_provider._CATALOG_TOOL_FIELDS[field] is False
    monkeypatch.setitem(codex_provider._CATALOG_TOOL_FIELDS, field, True)

    raw = _request_to_model(tmp_path, monkeypatch, slug, overrides=_without_override(context))

    assert tool in _offered_tools(_tool_lists(json.loads(raw), []))


def test_request_ao_provider_openai_leva_so_o_prompt_da_linha(tmp_path, monkeypatch, shape_slug):
    """Pelo provider OpenAI embutido, o runtime não acrescenta ferramenta nem texto próprio.

    É o provider dos turnos de verdade, enquanto a varredura do catálogo inteiro
    roda com o `mock`. Roda um modelo de cada forma de request.
    """
    raw = _request_to_model(tmp_path, monkeypatch, shape_slug, openai=True)
    _assert_only_reviewed_tools(raw, shape_slug)
    _assert_only_user_prompt(raw, shape_slug)


def _pipes_fechados(processo):
    return processo.stdout.closed and processo.stderr.closed


def _espera_pipes_fechados(processo, prazo=10):
    """Espera o fechamento feito pelo relógio, que roda em outra thread.

    A linha acorda quando o leitor do stdout vê o fim do processo, e o relógio
    ainda pode estar esperando as threads de leitura antes de fechar os pipes.
    """
    fim = time.monotonic() + prazo
    while not _pipes_fechados(processo) and time.monotonic() < fim:
        time.sleep(0.05)
    return _pipes_fechados(processo)


@pytest.mark.parametrize(
    "saida",
    [None, ProviderError("falha da linha"), KeyboardInterrupt()],
    ids=["normal", "erro", "interrupcao"],
)
def test_encerramento_do_backend_fecha_os_pipes_do_app_server(tmp_path, monkeypatch, saida):
    """Ao sair do backend, por qualquer caminho, stdout e stderr do app-server fecham.

    O `close` do SDK fecha só o stdin, e os outros dois pipes ficariam para o
    coletor de lixo, cada um com um `ResourceWarning`.
    """
    esperado = pytest.raises(type(saida)) if saida is not None else contextlib.nullcontext()
    processo = None
    with socket.socket() as closed_port:
        closed_port.bind(("127.0.0.1", 0))
        port = closed_port.getsockname()[1]
        config = _use_local_model_provider(monkeypatch, tmp_path, f"http://127.0.0.1:{port}/v1")
        with (
            esperado,
            codex_provider.open_codex_backend(config, _Answer, "Responda: {texto}") as backend,
        ):
            processo = backend._client._client._proc
            assert processo is not None
            assert not _pipes_fechados(processo)
            if saida is not None:
                raise saida

    assert processo is not None
    assert _pipes_fechados(processo)


@contextlib.contextmanager
def _avisos_de_recurso():
    """Registra os `ResourceWarning` do bloco e da coleta de lixo ao fim dele.

    O teste solta as próprias referências ao processo antes do fim do bloco,
    para que o `Popen` ainda sem `returncode` e o pipe aberto, se houver, avisem
    na coleta.
    """
    avisos: list[str] = []
    with warnings.catch_warnings(record=True) as registrados:
        warnings.simplefilter("always", ResourceWarning)
        yield avisos
        gc.collect()
    avisos.extend(str(aviso.message) for aviso in registrados if aviso.category is ResourceWarning)


def _guarda_os_processos(monkeypatch):
    """Guarda cada processo que o `start` do SDK abre, mesmo quando ele falha depois."""
    processos: list[subprocess.Popen[str]] = []
    start = openai_codex.client.CodexClient.start

    def start_que_guarda(self):
        try:
            start(self)
        finally:
            if (processo := self._proc) is not None:
                processos.append(processo)

    monkeypatch.setattr(openai_codex.client.CodexClient, "start", start_que_guarda)
    return processos


def _interrompe_os_waits(processo, interrompidos):
    """Os `wait` do processo nas posições de `interrompidos`, a partir de 1, levantam `KeyboardInterrupt`.

    Cada um faz as vezes de um Ctrl+C a mais durante o fechamento. O sinal de
    verdade, mandado por um `threading.Timer`, chegaria fora do bloco se o
    temporizador atrasasse, e o `KeyboardInterrupt` derrubaria a sessão do
    pytest. Os demais `wait` são os do processo. Os 2 s que o SDK dá ao processo
    viram 0,2 s: só chega a esperá-los o processo parado com `SIGSTOP`, que não
    sairia em prazo nenhum. Os outros prazos ficam como estão. Devolve o `timeout` de cada chamada, na ordem.
    """
    espera = processo.wait
    chamadas = []

    def interrompe(timeout=None):
        chamadas.append(timeout)
        if len(chamadas) in interrompidos:
            raise KeyboardInterrupt
        return espera(0.2 if timeout == 2 else timeout)

    processo.wait = interrompe
    return chamadas


_SO_COM_SIGSTOP = pytest.mark.skipif(sys.platform == "win32", reason="SIGSTOP só existe em POSIX")


@pytest.mark.parametrize(
    ("ctrl_c_no_bloco", "waits_interrompidos"),
    [
        pytest.param(False, (), id="sem_sair_em_2s", marks=_SO_COM_SIGSTOP),
        pytest.param(True, (1,), id="segundo_ctrl_c"),
        pytest.param(True, (1, 2), id="terceiro_ctrl_c"),
        pytest.param(True, (1, 2, 3), id="quarto_ctrl_c"),
        pytest.param(False, (2,), id="ctrl_c_so_no_recolhimento", marks=_SO_COM_SIGSTOP),
    ],
)
def test_app_server_que_nao_sai_no_fechamento_e_recolhido(
    tmp_path, monkeypatch, ctrl_c_no_bloco, waits_interrompidos
):
    """O app-server que não sai depois do SIGTERM é morto, recolhido e tem os pipes fechados.

    Com `SIGSTOP`, o processo não sai em 2 s, e o `close` do SDK faz `kill`
    sem `wait`: o processo ficaria zumbi, sem `returncode`, e o `Popen` avisaria
    na coleta de lixo. Com um segundo Ctrl+C durante o `wait` do SDK, o `close`
    sai sem `kill`, e o app-server ficaria vivo, com os pipes abertos, depois
    que o bloco já levantou `KeyboardInterrupt`. O terceiro e o quarto Ctrl+C
    caem na espera do recolhimento depois do `kill`, que os absorve até o
    processo ser recolhido, fecha os pipes e acorda os pedidos em voo; sem
    essa espera, o quarto deixaria o processo zumbi e os pipes abertos. O Ctrl+C
    absorvido continua chegando ao chamador, também quando é o único, depois
    que o bloco saiu sem erro e o `wait` do SDK estourou os 2 s.

    No Windows, sem `SIGSTOP`, o processo sai com o `terminate` do SDK, e só
    os casos em que o Ctrl+C interrompe o `wait` do SDK rodam: o processo segue
    sem `returncode`, e a espera do recolhimento é a do Windows.
    """
    processos = _guarda_os_processos(monkeypatch)
    ctrl_c = ctrl_c_no_bloco or waits_interrompidos
    esperado = pytest.raises(KeyboardInterrupt) if ctrl_c else contextlib.nullcontext()
    chamadas = None
    with socket.socket() as closed_port, _avisos_de_recurso() as avisos:
        closed_port.bind(("127.0.0.1", 0))
        port = closed_port.getsockname()[1]
        config = _use_local_model_provider(monkeypatch, tmp_path, f"http://127.0.0.1:{port}/v1")
        with (
            esperado,
            codex_provider.open_codex_backend(config, _Answer, "Responda: {texto}"),
        ):
            if sys.platform != "win32":
                os.kill(processos[0].pid, signal.SIGSTOP)
            chamadas = _interrompe_os_waits(processos[0], waits_interrompidos)
            if ctrl_c_no_bloco:
                raise KeyboardInterrupt

        (processo,) = processos
        try:
            assert processo.returncode is not None
            if sys.platform != "win32":
                # O zumbi ainda seria filho do pytest à espera do `wait`.
                with pytest.raises(ChildProcessError):
                    os.waitpid(processo.pid, os.WNOHANG)
            assert _pipes_fechados(processo)
            # Cada Ctrl+C simulado caiu num `wait` do fechamento.
            assert chamadas is not None
            assert len(chamadas) >= max(waits_interrompidos, default=0)
        finally:
            # Sem a correção, o app-server segue parado, e o teste o recolhe.
            processo.kill()
            processo.wait(timeout=10)
        del processo
        processos.clear()

    assert avisos == []


@pytest.mark.parametrize(
    ("modulo", "nome", "erro"),
    [
        ("client", "CodexClient._start_reader_thread", RuntimeError),
        ("api", "validate_initialize_metadata", RuntimeError),
        ("api", "validate_initialize_metadata", KeyboardInterrupt),
    ],
    ids=["start", "initialize", "ctrl_c_no_initialize"],
)
def test_falha_na_abertura_recolhe_o_app_server_e_fecha_os_pipes(
    tmp_path, monkeypatch, modulo, nome, erro
):
    """A abertura que falha depois de abrir o app-server o recolhe e fecha os pipes.

    O construtor do `Codex` chama o `close` do SDK quando o `start` ou o
    `initialize` falham, e o `close` fecha só o stdin; o objeto não chega ao
    backend, e stdout e stderr ficariam para o coletor de lixo. A falha do
    `start` é a da thread de leitura, depois do `Popen`; a do `initialize`, a
    da validação dos metadados que o runtime devolve. Um `KeyboardInterrupt`
    durante a abertura passa sem `close`, e o app-server ficaria vivo.
    """
    processos = _guarda_os_processos(monkeypatch)

    def falha(*args):
        mensagem = f"falha simulada em {nome}"
        raise erro(mensagem)

    monkeypatch.setattr(f"openai_codex.{modulo}.{nome}", falha)
    with socket.socket() as closed_port, _avisos_de_recurso() as avisos:
        closed_port.bind(("127.0.0.1", 0))
        port = closed_port.getsockname()[1]
        config = _use_local_model_provider(monkeypatch, tmp_path, f"http://127.0.0.1:{port}/v1")
        with (
            pytest.raises(erro, match="falha simulada"),
            codex_provider.open_codex_backend(config, _Answer, "Responda: {texto}"),
        ):
            pass

        (processo,) = processos
        try:
            assert processo.returncode is not None
            assert _pipes_fechados(processo)
        finally:
            # Sem a correção, o app-server pode seguir vivo, e o teste o recolhe.
            processo.kill()
            processo.wait(timeout=10)
        del processo
        processos.clear()

    assert avisos == []


def test_falha_ao_criar_o_cliente_de_protocolo_sobe_sem_processo(tmp_path, monkeypatch):
    """O cliente de protocolo que falha ao ser criado não deixa o que fechar.

    A falha vem antes do `start`, e o `Codex` ainda não tem `_client`: a
    abertura levanta a mesma falha, sem processo aberto.
    """
    processos = _guarda_os_processos(monkeypatch)

    def cliente_que_falha(**kwargs):
        mensagem = "cliente de protocolo recusado"
        raise RuntimeError(mensagem)

    monkeypatch.setattr(openai_codex.api, "CodexClient", cliente_que_falha)
    with socket.socket() as closed_port:
        closed_port.bind(("127.0.0.1", 0))
        port = closed_port.getsockname()[1]
        config = _use_local_model_provider(monkeypatch, tmp_path, f"http://127.0.0.1:{port}/v1")
        with (
            pytest.raises(RuntimeError, match="cliente de protocolo recusado"),
            codex_provider.open_codex_backend(config, _Answer, "Responda: {texto}"),
        ):
            pass

    assert processos == []


def _eventos_de_resposta(resposta=None):
    """Eventos do modelo que respondem `resposta`, por padrão a que o schema aceita."""
    texto = json.dumps({"resposta": "ok"} if resposta is None else resposta)
    mensagem = {
        "type": "message",
        "role": "assistant",
        "id": "msg_1",
        "content": [{"type": "output_text", "text": texto}],
    }
    uso = {
        "input_tokens": 1,
        "output_tokens": 1,
        "total_tokens": 2,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    }
    return (
        {"type": "response.created", "response": {"id": "resp_1"}},
        {"type": "response.output_item.done", "item": mensagem},
        {"type": "response.completed", "response": {"id": "resp_1", "usage": uso}},
    )


def test_app_server_libera_os_websockets_entre_lotes(tmp_path, monkeypatch):
    """O servidor local só responde. Quem encerra cada conexão é o runtime do Codex."""
    geracoes = []

    async def responder(conexao):
        # O runtime fecha o TCP sem o handshake de encerramento do WebSocket.
        with contextlib.suppress(ConnectionClosed):
            async for pedido in conexao:
                # O prewarm pode abrir uma conexão mesmo na sonda sem turno.
                if json.loads(pedido).get("generate", True):
                    geracoes.append(conexao)
                for evento in _eventos_de_resposta():
                    await conexao.send(json.dumps(evento))

    async def executar():
        async with serve(responder, "127.0.0.1", 0) as servidor:
            porta = servidor.sockets[0].getsockname()[1]
            config = _use_local_model_provider(
                monkeypatch, tmp_path, f"http://127.0.0.1:{porta}/v1", openai=True
            )
            with codex_provider.open_codex_backend(config, _Answer, "{texto}") as backend:
                for lote in range(3):
                    linhas = [f"{lote}-{i}" for i in range(4)]
                    resultados = await asyncio.gather(
                        *(asyncio.to_thread(backend.invoke, texto) for texto in linhas)
                    )
                    assert all(r["data"] == {"resposta": "ok"} for r in resultados)
                    assert all(r["usage"]["total_tokens"] == 2 for r in resultados)
                    # A descarga é assíncrona e deve terminar com o app-server vivo.
                    async with asyncio.timeout(5):
                        await asyncio.gather(*(ws.wait_closed() for ws in servidor.connections))
                    assert not servidor.connections

    asyncio.run(executar())
    assert len(geracoes) == len(set(geracoes)) == 12


def _request_depois_do_prewarm(tmp_path, monkeypatch, slug, effort, overrides):
    """Request do turno que começa com o prewarm da thread já aceito pelo modelo.

    O prewarm e o turno correm entre si, e o `thread_start` do teste só devolve
    a thread depois de o prewarm dela chegar ao servidor. A espera é pelo id da
    thread, porque o prewarm da sonda da abertura pode chegar no mesmo intervalo.
    """
    prewarms = set()
    chegou = threading.Condition()
    turnos = []
    thread_start = openai_codex.Codex.thread_start

    def thread_start_com_prewarm(*args, **kwargs):
        thread = thread_start(*args, **kwargs)
        with chegou:
            assert chegou.wait_for(lambda: thread.id in prewarms, timeout=10), (
                "o runtime não mandou o prewarm da thread"
            )
        return thread

    async def responder(conexao):
        with contextlib.suppress(ConnectionClosed):
            async for mensagem in conexao:
                pedido = json.loads(mensagem)
                if pedido.get("generate", True):
                    turnos.append(pedido)
                else:
                    with chegou:
                        prewarms.add(pedido["prompt_cache_key"])
                        chegou.notify_all()
                for evento in _eventos_de_resposta():
                    await conexao.send(json.dumps(evento))

    def executar_linha(porta):
        run_path = Path(tempfile.mkdtemp(dir=tmp_path))
        config = _use_local_model_provider(
            monkeypatch,
            run_path,
            f"http://127.0.0.1:{porta}/v1",
            model=slug,
            overrides=overrides,
            openai=True,
        )
        config = dataclasses.replace(config, model_kwargs={"effort": effort})
        with codex_provider.open_codex_backend(config, _Answer, "{texto}") as backend:
            monkeypatch.setattr(openai_codex.Codex, "thread_start", thread_start_com_prewarm)
            assert backend.invoke("oi")["data"] == {"resposta": "ok"}

    async def executar():
        async with serve(responder, "127.0.0.1", 0) as servidor:
            porta = servidor.sockets[0].getsockname()[1]
            await asyncio.to_thread(executar_linha, porta)

    try:
        asyncio.run(executar())
    finally:
        monkeypatch.undo()
    (turno,) = turnos
    return turno


def test_prewarm_aceito_nao_troca_o_effort_do_turno(tmp_path, monkeypatch):
    """O turno leva em `reasoning` o effort pedido, também depois do prewarm.

    O prewarm sai com o effort padrão do modelo. Com `reasoning_effort_override`
    ligada, o runtime repete esse effort no turno e põe o pedido num item
    `configuration_update`, só com o provider OpenAI e modelo com
    `supports_reasoning_effort_updates`. O segundo request, com a flag ligada,
    confere que o teste alcança esse ramo e que o override ainda faz diferença
    no runtime fixado.
    """
    modelo = next(
        model for model in _load_bundled_models() if model.get("supports_reasoning_effort_updates")
    )
    padrao = modelo["default_reasoning_level"]
    effort = "high"
    assert padrao != effort

    def efforts(overrides):
        turno = _request_depois_do_prewarm(tmp_path, monkeypatch, modelo["slug"], effort, overrides)
        trocas = [
            item["reasoning"]["effort"]
            for item in turno["input"]
            if item.get("type") == "configuration_update"
        ]
        return turno["reasoning"]["effort"], trocas

    assert efforts(_CODEX_CONFIG_OVERRIDES) == (effort, [])

    flag_on = _without_override("features.reasoning_effort_override=false")
    assert efforts(flag_on) == (padrao, [effort]), (
        "O runtime fixado não troca mais o effort do turno com `reasoning_effort_override` "
        "ligada: confira o que a flag faz agora e, se ela não muda mais o request, tire "
        "`features.reasoning_effort_override=false` de `_CODEX_CONFIG_OVERRIDES`, ponha a "
        "flag em `_REVIEWED_ENABLED_FEATURES` e tire este segundo request."
    )


def _eventos_pelo_texto(pedido):
    """Eventos da resposta do modelo, pelo caminho que o texto da linha pede.

    A `recusa` responde fora do schema; o `erro` falha a resposta, e o turno
    termina `failed`; a `lenta` não responde, e a tentativa estoura o prazo.
    """
    if "lenta-" in pedido:
        return ()
    if "erro-" in pedido:
        erro = {"code": "invalid_prompt", "message": "pedido recusado"}
        return (
            {"type": "response.created", "response": {"id": "resp_1"}},
            {"type": "response.failed", "response": {"id": "resp_1", "error": erro}},
        )
    return _eventos_de_resposta({"outra": 1} if "recusa-" in pedido else None)


def test_app_server_nao_acumula_recursos_entre_lotes(tmp_path, monkeypatch):
    """Sucesso, recusa, turno que falha e prazo estourado não acumulam recursos entre lotes.

    Além das medidas de `confere_recursos_por_lote`, o roteador do SDK não
    guarda notificação, turno nem pedido das tentativas que terminaram, e o
    app-server não segura a conexão com o modelo de uma tentativa encerrada.
    O backend roda fora do loop do servidor, que segue respondendo.
    """

    async def responder(conexao):
        with contextlib.suppress(ConnectionClosed):
            async for pedido in conexao:
                for evento in _eventos_pelo_texto(pedido):
                    await conexao.send(json.dumps(evento))

    def executar_lotes(servidor):
        porta = servidor.sockets[0].getsockname()[1]
        config = _use_local_model_provider(
            monkeypatch, tmp_path, f"http://127.0.0.1:{porta}/v1", openai=True
        )
        config = dataclasses.replace(config, model_kwargs={"effort": "low", "timeout": 2})
        with codex_provider.open_codex_backend(config, _Answer, "{texto}") as backend:
            roteador = backend._client._client._router

            def lote(numero):
                linhas = [
                    f"{caminho}-{numero}-{i}"
                    for caminho in ("ok", "recusa", "erro", "lenta")
                    for i in range(3)
                ]
                # O aviso do turno que falha sai na thread de cada linha, e o filtro
                # do lote, global, vale para todas.
                with (
                    warnings.catch_warnings(),
                    concurrent.futures.ThreadPoolExecutor(len(linhas)) as pool,
                ):
                    warnings.filterwarnings("ignore", "Erro não-recuperável", UserWarning)
                    futuros = {texto: pool.submit(backend.invoke, texto) for texto in linhas}
                for texto, futuro in futuros.items():
                    if texto.startswith("ok"):
                        assert futuro.result()["data"] == {"resposta": "ok"}
                    else:
                        assert isinstance(futuro.exception(), ProviderError), texto

            def extras():
                return {
                    "notificacoes_globais": roteador._global_notifications.qsize(),
                    "turnos": len(roteador._turn_states),
                    "pedidos": len(roteador._response_waiters),
                    "conexoes_com_o_modelo": len(servidor.connections),
                }

            confere_recursos_por_lote(
                lote, marcador=os.fspath(tmp_path), extras=extras, acomodacao=10
            )

    async def executar():
        async with serve(responder, "127.0.0.1", 0) as servidor:
            await asyncio.to_thread(executar_lotes, servidor)

    asyncio.run(executar())


def _evento_sse(evento):
    return f"event: {evento['type']}\ndata: {json.dumps(evento)}\n\n".encode()


class _ProviderQueMorreNoSegundoTurno(BaseHTTPRequestHandler):
    """Provider de modelo local: responde ao primeiro turno e mata o app-server no segundo.

    O pedido do segundo turno chega enquanto a linha espera o stream, e a
    conexão fica aberta até o teste liberá-la, sem resposta. A thread do turno
    derrubado, que o runtime manda no cabeçalho `thread-id`, é anotada antes do
    `kill`.
    """

    processos: list[subprocess.Popen[bytes]]
    pedidos: list[int]
    threads_derrubadas: list[str | None]
    liberado: threading.Event

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        self.pedidos.append(1)
        if len(self.pedidos) > 1:
            self.threads_derrubadas.append(self.headers.get("thread-id"))
            self.processos[0].kill()
            self.liberado.wait(30)
            return
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for evento in _eventos_de_resposta():
            self.wfile.write(_evento_sse(evento))
            self.wfile.flush()

    @override
    def log_message(self, format, *args):
        pass


@dataclasses.dataclass
class _DescargaDaLinhaAbortada:
    """O `thread/unsubscribe` das `threads` que o provider derrubou, visto pelo cliente do protocolo.

    `escrita` liga depois de cada tentativa de escrever o pedido, tenha ela
    passado ou levantado. `soltos` guarda o erro de cada `fail_all` do
    roteador, com a origem: o leitor do stdout, quando a chamada roda na
    thread dele, ou o recolhimento, no fechamento do cliente.
    """

    threads: list[str | None]
    escrita: threading.Event = dataclasses.field(default_factory=threading.Event)
    erro_da_escrita: BaseException | None = None
    erro_do_pedido: BaseException | None = None
    soltos: list[tuple[str, BaseException]] = dataclasses.field(default_factory=list)

    def caminho(self):
        """Diz por qual caminho a descarga terminou.

        A escrita levanta quando o stdin do processo morto já não tem leitor,
        com `BrokenPipeError`, ou `OSError(EINVAL)` no Windows, e o pedido nem
        espera resposta. Quando ela passa, a resposta não vem, e o pedido sai
        pelo `fail_all` que acordou a espera: o do recolhimento, quando ela foi
        registrada depois do `fail_all` do leitor do stdout, ou o do leitor,
        quando foi registrada antes.
        """
        if self.erro_da_escrita is not None:
            return "escrita_levantou"
        for origem, erro in self.soltos:
            if erro is self.erro_do_pedido:
                return f"fail_all_do_{origem}"
        return f"outro: {self.erro_do_pedido!r}"

    def instala(self, monkeypatch, cliente_do_protocolo):
        escreve = cliente_do_protocolo._write_message
        pede = cliente_do_protocolo.request
        roteador = cliente_do_protocolo._router
        solta = roteador.fail_all

        def escreve_e_registra(mensagem):
            da_descarga = (
                mensagem.get("method") == "thread/unsubscribe"
                and mensagem["params"]["threadId"] in self.threads
            )
            try:
                escreve(mensagem)
            except BaseException as erro:
                if da_descarga:
                    self.erro_da_escrita = erro
                raise
            finally:
                if da_descarga:
                    self.escrita.set()

        def pede_e_registra(metodo, params, **kwargs):
            try:
                return pede(metodo, params, **kwargs)
            except BaseException as erro:
                if metodo == "thread/unsubscribe" and params["threadId"] in self.threads:
                    self.erro_do_pedido = erro
                raise

        def solta_e_registra(erro):
            leitor = threading.current_thread() is cliente_do_protocolo._reader_thread
            self.soltos.append(("leitor" if leitor else "recolhimento", erro))
            solta(erro)

        monkeypatch.setattr(cliente_do_protocolo, "_write_message", escreve_e_registra)
        monkeypatch.setattr(cliente_do_protocolo, "request", pede_e_registra)
        monkeypatch.setattr(roteador, "fail_all", solta_e_registra)


def test_app_server_que_morre_no_turno_devolve_as_linhas_processadas(
    tmp_path, monkeypatch, record_property
):
    """O app-server que morre no meio de um turno não derruba `dataframeit()`.

    A linha em curso aborta, e o `thread/unsubscribe` dela em geral fica no
    buffer do stdin do processo morto. O `close` do SDK descarrega o buffer ao
    fechar o stdin e levanta `BrokenPipeError`, ou `OSError(EINVAL)` no
    Windows, antes do `terminate`. Os pipes de saída fecham mesmo assim, e a
    falha do fechamento não substitui o resultado: a primeira linha sai
    processada, e a abortada e a seguinte, sem status. Quando o processo
    ainda aceita a escrita enquanto termina, o pedido espera uma resposta que
    não vem, e o fechamento o acorda: a descarga termina nos dois casos.

    O pedido de descarga sai numa thread daemon, que pode chegar ao stdin
    depois do fechamento. O teste espera essa escrita e o fim das threads de
    leitura antes do fechamento, para que o caso não dependa da corrida. A
    descarga esperada é reconhecida pela thread do turno que o provider
    derrubou, que ele anota antes do `kill`. A hora em que cada descarga começa
    não a distingue: a da linha abortada pode começar antes de o handler do
    provider voltar a rodar depois do `kill`, e a da primeira linha pode
    atrasar até depois dele.

    O caminho por que a descarga da linha abortada terminou vai ao relatório
    JUnit na propriedade `caminho_da_descarga`, com os valores de
    `_DescargaDaLinhaAbortada.caminho`. Ele depende da ordem entre a morte do
    processo e a escrita, que o teste não controla, e o teste passa em todos.
    O job `codex-windows` roda o teste 20 vezes e conta os caminhos.
    """
    handler = type(
        "Handler",
        (_ProviderQueMorreNoSegundoTurno,),
        {
            "processos": [],
            "pedidos": [],
            "threads_derrubadas": [],
            "liberado": threading.Event(),
        },
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    config = _use_local_model_provider(
        monkeypatch, tmp_path, f"http://127.0.0.1:{server.server_address[1]}/v1"
    )

    abre_backend = codex_provider.open_codex_backend

    descarga = _DescargaDaLinhaAbortada(handler.threads_derrubadas)

    @contextlib.contextmanager
    def guarda_o_processo(*args, **kwargs):
        with abre_backend(*args, **kwargs) as backend:
            handler.processos.append(backend._client._client._proc)
            descarga.instala(monkeypatch, backend._client._client)
            yield backend

    descarga_feita = threading.Event()
    descarrega = codex_provider._unsubscribe_quietly

    def descarrega_e_avisa(client, thread_id):
        descarrega(client, thread_id)
        if thread_id in handler.threads_derrubadas:
            descarga_feita.set()

    fecha = codex_provider._close_client

    def fecha_depois_da_escrita(client):
        assert descarga.escrita.wait(30), "a linha abortada não pediu a descarga da thread"
        client._client._reader_thread.join(30)
        client._client._stderr_thread.join(30)
        fecha(client)

    monkeypatch.setattr(codex_provider, "open_codex_backend", guarda_o_processo)
    monkeypatch.setattr(codex_provider, "_unsubscribe_quietly", descarrega_e_avisa)
    monkeypatch.setattr(codex_provider, "_close_client", fecha_depois_da_escrita)

    try:
        with pytest.warns(UserWarning, match="Execução interrompida.*app-server do Codex encerrou"):
            resultado = dataframeit(
                pd.DataFrame({"texto": ["a", "b", "c"]}),
                _Answer,
                "Responda: {texto}",
                provider="codex",
                model=config.model,
                model_kwargs={"effort": "low"},
                max_retries=1,
            )
    finally:
        handler.liberado.set()
        server.shutdown()
        server.server_close()

    (processo,) = handler.processos
    assert descarga_feita.wait(30), "a descarga da linha abortada ficou presa"
    record_property("caminho_da_descarga", descarga.caminho())
    assert _pipes_fechados(processo)
    assert resultado["_dataframeit_status"].tolist() == ["processed", None, None]
    assert resultado["resposta"].tolist() == ["ok", None, None]
    assert len(handler.pedidos) == 2
    assert processo.wait(timeout=10) is not None


def test_connection_failure_fails_turn_as_transient(tmp_path, monkeypatch):
    """Sem conexão com o endpoint do modelo, a tentativa falha como transitória.

    Com `unbounded_connection_retries` ligada, o runtime repete a conexão sem
    limite e o turno não termina. Desligada, o turno falha em poucos segundos e
    a nova tentativa fica com o `retry_with_backoff`. O turno roda em outra
    thread, com prazo, para que a regressão falhe o teste em vez de prender a
    suíte; ao sair, o backend encerra o app-server e solta a thread.
    """
    deadline = 30
    outcome = {}

    def invoke_row(backend):
        try:
            backend.invoke("oi")
        except Exception as err:  # noqa: BLE001 (o erro é conferido fora da thread)
            outcome["error"] = err

    # Reserva a porta durante a subida do backend e fecha logo antes do turno:
    # sem listener, a conexão é recusada na hora em qualquer SO (no macOS,
    # manter o socket `bind` aberto sem `listen` faz o kernel descartar o SYN
    # até estourar o timeout da conexão).
    with socket.socket() as closed_port:
        closed_port.bind(("127.0.0.1", 0))
        port = closed_port.getsockname()[1]
        config = _use_local_model_provider(monkeypatch, tmp_path, f"http://127.0.0.1:{port}/v1")
        with codex_provider.open_codex_backend(config, _Answer, "Responda: {texto}") as backend:
            closed_port.close()
            worker = threading.Thread(target=invoke_row, args=(backend,), daemon=True)
            worker.start()
            worker.join(deadline)
            assert not worker.is_alive(), f"o turno não terminou em {deadline}s"

    assert isinstance(outcome.get("error"), ProviderTransientError)
    assert str(outcome["error"]).startswith("Turno Codex falhou:")


@pytest.mark.skipif(sys.platform == "win32", reason="SIGSTOP só existe em POSIX")
def test_app_server_that_stops_answering_is_closed_and_aborts(tmp_path, monkeypatch):
    """O app-server parado sem encerrar é derrubado pelo prazo da tentativa.

    Com `SIGSTOP`, o processo continua vivo e o stdout aberto, e o pedido
    `thread/start` espera na fila do SDK, que não tem timeout. O relógio da
    tentativa encerra o app-server, o leitor do stdout acorda o pedido, e a
    linha aborta em vez de repetir no mesmo app-server. A linha roda em outra
    thread, com prazo, para que a regressão falhe o teste em vez de prender a
    suíte.
    """
    deadline = 30
    outcome = {}

    def invoke_row(backend):
        try:
            backend.invoke("oi")
        except Exception as err:  # noqa: BLE001 (o erro é conferido fora da thread)
            outcome["error"] = err

    with socket.socket() as closed_port:
        closed_port.bind(("127.0.0.1", 0))
        port = closed_port.getsockname()[1]
        config = _use_local_model_provider(monkeypatch, tmp_path, f"http://127.0.0.1:{port}/v1")
        config = dataclasses.replace(config, model_kwargs={"effort": "low", "timeout": 1})
        with codex_provider.open_codex_backend(config, _Answer, "Responda: {texto}") as backend:
            process = backend._client._client._proc
            assert process is not None
            os.kill(process.pid, signal.SIGSTOP)
            try:
                start = time.monotonic()
                worker = threading.Thread(target=invoke_row, args=(backend,), daemon=True)
                worker.start()
                worker.join(deadline)
                assert not worker.is_alive(), f"a linha não terminou em {deadline}s"
                elapsed = time.monotonic() - start
                assert _espera_pipes_fechados(process)
            finally:
                # O relógio pode estar colhendo o processo em outra thread.
                with contextlib.suppress(ProcessLookupError):
                    os.kill(process.pid, signal.SIGCONT)

    assert isinstance(outcome.get("error"), ProviderAbortError)
    assert "não respondeu a thread/start no prazo de 1 s" in str(outcome["error"])
    assert process.wait(timeout=10) is not None
    assert elapsed < deadline


@pytest.mark.skipif(sys.platform == "win32", reason="SIGSTOP só existe em POSIX")
def test_turn_start_blocked_writing_to_stopped_app_server_aborts(tmp_path, monkeypatch):
    """A linha presa escrevendo o `turn/start` num app-server parado é solta.

    O app-server para logo depois de responder ao `thread/start`, e o prompt do
    turno é maior que o buffer do pipe, então a escrita bloqueia segurando a
    trava do buffer. O `close` do SDK fecha o stdin antes de sinalizar o
    processo e esperaria essa trava para sempre; o relógio mata o processo
    antes, o que quebra o pipe e solta a escrita.
    """
    deadline = 30
    outcome = {}

    def invoke_row(backend):
        try:
            backend.invoke("x" * 300_000)
        except Exception as err:  # noqa: BLE001 (o erro é conferido fora da thread)
            outcome["error"] = err

    with socket.socket() as closed_port:
        closed_port.bind(("127.0.0.1", 0))
        port = closed_port.getsockname()[1]
        config = _use_local_model_provider(monkeypatch, tmp_path, f"http://127.0.0.1:{port}/v1")
        config = dataclasses.replace(config, model_kwargs={"effort": "low", "timeout": 1})
        with codex_provider.open_codex_backend(config, _Answer, "Responda: {texto}") as backend:
            process = backend._client._client._proc
            assert process is not None
            thread_start = backend._client.thread_start

            def stop_after_thread_start(**kwargs):
                thread = thread_start(**kwargs)
                os.kill(process.pid, signal.SIGSTOP)
                return thread

            monkeypatch.setattr(backend._client, "thread_start", stop_after_thread_start)
            try:
                worker = threading.Thread(target=invoke_row, args=(backend,), daemon=True)
                worker.start()
                worker.join(deadline)
                assert not worker.is_alive(), f"a linha não terminou em {deadline}s"
                assert _espera_pipes_fechados(process)
            finally:
                # O relógio pode estar colhendo o processo em outra thread.
                with contextlib.suppress(ProcessLookupError):
                    os.kill(process.pid, signal.SIGCONT)

    assert isinstance(outcome.get("error"), ProviderAbortError)
    assert "não respondeu a turn/start no prazo de 1 s" in str(outcome["error"])
    assert process.wait(timeout=10) is not None


def _fake_jwt(**claims):
    """JWT sem assinatura com os campos que o runtime lê da conta do ChatGPT."""
    payload = {
        "exp": int(time.time()) + 3600,
        "email": "teste@exemplo.invalid",
        "https://api.openai.com/auth": {
            "chatgpt_plan_type": "plus",
            "chatgpt_account_id": "conta",
            "chatgpt_user_id": "usuario",
        },
        **claims,
    }
    header, body = (
        base64.urlsafe_b64encode(json.dumps(part).encode()).rstrip(b"=").decode()
        for part in ({"alg": "none"}, payload)
    )
    return f"{header}.{body}.assinatura"


class _TokenServer(BaseHTTPRequestHandler):
    """Endpoint de renovação local; os demais caminhos respondem 404."""

    @override
    def log_message(self, format, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        tokens = {"id_token": _fake_jwt(), "access_token": _fake_jwt(n=2), "refresh_token": "novo"}
        self._reply(200, json.dumps(tokens).encode())

    def do_GET(self):
        self._reply(404, b"")

    def _reply(self, status, body):
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_renewed_token_reaches_the_original_auth_file(tmp_path, monkeypatch):
    """O token que o runtime renova no home isolado volta ao `auth.json` de origem.

    O servidor troca o refresh token antes de o runtime gravá-lo: se a gravação é
    recusada, como com hard link, o login se perde.
    """
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    source_home = tmp_path / "source-home"
    source_home.mkdir()
    source_auth = source_home / "auth.json"
    tokens = {
        "id_token": _fake_jwt(),
        "access_token": _fake_jwt(),
        "refresh_token": "velho",
        "account_id": "conta",
    }
    source_auth.write_text(
        json.dumps(
            {"auth_mode": "chatgpt", "tokens": tokens, "last_refresh": "2099-01-01T00:00:00Z"}
        )
    )
    source_auth.chmod(0o600)
    monkeypatch.setenv("CODEX_HOME", os.fspath(source_home))

    server = ThreadingHTTPServer(("127.0.0.1", 0), _TokenServer)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with codex_provider._isolated_runtime() as (workspace, codex_home):
            env = {
                "CODEX_HOME": os.fspath(codex_home),
                "CODEX_SQLITE_HOME": os.fspath(codex_home),
                "HOME": os.fspath(codex_home),
                "CODEX_REFRESH_TOKEN_URL_OVERRIDE": f"{url}/oauth/token",
            }
            config = openai_codex.CodexConfig(
                cwd=os.fspath(workspace),
                env=env,
                config_overrides=(*_CODEX_CONFIG_OVERRIDES, f'chatgpt_base_url="{url}"'),
            )
            client = codex_provider._open_client(config)
            try:
                # A leitura da conta falha depois da renovação, porque o servidor
                # local só atende o endpoint do token.
                with contextlib.suppress(Exception):
                    client.account(refresh_token=True)
            finally:
                codex_provider._close_client(client)
    finally:
        server.shutdown()
        server.server_close()

    assert json.loads(source_auth.read_text())["tokens"]["refresh_token"] == "novo"  # noqa: S105 (token fictício)
    assert source_auth.stat().st_nlink == 1
