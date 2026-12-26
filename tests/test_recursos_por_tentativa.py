"""Recursos que os backends de CLI abrem por tentativa, com CLIs falsos de verdade.

Cada lote passa pelos mesmos caminhos (sucesso, resposta recusada, erro do CLI
e, no Antigravity, prazo estourado), e o uso de recursos do último lote não
pode passar do primeiro (`confere_recursos_por_lote`). O Codex tem a mesma
guarda em `test_codex_runtime.py`, com o runtime empacotado.
"""

import concurrent.futures
import contextlib
import functools
import os
import signal
import sys
import warnings
from pathlib import Path

import pytest
from auxiliares_de_busca import config_de_teste
from auxiliares_de_recursos import confere_recursos_por_lote
from pydantic import BaseModel

from dataframeit import antigravity as agy
from dataframeit.errors import ProviderError

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="os CLIs falsos são scripts com shebang"
)

_CAMINHOS = ("ok", "recusa", "erro")


class _Resposta(BaseModel):
    resposta: str


def _instala_cli(pasta: Path, nome: str, corpo: str) -> Path:
    """Grava o script do CLI falso, que roda no interpretador da suíte."""
    caminho = pasta / nome
    caminho.write_text(f"#!{sys.executable}\n{corpo}", encoding="utf-8")
    caminho.chmod(0o755)
    return caminho


def _confere(invocar, pasta: Path, caminhos: tuple[str, ...]) -> None:
    """Roda a guarda com lotes de uma linha por caminho, em paralelo.

    Só a linha `ok` sai com resposta; as demais falham depois do aviso de cada
    nova tentativa.
    """

    def lote(numero):
        with (
            warnings.catch_warnings(),
            concurrent.futures.ThreadPoolExecutor(len(caminhos)) as pool,
        ):
            warnings.filterwarnings("ignore", "Tentativa 1/2 falhou", UserWarning)
            futuros = {c: pool.submit(invocar, f"{c}-{numero}") for c in caminhos}
        for caminho, futuro in futuros.items():
            if caminho == "ok":
                assert futuro.result()["data"] == {"resposta": "ok"}
            else:
                assert isinstance(futuro.exception(), ProviderError), caminho

    confere_recursos_por_lote(lote, marcador=os.fspath(pasta))


# --- Antigravity ---------------------------------------------------------------

# Lê a mensagem do stdin e responde pelo caminho que o texto da linha pede. Na
# `lenta`, dorme além do prazo; na `neta`, antes disso abre um neto que dorme e
# anota o pid dele, como faria um CLI que abre subprocessos.
_AGY = """
import json, os, subprocess, sys, time

if sys.argv[1:] == ["login", "--status"]:
    sys.exit(0)
prompt = json.loads(sys.stdin.readline())["message"]["content"]
pasta = os.path.dirname(os.path.abspath(__file__))
if "neta-" in prompt:
    neto = subprocess.Popen([sys.executable, os.path.join(pasta, "neto.py")])
    with open(os.path.join(pasta, "netos.txt"), "a") as netos:
        netos.write(f"{neto.pid}\\n")
if "lenta-" in prompt or "neta-" in prompt:
    time.sleep(60)
if "erro-" in prompt:
    print(json.dumps({"event": "result", "result": {"status": "ERROR", "error": "falhou"}}))
    sys.exit(1)
resposta = {"resposta": "ok"} if "ok-" in prompt else {"outra": 1}
print(json.dumps({"event": "result", "result": {"status": "SUCCESS", "structured_output": resposta}}))
"""
_NETO = "import time\ntime.sleep(60)\n"


@pytest.fixture
def agy_falso(tmp_path, monkeypatch):
    cli = _instala_cli(tmp_path, "agy", _AGY)
    _instala_cli(tmp_path, "neto.py", _NETO)
    monkeypatch.setenv(agy.CLI_ENV_VAR, os.fspath(cli))
    yield tmp_path
    netos = tmp_path / "netos.txt"
    if netos.exists():
        for pid in netos.read_text().split():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid), signal.SIGKILL)


def _lotes_do_agy(pasta: Path, caminhos: tuple[str, ...]):
    """Roda os lotes com 1 s de prazo, e 0,2 s na `lenta`.

    A `lenta` estoura qualquer prazo. As demais precisam de folga para o CLI
    falso subir, e a `neta`, também para abrir o neto antes do `kill`.
    """

    def invocador(prazo: float):
        config = config_de_teste(
            provider="antigravity", max_retries=2, model_kwargs={"timeout": prazo}
        )
        return agy.antigravity_backend(config, _Resposta, "{texto}")

    normal, curto = invocador(1), invocador(0.2)
    _confere(lambda t: (curto if t.startswith("lenta-") else normal)(t), pasta, caminhos)


def test_antigravity_nao_acumula_recursos_entre_lotes(agy_falso):
    _lotes_do_agy(agy_falso, (*_CAMINHOS, "lenta"))


@pytest.mark.xfail(
    strict=True,
    reason="limite conhecido: no prazo estourado, o `subprocess.run` mata só o CLI",
)
def test_antigravity_no_prazo_estourado_deixa_os_netos_do_cli(agy_falso):
    """O neto que o CLI abre sobrevive ao `kill` do prazo e fica órfão.

    Não se sabe se o `agy` abre subprocessos ao responder (ver "Recursos por
    tentativa", no `CONTRIBUTING.md`). Se passar a matar o grupo de processos,
    este teste passa e o `xfail` estrito o reprova.
    """
    _lotes_do_agy(agy_falso, ("neta",))


# --- Claude Code ---------------------------------------------------------------

# Fala o protocolo de controle do `claude-agent-sdk` pelo stdin e stdout: responde
# ao `initialize` e, para a mensagem do usuário, devolve o texto e o resultado
# pelo caminho que o texto da linha pede.
_CLAUDE = """
import json, sys

def envia(mensagem):
    sys.stdout.write(json.dumps(mensagem) + "\\n")
    sys.stdout.flush()

for linha in sys.stdin:
    mensagem = json.loads(linha)
    if mensagem.get("type") == "control_request":
        envia({"type": "control_response", "response": {
            "subtype": "success", "request_id": mensagem["request_id"], "response": {}}})
    elif mensagem.get("type") == "user":
        prompt = json.dumps(mensagem)
        texto = '{"resposta": "ok"}' if "ok-" in prompt else "sem JSON"
        envia({"type": "assistant", "message": {
            "role": "assistant", "model": "m", "content": [{"type": "text", "text": texto}]}})
        erro = "erro-" in prompt
        envia({"type": "result", "subtype": "success", "duration_ms": 1, "duration_api_ms": 1,
               "is_error": erro, "api_error_status": 500 if erro else None, "num_turns": 1,
               "session_id": "s", "total_cost_usd": 0.001,
               "usage": {"input_tokens": 1, "output_tokens": 1}})
        sys.exit(1 if erro else 0)
"""


def test_claude_code_nao_acumula_recursos_entre_lotes(tmp_path, monkeypatch):
    sdk = pytest.importorskip("claude_agent_sdk")
    from dataframeit.claude_code import call_claude_code  # noqa: PLC0415 (extra claude-code)

    cli = _instala_cli(tmp_path, "claude", _CLAUDE)
    monkeypatch.setattr(
        sdk, "ClaudeAgentOptions", functools.partial(sdk.ClaudeAgentOptions, cli_path=cli)
    )
    monkeypatch.setenv("CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK", "1")
    config = config_de_teste(provider="claude_code", max_retries=2)
    invocar = functools.partial(
        call_claude_code, pydantic_model=_Resposta, user_prompt="{texto}", config=config
    )
    _confere(invocar, tmp_path, _CAMINHOS)
