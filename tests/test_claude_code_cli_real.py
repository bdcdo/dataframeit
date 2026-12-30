"""O pedido que o CLI do `claude-agent-sdk` instalado manda à API, num servidor local.

O número de pedidos por linha, a posição dos marcadores de cache e a leitura do
texto da linha são do CLI, e uma versão nova dele pode mudá-los sem mudar o SDK.
"""

import http.server
import json
import os
import threading

import pytest
from auxiliares_de_busca import config_de_teste
from pydantic import BaseModel
from typing_extensions import override

from dataframeit.claude_code import call_claude_code

pytest.importorskip("claude_agent_sdk")
from claude_agent_sdk._cli_version import __cli_version__


class _Resposta(BaseModel):
    categoria: str


_REGRAS = "\n".join(f"{i} = Trabalhadores qualificados do grupo {i}" for i in range(100))
_PROMPT = f"Classifique a ocupação.\n{_REGRAS}\nOcupação a classificar:\n{{texto}}"


def _eventos(modelo):
    """A resposta da Messages API em streaming, com o JSON da linha."""
    uso = {"input_tokens": 10, "output_tokens": 5}
    mensagem = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": modelo,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": uso,
    }
    texto = {"type": "text_delta", "text": '{"categoria": "ok"}'}
    fim = {"stop_reason": "end_turn", "stop_sequence": None}
    eventos = [
        {"type": "message_start", "message": mensagem},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": texto},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": fim, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in eventos).encode()


@pytest.fixture
def pedidos(tmp_path, monkeypatch):
    """Aponta o CLI para um servidor local e devolve os corpos que ele recebe.

    O servidor também é o proxy do CLI, e recusa o que iria para a internet.
    """
    corpos = []

    class Api(http.server.BaseHTTPRequestHandler):
        def _responde(self):
            corpo = self.rfile.read(int(self.headers.get("content-length") or 0))
            if self.command != "POST" or not self.path.startswith("/v1/messages?"):
                self.send_error(404)
                return
            pedido = json.loads(corpo)
            corpos.append(pedido)
            resposta = _eventos(pedido["model"])
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(resposta)))
            self.end_headers()
            self.wfile.write(resposta)

        do_GET = do_HEAD = do_POST = do_CONNECT = _responde  # noqa: N815 (nomes do http.server)

        @override
        def log_message(self, format, *args):
            pass

    for variavel in list(os.environ):
        if variavel.startswith(("ANTHROPIC", "CLAUDE", "DISABLE_PROMPT_CACHING")):
            monkeypatch.delenv(variavel)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Api) as servidor:
        url = f"http://127.0.0.1:{servidor.server_port}"
        for variavel in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            monkeypatch.setenv(variavel, url)
        for variavel in ("NO_PROXY", "no_proxy"):
            monkeypatch.setenv(variavel, "127.0.0.1")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
        thread = threading.Thread(target=servidor.serve_forever, args=(0.01,))
        thread.start()
        yield corpos
        servidor.shutdown()
        thread.join()


def _blocos(pedido):
    """Os blocos do pedido na ordem em que o cache da API casa o prefixo."""
    blocos = list(pedido["system"])
    for mensagem in pedido["messages"]:
        conteudo = mensagem["content"]
        if isinstance(conteudo, str):
            conteudo = [{"type": "text", "text": conteudo}]
        blocos += conteudo
    return blocos


@pytest.mark.parametrize(
    "credencial", ["ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"], ids=["chave", "assinatura"]
)
def test_cada_linha_faz_um_pedido_com_a_parte_fixa_no_cache(pedidos, monkeypatch, credencial):
    monkeypatch.setenv(credencial, "sk-ant-falsa")
    config = config_de_teste(provider="claude_code", model="sonnet", max_retries=1)
    linha = "/help pedreiro"

    resultado = call_claude_code(linha, _Resposta, _PROMPT, config)

    assert resultado["data"] == {"categoria": "ok"}
    # Um pedido só: o CLI não pede título para a sessão.
    [pedido] = pedidos
    blocos = _blocos(pedido)
    textos = [bloco["text"] for bloco in blocos]
    fixa = next(i for i, texto in enumerate(textos) if texto.startswith("Classifique a ocupação."))
    assert textos[fixa] + textos[fixa + 1] == _PROMPT.replace("{texto}", linha)
    assert linha not in "".join(textos[: fixa + 1])
    # A API recusa o quinto marcador, e o de 1 hora depois de um de 5 minutos.
    marcadores = [bloco["cache_control"] for bloco in blocos if "cache_control" in bloco]
    assert blocos[fixa]["cache_control"] == {"type": "ephemeral"}
    assert len(marcadores) <= 4
    assert all(marcador.get("ttl", "5m") == "5m" for marcador in marcadores)


@pytest.mark.skipif(
    tuple(map(int, __cli_version__.split("."))) < (2, 1, 248),
    reason="o CLI anterior ao 2.1.248 ignora o client_composed",
)
@pytest.mark.parametrize("prompt", [_PROMPT, "{texto}"], ids=["parte_fixa", "so_o_texto"])
def test_caminho_no_texto_da_linha_nao_anexa_o_arquivo(pedidos, monkeypatch, tmp_path, prompt):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-falsa")
    arquivo = tmp_path / "particular.txt"
    arquivo.write_text("conteúdo do arquivo local")
    config = config_de_teste(provider="claude_code", model="sonnet", max_retries=1)

    call_claude_code(f"/help veja @{arquivo} agora", _Resposta, prompt, config)

    [pedido] = pedidos
    texto = "".join(bloco["text"] for bloco in _blocos(pedido))
    assert f"/help veja @{arquivo} agora" in texto
    assert "conteúdo do arquivo local" not in texto
