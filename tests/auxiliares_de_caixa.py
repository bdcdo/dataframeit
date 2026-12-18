"""Auxiliares dos testes de erro: a largura exibida, o erro HTTP falso e a resposta do SDK."""

import importlib
import unicodedata
from types import SimpleNamespace


def largura_exibida(texto: str) -> int:
    """Colunas que o texto ocupa no terminal: largo e cheio contam 2, marca combinante 0."""

    def colunas(char: str) -> int:
        if unicodedata.category(char) in {"Mn", "Me", "Cf", "Cc"}:
            return 0
        return 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1

    return sum(map(colunas, texto))


def assert_moldura_de_80(caixa: str) -> None:
    """A caixa abre e fecha a moldura, e toda linha tem 80 colunas exibidas."""
    linhas = caixa.splitlines()
    assert linhas[0].startswith("╔")
    assert linhas[-1].startswith("╚")
    assert all(linha.startswith(("║", "╔", "╠", "╚")) for linha in linhas)
    assert {largura_exibida(linha) for linha in linhas} == {80}, caixa


class ErroHttp(Exception):
    """Erro de SDK com status e, com host, o pedido HTTP, como os do SDK da Anthropic."""

    def __init__(self, status: int | None, texto: str = "", host: str | None = None) -> None:
        super().__init__(texto or f"Error code: {status}")
        self.status_code = status
        if host is not None:
            self.request = SimpleNamespace(url=SimpleNamespace(host=host))


def resposta_http(sdk, status):
    """Resposta HTTP da biblioteca que o SDK usa: httpx2 nas versões novas, httpx nas antigas.

    Os SDKs copiam a resposta e o pedido e percorrem os redirecionamentos ao
    montar a exceção, o que um Mock não aguenta.
    """
    modulo = importlib.import_module(f"{sdk.__name__}._exceptions")
    http = getattr(modulo, "httpx2", None) or modulo.httpx
    return http.Response(status, request=http.Request("POST", "https://api.example.com/v1"))
