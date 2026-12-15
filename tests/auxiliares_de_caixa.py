"""Auxiliares dos testes das caixas de erro: a largura exibida e o erro HTTP falso."""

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
