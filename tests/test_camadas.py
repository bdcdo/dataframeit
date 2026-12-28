"""Guarda das camadas de `src/dataframeit`: todo import entre módulos aponta para baixo, sem ciclo."""

from __future__ import annotations

import ast
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from collections.abc import Set as AbstractSet

_PACOTE = Path(__file__).resolve().parent.parent / "src" / "dataframeit"

# De baixo para cima. Um módulo importa das camadas abaixo da sua e, na própria
# camada, de quem não o importa de volta. O pacote leva o nome da pasta, e o do
# topo, `__init__`. Módulo novo entra aqui antes de ser escrito.
_CAMADAS = (
    {"_checkpoint_csv", "_checkpoint_xlsx", "_exceptions", "_worker_pool", "utils"},
    {"search", "search.base", "search.exa_provider", "search.tavily_provider"},
    {"errors"},
    {"conditional", "llm"},
    {"_checkpoint_signature", "agent", "antigravity", "claude_code", "codex"},
    {"core"},
    {"batch"},
    {"__init__"},
)

# A condição do bloco que só o checker de tipos lê.
_SO_PARA_TIPOS = frozenset({"TYPE_CHECKING", "typing.TYPE_CHECKING"})


def _nome(partes: Sequence[str]) -> str:
    """Nome do módulo no pacote: `("search", "base")` é `search.base`, e `()`, o `__init__` do topo."""
    return ".".join(partes) or "__init__"


def _imports(no: ast.AST) -> Iterator[ast.Import | ast.ImportFrom]:
    """Os imports de qualquer nível, também dentro de função, menos os sob `TYPE_CHECKING`."""
    for filho in ast.iter_child_nodes(no):
        if isinstance(filho, (ast.Import, ast.ImportFrom)):
            yield filho
        elif isinstance(filho, ast.If) and ast.unparse(filho.test) in _SO_PARA_TIPOS:
            yield from _imports(ast.Module(body=filho.orelse, type_ignores=[]))
        else:
            yield from _imports(filho)


def _grafo(pacote: Path) -> dict[str, dict[str, int]]:
    """Para cada módulo do pacote, os módulos do pacote que ele importa e a linha do import."""
    arquivos = {}
    for arquivo in sorted(pacote.rglob("*.py")):
        partes = arquivo.relative_to(pacote).with_suffix("").parts
        arquivos[_nome(partes[:-1] if partes[-1] == "__init__" else partes)] = arquivo

    grafo: dict[str, dict[str, int]] = {}
    for modulo, arquivo in arquivos.items():
        importados = grafo[modulo] = {}
        pasta = arquivo.relative_to(pacote.parent).parent.parts
        for no in _imports(ast.parse(arquivo.read_text(encoding="utf-8"), str(arquivo))):
            if isinstance(no, ast.Import):
                caminhos = [tuple(apelido.name.split(".")) for apelido in no.names]
            else:
                # Cada ponto depois do primeiro sobe uma pasta.
                base = pasta[: len(pasta) - no.level + 1] if no.level else ()
                base += tuple(no.module.split(".")) if no.module is not None else ()
                # `from .search import base` importa o módulo `search.base`; o nome
                # que não é módulo sai do `__init__` de `search`.
                caminhos = [
                    (*base, apelido.name) if _nome((*base, apelido.name)[1:]) in arquivos else base
                    for apelido in no.names
                ]
            for topo, *resto in caminhos:
                if topo == pacote.name:
                    importados.setdefault(_nome(resto), no.lineno)
    return grafo


def _problemas(
    grafo: Mapping[str, Mapping[str, int]], camadas: Sequence[AbstractSet[str]]
) -> list[str]:
    """O que o grafo tem de errado contra as camadas declaradas; vazio quando nada."""
    camada_de = {modulo: nivel for nivel, camada in enumerate(camadas) for modulo in camada}
    problemas = [f"{modulo}: sem camada declarada" for modulo in grafo.keys() - camada_de.keys()]
    problemas += [
        f"{modulo}: declarado e sem arquivo" for modulo in camada_de.keys() - grafo.keys()
    ]
    problemas += [
        f"{modulo}:{linha} importa {importado}, de camada acima"
        for modulo, importados in grafo.items()
        for importado, linha in importados.items()
        if camada_de.get(modulo, len(camadas)) < camada_de.get(importado, -1)
    ]
    try:
        TopologicalSorter(grafo).prepare()
    except CycleError as erro:
        problemas.append(f"ciclo: {' <- '.join(erro.args[1])}")
    return sorted(problemas)


def test_imports_do_pacote_seguem_as_camadas():
    assert _problemas(_grafo(_PACOTE), _CAMADAS) == [], (
        "Veja 'Camadas dos módulos' no CONTRIBUTING.md."
    )


@pytest.mark.parametrize(
    ("arquivos", "esperado"),
    [
        pytest.param({"baixo.py": "", "alto.py": "from .baixo import x"}, [], id="para-baixo"),
        pytest.param(
            {"baixo.py": "import os\nfrom .alto import x", "alto.py": ""},
            ["baixo:2 importa alto, de camada acima"],
            id="inversao-no-topo",
        ),
        pytest.param(
            {"baixo.py": "def f():\n    from pacote.alto import x", "alto.py": ""},
            ["baixo:2 importa alto, de camada acima"],
            id="inversao-dentro-de-funcao",
        ),
        pytest.param(
            {"baixo.py": "import pacote.alto as a", "alto.py": ""},
            ["baixo:1 importa alto, de camada acima"],
            id="inversao-por-import-absoluto",
        ),
        pytest.param(
            {"baixo.py": "from . import alto, x", "alto.py": ""},
            [
                "baixo:1 importa __init__, de camada acima",
                "baixo:1 importa alto, de camada acima",
            ],
            id="inversao-pelo-pacote",
        ),
        pytest.param(
            {
                "baixo.py": "",
                "alto.py": "from .sub import a",
                "sub/a.py": "def f():\n    from . import b",
                "sub/b.py": "from ..baixo import x\nfrom .a import y",
            },
            ["ciclo: sub.a <- sub.b <- sub.a"],
            id="ciclo-na-mesma-camada-dentro-de-funcao",
        ),
        pytest.param(
            {
                "baixo.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from .alto import x",
                "alto.py": "",
            },
            [],
            id="so-para-tipos",
        ),
        pytest.param(
            {
                "baixo.py": "import typing\nif typing.TYPE_CHECKING:\n    pass\nelse:\n    from .alto import x",
                "alto.py": "",
            },
            ["baixo:5 importa alto, de camada acima"],
            id="ramo-que-roda-do-type-checking",
        ),
        pytest.param(
            {
                "baixo.py": "from typing import TYPE_CHECKING\nif not TYPE_CHECKING:\n    from .alto import x",
                "alto.py": "",
            },
            ["baixo:3 importa alto, de camada acima"],
            id="ramo-do-not-type-checking",
        ),
        pytest.param(
            {"baixo.py": "", "alto.py": "", "novo.py": "from .alto import x"},
            ["novo: sem camada declarada"],
            id="modulo-sem-camada",
        ),
        pytest.param({"baixo.py": ""}, ["alto: declarado e sem arquivo"], id="camada-sem-modulo"),
    ],
)
def test_a_guarda_acha_cada_problema(tmp_path, arquivos, esperado):
    camadas = [{"baixo"}, {"sub", "sub.a", "sub.b"}, {"alto"}, {"__init__"}]
    if "sub/a.py" in arquivos:
        arquivos = {**arquivos, "sub/__init__.py": ""}
    else:
        del camadas[1]
    for nome, texto in {**arquivos, "__init__.py": ""}.items():
        arquivo = tmp_path / "pacote" / nome
        arquivo.parent.mkdir(parents=True, exist_ok=True)
        arquivo.write_text(texto, encoding="utf-8")

    assert _problemas(_grafo(tmp_path / "pacote"), camadas) == esperado
