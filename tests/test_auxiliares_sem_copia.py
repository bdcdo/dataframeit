"""Guarda da suíte: impede cópias exatas de auxiliares entre arquivos e patches redundantes."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

from typing_extensions import override

_TESTS_DIR = Path(__file__).resolve().parent
_MIN_LINHAS_AUXILIAR = 3
_BASES_DE_SCHEMA = frozenset({"BaseModel", "Enum", "IntEnum", "NamedTuple", "StrEnum", "TypedDict"})
_ALVOS_AUTOUSE = frozenset(
    {
        "dataframeit.core.validate_provider_dependencies",
        "dataframeit.core.validate_search_dependencies",
    }
)
_ATRIBUTOS_AUTOUSE = frozenset({"validate_provider_dependencies", "validate_search_dependencies"})


class _SemAnotacoes(ast.NodeTransformer):
    """Remove anotações de tipo para que cópias com e sem tipagem gerem a mesma chave."""

    @override
    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.annotation = None
        return self.generic_visit(node)

    @override
    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.returns = None
        return self.generic_visit(node)

    @override
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.returns = None
        return self.generic_visit(node)

    @override
    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        if node.value is not None:
            valor = self.visit(node.value)
            assert isinstance(valor, ast.expr)
            return ast.copy_location(ast.Assign(targets=[node.target], value=valor), node)
        return self.generic_visit(node)


def _sem_docstring(corpo: list[ast.stmt]) -> list[ast.stmt]:
    if (
        corpo
        and isinstance(corpo[0], ast.Expr)
        and isinstance(corpo[0].value, ast.Constant)
        and isinstance(corpo[0].value.value, str)
    ):
        return corpo[1:]
    return corpo


def _chave_do_auxiliar(no: ast.stmt) -> str | None:
    if isinstance(no, (ast.FunctionDef, ast.AsyncFunctionDef)) and not no.name.startswith("test"):
        normalizado = _SemAnotacoes().visit(no)
        assert isinstance(normalizado, (ast.FunctionDef, ast.AsyncFunctionDef))
        prefixo = f"fn|{ast.dump(normalizado.args)}"
        corpo_bruto = list(normalizado.body)
    elif isinstance(no, ast.ClassDef) and not no.name.startswith("Test"):
        bases = [ast.unparse(base) for base in no.bases]
        if any(base.rsplit(".", 1)[-1] in _BASES_DE_SCHEMA for base in bases):
            return None
        normalizado = _SemAnotacoes().visit(no)
        assert isinstance(normalizado, ast.ClassDef)
        prefixo = f"cls|{'|'.join(bases)}"
        corpo_bruto = list(normalizado.body)
    else:
        return None

    corpo = _sem_docstring(corpo_bruto)
    modulo = ast.fix_missing_locations(ast.Module(body=corpo, type_ignores=[]))
    if len(ast.unparse(modulo).splitlines()) < _MIN_LINHAS_AUXILIAR:
        return None
    return f"{prefixo}|{ast.dump(modulo)}"


def test_nenhum_auxiliar_de_nivel_de_modulo_tem_copia_identica_em_outro_arquivo():
    """Função ou classe auxiliar (>=3 linhas) usada em mais de um arquivo mora em `auxiliares_de_*.py`."""
    por_chave: dict[str, list[tuple[str, int, str]]] = defaultdict(list)

    for caminho in sorted(_TESTS_DIR.glob("*.py")):
        arvore = ast.parse(caminho.read_text(encoding="utf-8"), filename=str(caminho))
        for no in arvore.body:
            chave = _chave_do_auxiliar(no)
            if chave is None:
                continue
            assert isinstance(no, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            por_chave[chave].append((caminho.name, no.lineno, no.name))

    copias = [
        ", ".join(f"{arquivo}:{linha} {nome}" for arquivo, linha, nome in ocorrencias)
        for ocorrencias in por_chave.values()
        if len({arquivo for arquivo, _, _ in ocorrencias}) > 1
    ]
    assert copias == [], (
        "Auxiliares com corpo idêntico em arquivos diferentes (mova para tests/auxiliares_de_*.py "
        "ou tests/conftest.py):\n" + "\n".join(copias)
    )


def _eh_patch_redundante(item: ast.withitem) -> bool:
    if item.optional_vars is not None or not isinstance(item.context_expr, ast.Call):
        return False
    chamada = item.context_expr
    alvo = ast.unparse(chamada.func)
    if alvo in {"patch", "unittest.mock.patch"} and len(chamada.args) == 1:
        arg = chamada.args[0]
        return (
            isinstance(arg, ast.Constant) and arg.value in _ALVOS_AUTOUSE and not chamada.keywords
        )
    if alvo in {"patch.object", "unittest.mock.patch.object"} and len(chamada.args) == 2:
        segundo = chamada.args[1]
        return (
            isinstance(segundo, ast.Constant)
            and segundo.value in _ATRIBUTOS_AUTOUSE
            and not chamada.keywords
        )
    return False


def test_nenhum_teste_repete_patch_de_validate_dependencies_ja_coberto_pelo_conftest():
    """`conftest.py` já desliga o preflight de dependências no `core.dataframeit`."""
    redundantes = [
        f"{caminho.name}:{item.context_expr.lineno}"
        for caminho in sorted(_TESTS_DIR.glob("*.py"))
        for no in ast.walk(ast.parse(caminho.read_text(encoding="utf-8"), filename=str(caminho)))
        if isinstance(no, (ast.With, ast.AsyncWith))
        for item in no.items
        if _eh_patch_redundante(item)
    ]

    assert redundantes == [], (
        "Remova `patch('dataframeit.core.validate_*_dependencies')` sem `as`: a fixture "
        "`_sem_validacao_de_dependencias` do conftest.py já desliga o preflight:\n"
        + "\n".join(redundantes)
    )
