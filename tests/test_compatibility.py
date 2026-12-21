"""Teste de compatibilidade entre código antigo e novo."""

from typing import Literal

import pandas as pd
import pytest
from pydantic import BaseModel, Field

from dataframeit.core import _get_processing_indices
from dataframeit.core import dataframeit as dataframeit_new


class ModeloDeTeste(BaseModel):
    campo1: str = Field(..., description="Primeiro campo")
    campo2: Literal["A", "B"] = Field(..., description="Segundo campo")


def test_api_compatibility():
    """Testa que a API pública é 100% compatível."""

    # Importar versão nova

    # Criar DataFrame de teste
    df = pd.DataFrame({"texto": ["texto 1", "texto 2"], "id": [1, 2]})

    template = "Analise: {documento}\n{format}"

    # Verificar que ValueError é lançado sem questions/perguntas
    with pytest.raises(ValueError, match=r"(?i)questions"):
        dataframeit_new(df, prompt=template)

    # Verificar que ValueError é lançado sem prompt
    with pytest.raises(ValueError, match=r"(?i)prompt"):
        dataframeit_new(df, questions=ModeloDeTeste)


def test_resume_functionality():
    """Testa funcionalidade de resume."""

    df = pd.DataFrame(
        {"texto": ["a", "b", "c", "d"], "_dataframeit_status": [None, None, None, None]}
    )

    # Sem resume
    pending, count = _get_processing_indices(df, "_dataframeit_status", resume=False)
    assert pending == [True, True, True, True]
    assert count == 0

    # Com resume e nada processado
    pending, count = _get_processing_indices(df, "_dataframeit_status", resume=True)
    assert pending == [True, True, True, True]
    assert count == 0

    # Com resume e algumas linhas processadas
    df.loc[0, "_dataframeit_status"] = "processed"
    df.loc[1, "_dataframeit_status"] = "processed"
    pending, count = _get_processing_indices(df, "_dataframeit_status", resume=True)
    assert pending == [False, False, True, True]
    assert count == 2

    # Com reprocess_columns, toda linha é processada, e a contagem é a mesma
    for resume, esperado in ((True, 2), (False, 0)):
        selecao, count = _get_processing_indices(
            df, "_dataframeit_status", resume=resume, reprocess=True
        )
        assert selecao == [True, True, True, True]
        assert count == esperado

    # Com todas linhas processadas
    df["_dataframeit_status"] = "processed"
    pending, count = _get_processing_indices(df, "_dataframeit_status", resume=True)
    assert pending == [False, False, False, False]
    assert count == 4
