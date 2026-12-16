# DataFrameIt

[![PyPI version](https://badge.fury.io/py/dataframeit.svg)](https://badge.fury.io/py/dataframeit)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://github.com/bdcdo/dataframeit/actions/workflows/tests.yml/badge.svg)](https://github.com/bdcdo/dataframeit/actions/workflows/tests.yml)

[English](README.md) · **Português** · [Español](README.es.md)

**Enriqueça DataFrames com LLMs de forma simples e estruturada.**

DataFrameIt processa textos em DataFrames usando Modelos de Linguagem (LLMs) e extrai informações estruturadas definidas por modelos Pydantic.

**[Documentação Completa](https://brunodcdo.com.br/dataframeit)** | **[Referência para LLMs](https://brunodcdo.com.br/dataframeit/reference/llm-reference/)**

## Instalação

```bash
pip install dataframeit[openai]       # OpenAI (provider padrão)
pip install dataframeit[google]       # Google Gemini
pip install dataframeit[anthropic]    # Anthropic Claude
pip install dataframeit[groq]         # Groq
pip install dataframeit[codex]        # Codex SDK oficial (experimental)
pip install dataframeit[claude-code]  # Claude Code pelo Claude Agent SDK
pip install dataframeit[all]          # os providers acima menos o Codex, mais busca web, Polars e Excel
```

Extras opcionais: `search` (Tavily), `search-exa` (Exa), `search-all`, `polars`, `excel`.

Configure a autenticação do provider:

```bash
export OPENAI_API_KEY="sua-chave"  # ou GOOGLE_API_KEY, ANTHROPIC_API_KEY, GROQ_API_KEY
```

O provider experimental `codex` é opcional, não faz parte do extra `all`, usa o runtime empacotado e requer autenticação local em arquivo. Consulte a [documentação de instalação](https://brunodcdo.com.br/dataframeit/getting-started/installation/) para configurar o extra e as credenciais.

## Exemplo Rápido

```python
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from dataframeit import dataframeit

# 1. Defina o que extrair de cada decisão
class Decisao(BaseModel):
    reu: str = Field(description="Nome do réu")
    tipo_reu: Literal['público', 'privado'] = Field(description="Se o réu é ente público ou pessoa privada")
    resultado: Literal['procedente', 'parcialmente procedente', 'improcedente']

# 2. Seus dados: uma decisão por linha
df = pd.DataFrame({
    'processo': ['0001234-56.2024.8.26.0100', '0004567-89.2024.8.26.0053', '0007890-12.2024.8.26.0114'],
    'sentenca': [
        'Maria Souza move ação contra o Banco Alfa S.A. por cobrança indevida. '
        'Julgo PROCEDENTE o pedido e condeno o réu a pagar R$ 5.000,00 por danos morais.',
        'José Lima pede que o Estado de São Paulo forneça o medicamento prescrito. '
        'Julgo PARCIALMENTE PROCEDENTE o pedido, só para o fornecimento do genérico.',
        'Ana Costa pede indenização ao Município de Campinas por queda em buraco na via. '
        'Não há prova do dano. Julgo IMPROCEDENTE o pedido.',
    ],
})

# 3. Processe!
resultado = dataframeit(
    df,
    Decisao,
    "Extraia as informações da sentença.",
    provider='openai',       # o padrão; ou 'google_genai', 'anthropic', 'groq'
    text_column='sentenca',  # a coluna com o texto a analisar
)
print(resultado)
```

**Saída:**

| processo | sentenca | reu | tipo_reu | resultado |
|----------|----------|-----|----------|-----------|
| 0001234-56.2024.8.26.0100 | Maria Souza move ação... | Banco Alfa S.A. | privado | procedente |
| 0004567-89.2024.8.26.0053 | José Lima pede que... | Estado de São Paulo | público | parcialmente procedente |
| 0007890-12.2024.8.26.0114 | Ana Costa pede... | Município de Campinas | público | improcedente |

Sem `text_column`, o dataframeit procura a coluna de texto entre alguns nomes comuns e levanta `ValueError` se o DataFrame tiver várias colunas e nenhuma com esses nomes ([FAQ](https://brunodcdo.com.br/dataframeit/guides/faq/#valueerror-sobre-a-coluna-de-texto)). Com `track_tokens=True`, o padrão, a saída traz também as colunas de uso de tokens `_input_tokens`, `_cached_input_tokens`, `_output_tokens` e `_reasoning_tokens`, omitidas da tabela acima.

Os nomes de classes e campos são arbitrários: os notebooks de [`example/`](example/) usam nomes em português.

## Funcionalidades

- **Múltiplos providers**: OpenAI, Google Gemini (também no Vertex AI), Anthropic e Groq com extras próprios, qualquer outro provider do LangChain (Cohere, Mistral, Bedrock, Azure) instalando o pacote dele, além de Claude Code e Codex pelos SDKs oficiais e Antigravity pelo CLI, que usam a assinatura da ferramenta em vez de chave de API
- **Múltiplos tipos de entrada**: DataFrame e Series do pandas ou do Polars, list, dict
- **Saída estruturada**: Validação com Pydantic; nos providers do LangChain, uma resposta recusada volta ao modelo com o erro
- **Resiliência**: Retry automático com backoff exponencial e checkpoints periódicos (`batch_size` + `checkpoint_path`) para retomar execuções longas
- **Performance**: Fila paralela contínua que reduz as linhas em voo pela metade em rate limit, rate limiting configurável e callback por linha (`on_row_done`), que roda na thread do worker
- **Busca web**: Tavily ou Exa, por campo ou por grupo de campos, com campos condicionais (`condition`, `depends_on`)
- **Tracking**: Uso de tokens, créditos de busca e métricas de throughput

## Configuração por Campo

Configure prompts e parâmetros de busca específicos para cada campo usando `json_schema_extra`:

```python
from pydantic import BaseModel, Field

class MedicamentoInfo(BaseModel):
    # Campo com prompt padrão
    principio_ativo: str = Field(description="Princípio ativo do medicamento")

    # Campo com prompt customizado (substitui o prompt base)
    doenca_rara: str = Field(
        description="Classificação de doença rara",
        json_schema_extra={
            "prompt": "Busque em Orphanet (orpha.net). Analise: {texto}"
        }
    )

    # Campo com prompt adicional (append ao prompt base)
    avaliacao_conitec: str = Field(
        description="Avaliação da CONITEC",
        json_schema_extra={
            "prompt_append": "Busque APENAS no site da CONITEC (gov.br/conitec)."
        }
    )

    # Campo com parâmetros de busca customizados
    estudos_clinicos: str = Field(
        description="Estudos clínicos relevantes",
        json_schema_extra={
            "prompt_append": "Busque estudos clínicos recentes.",
            "search_depth": "advanced",
            "max_results": 10
        }
    )

# Requer search_per_field=True
resultado = dataframeit(
    df,
    MedicamentoInfo,
    "Analise o medicamento: {texto}",
    use_search=True,
    search_per_field=True,
)
```

A lista completa de opções por campo (inclusive `max_search_calls`, `condition` e `depends_on`) está no [guia de busca web](https://brunodcdo.com.br/dataframeit/guides/web-search/).

## Documentação

- [Início Rápido](https://brunodcdo.com.br/dataframeit/getting-started/quickstart/)
- [Guias](https://brunodcdo.com.br/dataframeit/guides/basic-usage/)
- [Referência da API](https://brunodcdo.com.br/dataframeit/reference/api/)
- [Referência para LLMs](https://brunodcdo.com.br/dataframeit/reference/llm-reference/) - Página compacta otimizada para assistentes de código
- [Perguntas Frequentes](https://brunodcdo.com.br/dataframeit/guides/faq/)
- [Histórico de versões](CHANGELOG.md)

## Exemplos

Veja a pasta [`example/`](example/) para notebooks Jupyter com casos de uso completos.

## Contribuindo

Veja [CONTRIBUTING.md](CONTRIBUTING.md).

## Licença

MIT
