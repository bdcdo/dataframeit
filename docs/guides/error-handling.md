# Tratamento de Erros

Configure as novas tentativas e monitore os erros do processamento. Falhas de configuração, como extra faltando ou parâmetro inválido, levantam exceção antes da primeira chamada ao modelo, e a que só aparece ao montar o modelo ou a busca, como endpoint ou credencial ausente, interrompe a execução na primeira linha; ver [Exceções](../reference/exceptions.md). Esta página trata das falhas por linha, que não interrompem a execução.

## Colunas de Status

O DataFrameIt adiciona automaticamente colunas de controle:

| Coluna | Valores | Descrição |
|--------|---------|-----------|
| `_dataframeit_status` | `'processed'`, `'error'`, `None` | Status do processamento; `None` é linha ainda não processada |
| `_error_details` | string ou `None` | Motivo do erro; numa linha bem-sucedida que precisou de novas tentativas, `"Sucesso após N retry(s)"`; numa linha com texto vazio, `"Texto ausente"` |

Quando nenhuma linha falha e nenhuma registra detalhe, as duas colunas são removidas da saída. Confira se a coluna existe antes de filtrar por ela.

## Verificando Erros

```python
from dataframeit import dataframeit

resultado = dataframeit(df, Model, PROMPT)

if '_dataframeit_status' not in resultado.columns:
    print("Nenhuma linha falhou.")
else:
    erros = resultado[resultado['_dataframeit_status'] == 'error']
    print(f"Total de erros: {len(erros)}")
    for idx, row in erros.iterrows():
        print(f"Linha {idx}: {row['_error_details']}")

    sucesso = resultado[resultado['_dataframeit_status'] == 'processed']
    sucesso.to_excel('resultado_limpo.xlsx', index=False)
```

## Configurando Retry

O DataFrameIt usa backoff exponencial para retry automático:

```python
resultado = dataframeit(
    df,
    Model,
    PROMPT,
    max_retries=5,        # Total de tentativas, contando a primeira (padrão: 3)
    base_delay=2.0,       # Espera antes da primeira nova tentativa (padrão: 1.0)
    max_delay=60.0        # Teto da espera (padrão: 30.0)
)
```

**Como funciona o backoff** com a configuração acima:

```
Tentativa 1: falha → espera 2s
Tentativa 2: falha → espera 4s
Tentativa 3: falha → espera 8s
Tentativa 4: falha → espera 16s
Tentativa 5: falha → marca como erro
```

A espera antes da tentativa `n + 1` é `min(base_delay × 2^(n-1), max_delay)`, acrescida de até 10% de variação aleatória para que workers paralelos não repitam a chamada no mesmo instante. Quando a resposta do erro pede uma espera maior, pelo cabeçalho `retry-after` ou `retry-after-ms` (como no 429 da OpenAI, da Anthropic e do Groq) ou pelo `retryDelay` do `RetryInfo` (como no 429 do Gemini e do Vertex AI), vale a espera pedida, também limitada por `max_delay`. Um erro permanente encerra a linha na hora, sem esgotar as tentativas.

### Tentativas do SDK do provider

O `max_retries` é a única camada de novas tentativas: cada tentativa da linha faz uma chamada só à API. Os SDKs dos providers via LangChain têm laço de tentativas próprio, e o DataFrameIt o desliga em `openai`, `azure_openai`, `azure_ai`, `anthropic`, `anthropic_bedrock`, `bedrock_mantle_anthropic`, `groq`, `google_genai`, `bedrock`, `bedrock_converse`, `google_vertexai`, `google_anthropic_vertex` e `mistralai`. Assim, a cota esgotada interrompe a execução no primeiro erro, e a linha que falha por rate limit reduz os workers logo depois das tentativas dela, sem as esperas do SDK. Num provider que responde 429 com frequência sem pedir espera, como o Bedrock, aumente `max_retries` ou `base_delay` para que a linha espere a janela do limite virar. No `claude_code`, o CLI roda com `CLAUDE_CODE_MAX_RETRIES=0`, salvo se a variável tem valor no ambiente. Com `use_search=True`, o `max_retries` vale para cada chamada ao modelo do agente: a nova tentativa repete só a chamada que falhou, e as buscas já feitas não são pagas de novo. A chamada que esgota as tentativas encerra a linha, e as novas tentativas de todas as chamadas da linha entram no `_error_details`.

Para devolver as tentativas ao SDK, passe o parâmetro da integração em `model_kwargs`, que prevalece: `max_retries` (no `google_genai`, no `google_vertexai`, no `google_anthropic_vertex` e no `mistralai`, é o total de chamadas, contando a primeira; no `google_genai` e no `google_vertexai`, também pelo alias `retries`) ou, no `bedrock` e no `bedrock_converse`, um `config` do botocore com `retries`. Cada tentativa do DataFrameIt passa então pelo laço do SDK. Trocar o `max_retries` ou o `retries` de `model_kwargs` não impede retomar um checkpoint.

O `cohere` e os providers fora dessa lista mantêm as tentativas do SDK. O runtime do `codex` e o CLI do `antigravity` também têm tentativas internas.

## Tipos de Erros

### Erros Transientes (retry automático)

- **Rate limit (429)**: Muitas requisições
- **Timeout**: Servidor demorou muito
- **Erro de conexão**: Problemas de rede
- **Erro 5xx**: Problemas no servidor

### Resposta recusada pela validação

- **Erro de validação**: a resposta não passa no modelo Pydantic, inclusive nos validadores próprios (`model_validator`, `field_validator`)
- **Erro de parsing**: a resposta não é JSON válido ou não veio no formato estruturado

Nos providers do LangChain, a tentativa seguinte leva ao modelo a resposta recusada e a lista de erros, cada um com o caminho do campo e o valor recusado, e pede que ele responda de novo corrigindo esses pontos. Repetir o mesmo prompt tende a repetir o mesmo erro. Quando a resposta não é JSON, o pedido leva o texto do erro do parser.

No `claude_code`, no `codex` e no `antigravity`, a tentativa seguinte leva o prompt da linha seguido da resposta recusada, cortada em 4.000 caracteres, e do mesmo pedido de correção. A resposta vazia também conta como recusada. A tentativa depois de um erro transitório repete o último pedido. Uma linha recusada gasta a cota de até `max_retries` chamadas.

Nos três, a falha de validação grava em `_error_details` o caminho e a regra de cada erro, sem o valor recusado; caminho e regra ainda trazem texto da resposta quando o Pydantic o põe ali, como a mensagem de um validador próprio e, no `claude_code` e no `antigravity`, a chave de um dict. A falha de parsing do `claude_code` grava só que a resposta não contém JSON válido.

Na OpenAI, o SDK valida a resposta dentro da chamada e levanta o erro antes de devolver a mensagem; a resposta recusada e os tokens são lidos da resposta HTTP anexada ao erro. Quando nenhuma resposta bruta está disponível, o pedido de correção vai junto do prompt, com os valores recusados. Quando uma tentativa seguinte dá certo, os tokens das recusadas entram em `_input_tokens` e `_output_tokens`, porque também são cobrados; se todas falham, a linha fica com status `error`, sem contagem de tokens, e `_error_details` diz o campo e a regra de cada erro. Os tokens que as recusadas informaram entram mesmo assim no resumo de `track_tokens`.

### Erros Permanentes (sem retry)

- **Erro de autenticação (401/403)**: API key inválida
- **Recurso inexistente (404)**: modelo ou endpoint que o provider não conhece
- **Requisição inválida** (`BadRequestError`, `InvalidArgument`): parâmetro que o provider recusa
- **Prompt maior que a janela de contexto** (`ContextOverflowError`)
- **Configuração local incompatível com o provider**
- **Orçamento ou limite de turnos do `claude_code` esgotado** (`max_budget_usd`, `max_turns`)
- **Limite de passos do agente de busca**: o modelo insistiu em buscar depois de `max_search_calls` ou em responder fora do modelo Pydantic. A linha falha com `ProviderOutputError`, sem repetir as buscas; aumente `max_search_calls`, peça no prompt que o agente responda com o que encontrou ou troque de modelo

### Cota esgotada (interrompe a execução)

O `insufficient_quota` da OpenAI, que chega como HTTP 429, o limite do plano ou do pay-as-you-go do Tavily (status 432 ou 433) e o crédito ou o orçamento esgotado do Exa (status 402) só se resolvem com crédito na conta. Nos providers do Bedrock (`bedrock`, `bedrock_converse`, `anthropic_bedrock` e `bedrock_mantle_anthropic`), o mesmo vale para a cota de serviço da conta (`ServiceQuotaExceededException`, HTTP 400), para a qual a AWS manda reenviar o pedido mais tarde ou pedir aumento no Service Quotas, e para a cota diária de tokens (`ThrottlingException` com "per day" na mensagem), que volta com a renovação diária ou com aumento no Service Quotas; o `ThrottlingException` do limite por minuto continua com nova tentativa e reduz os workers. Eles viram `ProviderUsageLimitError`, sem nova tentativa: a execução para e deixa as linhas restantes sem status, para a retomada. O aviso de execução interrompida manda retomar quando a cota voltar, com crédito, mudança de plano ou renovação do período na conta do serviço; na cota da busca web, sugere também `use_search=False` ou outro `search_provider`. Ver [Falhas que interrompem a execução](../reference/exceptions.md#falhas-que-interrompem-a-execucao).

### Erros da busca web

A falha do provedor de busca chega como `SearchToolError` (de `dataframeit.search`), com o tipo e a mensagem do erro do cliente no texto. O aviso de falha da linha aponta a chave e o plano do Tavily ou do Exa, e não os do provider de LLM. Os atributos estão em [Exceções](../reference/exceptions.md#erros-durante-o-processamento).

## Processamento Incremental

Para datasets grandes, salve checkpoints durante a execução e continue de onde parou:

```python
# Grava o progresso a cada 100 linhas
resultado = dataframeit(
    df, Model, PROMPT,
    batch_size=100,
    checkpoint_path='parcial.xlsx',
)

# Se houver interrupção, carregue o checkpoint e continue
from dataframeit import read_df

df = read_df('parcial.xlsx', Model)
resultado = dataframeit(df, Model, PROMPT, resume=True)
resultado.to_excel('completo.xlsx', index=False)
```

!!! tip "Como funciona"
    Com `resume=True`, o DataFrameIt processa só as linhas sem `_dataframeit_status`. Linhas com `'processed'` ou `'error'` ficam como estão; para re-tentar erros, limpe o status delas, como na seção abaixo.

## Reprocessando Erros

```python
from dataframeit import read_df

# Carregar resultado com erros
df = read_df('resultado.xlsx', Model)

# Limpar status das linhas com erro para reprocessar
df.loc[df['_dataframeit_status'] == 'error', '_dataframeit_status'] = None
df.loc[df['_error_details'].notna(), '_error_details'] = None

# Reprocessar apenas as linhas sem status
resultado = dataframeit(df, Model, PROMPT, resume=True)
```

## Estratégias para Reduzir Erros

### 1. Use Rate Limiting

```python
# Previne erros de rate limit
resultado = dataframeit(
    df, Model, PROMPT,
    rate_limit_delay=1.0  # cada worker pausa 1 segundo depois de cada linha
)
```

### 2. Simplifique o Modelo

```python
# Modelo muito complexo pode falhar
class ModeloComplexo(BaseModel):
    campo1: str
    campo2: List[SubModelo]
    campo3: Dict[str, OutroModelo]  # Evite se possível

# Modelo mais simples = menos erros
class ModeloSimples(BaseModel):
    campo1: str
    campo2: List[str]
```

### 3. Melhore o Prompt

```python
# Prompt vago
PROMPT_RUIM = "Analise o texto."

# Prompt claro
PROMPT_BOM = """
Analise o texto e extraia:
1. Sentimento geral (positivo, negativo ou neutro)
2. Confiança na classificação (alta, média ou baixa)

Se o texto for ambíguo, classifique como neutro com confiança baixa.
"""
```

### 4. Use Modelos Mais Capazes

```python
# Se erros persistem, tente um modelo mais capaz
resultado = dataframeit(
    df, Model, PROMPT,
    model='gpt-6-sol'  # Mais capaz que o gpt-6-luna
)
```
