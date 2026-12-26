# Processamento Flex

O Flex cobra 50% do preço normal, na entrada e na saída, em troca de respostas mais lentas e sem garantia de capacidade. A chamada continua síncrona: basta passar `service_tier='flex'` em `model_kwargs`. O modelo é o mesmo, e a qualidade da resposta também.

Serve para execuções que podem demorar, como codificar uma base inteira durante a noite. Os providers por assinatura (`claude_code`, `codex` e `antigravity`) não usam `service_tier`.

| Provider | Como o pedido leva o tier | Situação |
|---|---|---|
| `azure_openai` e `openai` com `base_url` do Azure | `service_tier` no corpo | Preview |
| `openai` | `service_tier` no corpo | Será aposentado, ainda sem data |
| `google_genai` | `serviceTier` no corpo | Preview |
| `google_vertexai` | Cabeçalho `X-Vertex-AI-LLM-Shared-Request-Type` | Preview |

## Azure

### 1. Crie o deployment

No portal do Foundry, implante um [modelo com Flex](#modelos-com-flex-no-azure) com o tipo de deployment **Global Standard**. O mesmo deployment atende chamadas Flex e normais, e as duas dividem a cota dele.

!!! warning "Dados que precisam ficar no Brasil"
    O Global Standard pode processar o pedido em qualquer região do Azure, mesmo com o recurso em Brazil South. Se os dados não podem sair do país, use o deployment "Standard", que não tem Flex: veja [Servidor no Brasil](providers.md#azure-brazil-south).

### 2. Rode com `service_tier='flex'`

Pelo [endpoint v1](providers.md#endpoint-v1), com chave de API:

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='openai',
    model='<nome-do-deployment>',
    api_key='sua-chave',
    model_kwargs={
        'base_url': 'https://<seu-recurso>.openai.azure.com/openai/v1/',
        'service_tier': 'flex',
        'timeout': 900,           # segundos por chamada
        'prompt_cache_options': {'mode': 'explicit'},  # com use_search=True, 'implicit'
    },
    max_retries=6,
    base_delay=10,
    max_delay=600,
    batch_size=50,
    checkpoint_path='saida.csv',
)
```

Com o Microsoft Entra ID, tire o `api_key` da chamada e passe a função do token em `model_kwargs`:

```python
from azure.identity import DefaultAzureCredential, get_bearer_token_provider  # pip install azure-identity

model_kwargs={
    'base_url': 'https://<seu-recurso>.openai.azure.com/openai/v1/',
    'api_key': get_bearer_token_provider(DefaultAzureCredential(), 'https://ai.azure.com/.default'),
    'service_tier': 'flex',
    'timeout': 900,
    'prompt_cache_options': {'mode': 'explicit'},  # com use_search=True, 'implicit'
}
```

Pelo provider [`azure_openai`](providers.md#azure-openai), com chave de API:

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='azure_openai',
    model='gpt-6-luna',  # o ID do modelo
    api_key='sua-chave',
    model_kwargs={
        'azure_endpoint': 'https://<seu-recurso>.openai.azure.com/',
        'azure_deployment': '<nome-do-deployment>',
        'api_version': '<versão-da-api>',
        'service_tier': 'flex',
        'timeout': 900,
        'prompt_cache_options': {'mode': 'explicit'},  # com use_search=True, 'implicit'
    },
    max_retries=6,
    base_delay=10,
    max_delay=600,
    batch_size=50,
    checkpoint_path='saida.csv',
)
```

Com o Entra ID, troque o `api_key` por `azure_ad_token_provider` em `model_kwargs`:

```python
'azure_ad_token_provider': get_bearer_token_provider(
    DefaultAzureCredential(), 'https://cognitiveservices.azure.com/.default'
),
```

A documentação da Microsoft só traz exemplos de Flex no endpoint v1 e não diz qual `api_version` o aceita. Na dúvida, prefira o v1.

### 3. Confira o tier que atendeu

O campo `service_tier` da resposta diz o tier que a processou. O `dataframeit` não o grava no resultado; confira com uma chamada avulsa, com os mesmos parâmetros:

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model='<nome-do-deployment>',
    api_key='sua-chave',
    base_url='https://<seu-recurso>.openai.azure.com/openai/v1/',
    service_tier='flex',
    timeout=900,
)
print(llm.invoke('Responda ok.').response_metadata['service_tier'])  # flex
```

Para a execução inteira, veja no portal do Azure:

- **Uso:** no recurso, em **Metrics**, a métrica **Azure OpenAI Requests** com o filtro `ServiceTierRequest` igual a `flex`.
- **Cobrança:** em **Cost analysis**, agrupe por **Meter**. O Flex tem medidores próprios.

### Modelos com Flex no Azure

Consulta de 26/12/2026 à [tabela oficial de regiões](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure-region-availability?pivots=standard#flex-processing-for-global-standard-preview). A lista muda: confira a tabela antes de criar o deployment.

| Modelo | Versão | Regiões |
|---|---|---|
| `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra` | 2026-07-09 | 28, com `brazilsouth` |
| `gpt-6-astra` | 2026-09-03 | 28, com `brazilsouth` |
| `gpt-6-luna`, `gpt-6-sol` | 2026-09-22 | 28, com `brazilsouth` |
| `gpt-6.1-sol` | 2026-09-29 | 28, com `brazilsouth` |
| `gpt-6.2-astra`, `gpt-6.2-sol` | 2026-11-17 | 27, com `brazilsouth` e sem `eastus2` |

Fora da lista, o Azure responde 400 e não passa para o preço normal: toda linha falha. Um texto longo demais para o Flex no modelo também recebe 400. Rode uma amostra antes do dataset inteiro.

### Flex ou lote

O modelo decide: na mesma consulta, as listas de Flex e de lote (Batch) do Azure para os modelos da OpenAI não se cruzam. O Flex começa no GPT-5.6, e o lote vai até o GPT-5.4. O lote também cobra metade do preço, mas tem meta de 24 horas: veja [Lote no Azure OpenAI](azure-batch.md).

## OpenAI

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='openai',
    model='gpt-6-luna',
    model_kwargs={'service_tier': 'flex', 'timeout': 900},
    max_retries=6,
    base_delay=10,
    max_delay=600,
    batch_size=50,
    checkpoint_path='saida.csv',
)
```

- A OpenAI [vai aposentar o Flex](https://developers.openai.com/api/docs/guides/flex-processing), ainda sem data, e não o levará a modelos novos. `gpt-6.2-sol`, `gpt-6.2-astra` e `gpt-6.3-astra` não têm Flex na API da OpenAI, embora o Azure o ofereça nos dois primeiros. Os [preços](https://developers.openai.com/api/docs/pricing) mostram os modelos que o têm.
- Para conferir o tier, use a chamada avulsa do Azure, sem `base_url`.

## Google Gemini

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='google_genai',
    model='gemini-3.8-flash',
    model_kwargs={'service_tier': 'flex', 'timeout': 900},
    max_retries=6,
    base_delay=10,
    max_delay=600,
    batch_size=50,
    checkpoint_path='saida.csv',
)
```

- O Google prevê de 1 a 15 minutos por resposta e recomenda timeout de 10 minutos ou mais.
- Num modelo sem Flex, a Gemini API responde 400 **ou atende pelo preço normal, sem aviso**. Confira antes se o modelo está na [lista](https://aistudio.google.com/docs/flex-inference).
- O LangChain não repassa o tier que atendeu. Confira com uma chamada avulsa do SDK do Google:

```python
from google import genai

client = genai.Client()
resposta = client.models.generate_content(
    model='gemini-3.8-flash',
    contents='Responda ok.',
    config={'service_tier': 'flex'},
)
print(resposta.usage_metadata.service_tier)
```

### Vertex AI

Use `provider='google_vertexai'` com o mesmo `service_tier='flex'`. O Flex do Vertex AI [só existe na região `global`](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/flex-paygo), que é a padrão. Ele não funciona com outra região em `location` ou na variável `GOOGLE_CLOUD_LOCATION`, como `southamerica-east1`. O prazo máximo por chamada é de 30 minutos. Na resposta da API, `usageMetadata.trafficType` vale `ON_DEMAND_FLEX` quando o Flex atendeu.

## Parâmetros de espera

Sem capacidade, a OpenAI e o Azure respondem 429, e a tentativa recusada não é cobrada. A Gemini API responde 503 ou 429. O `dataframeit` tenta de novo sozinho, mas os padrões (`max_retries=3`, `max_delay=30`) desistem em cerca de 3 segundos ou, quando a API pede uma espera maior, em cerca de um minuto.

| Parâmetro | Valor sugerido | Por quê |
|---|---|---|
| `max_delay` | `600` | Teto de cada espera. A OpenAI dá como exemplo um `Retry-After` de 300 segundos, que o padrão de 30 cortaria |
| `max_retries` | `6` | Total de tentativas, contando a primeira |
| `base_delay` | `10` | Sem `Retry-After`, espera 10, 20, 40, 80 e 160 segundos, cerca de 5 minutos no total |
| `timeout`, em `model_kwargs` | `900` | Segundos por chamada. O Flex demora mais que o normal |
| `batch_size` e `checkpoint_path` | `50` e um arquivo | Guardam o progresso de uma execução longa |

Com um `Retry-After` de 300 segundos em toda tentativa, uma linha leva cerca de 25 minutos até falhar. Quando ela falha por 429, o `dataframeit` também [reduz os workers](performance.md#auto-reducao-em-rate-limits).

## Terminar no preço normal

O `dataframeit` não troca de tier sozinho, porque isso dobraria o custo sem você pedir. O `service_tier` não entra na assinatura do checkpoint, e a troca aproveita o que já foi feito.

- **Execução interrompida:** rode a mesma chamada com outro `service_tier`. As linhas sem status são processadas no tier novo.
- **Linhas com erro:** elas ficam como estão na retomada. Limpe o status delas antes:

```python
from dataframeit import read_df

df = read_df('saida.csv', Model)
com_erro = df['_dataframeit_status'] == 'error'
df.loc[com_erro, ['_dataframeit_status', '_error_details']] = None

# Repita a chamada com este df, o mesmo checkpoint_path e o tier normal
```

O tier normal é `'default'` na OpenAI e no Azure e `'standard'` no Gemini. Sem `service_tier`, vale o tier configurado no projeto da OpenAI ou no deployment do Azure, que pode ser o Priority, mais caro.

## Tokens e custo

As colunas de tokens contam o mesmo em qualquer tier, inclusive `_cached_input_tokens` e `_reasoning_tokens`. Para [estimar o custo](performance.md#calculando-custos), use os preços do Flex. O desconto do cache de prompt se soma ao dele na OpenAI e no Azure; no Azure, o cache da parte fixa depende do `prompt_cache_options`, como nos exemplos acima ([qual opção usar](performance.md#qual-opcao-de-cache-usar)).
