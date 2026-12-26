# Exceções

O `dataframeit()` trata erros de duas formas, conforme o momento em que acontecem.

## Erros antes do processamento

A configuração é validada antes da primeira chamada ao modelo. Um problema aqui interrompe a execução com exceção, e nenhuma linha é processada.

| Exceção | Quando ocorre |
|---------|---------------|
| `ImportError` | Falta o pacote do provider ou do provedor de busca. A mensagem diz qual instalar: nos providers do LangChain, o pacote do provider (ex.: `pip install langchain-anthropic`) e, quando o pacote está no extra `all`, também o `all`; no `claude_code` e no `codex`, o extra do provider; na busca web, o pacote do provedor (ex.: `pip install langchain-tavily`) |
| `ValueError` | Parâmetro inválido: `questions` ou `prompt` ausentes, `max_retries < 1`, `batch_size` sem `checkpoint_path`, `search_groups` sem `search_per_field=True`, chave de API de busca ausente, linhas já processadas incompatíveis com o modelo atual |
| `ProviderConfigurationError` | Configuração incompatível com o contrato do provider, como um `model_kwargs` que o `codex` não aceita ou um schema Pydantic que ele não consegue representar. É subclasse de `ValueError` |

```python
from dataframeit import dataframeit, ProviderConfigurationError

try:
    resultado = dataframeit(df, Modelo, PROMPT, provider='codex', model_kwargs={'max_tokens': 500})
except ProviderConfigurationError as erro:
    print(f"Configuração recusada pelo provider: {erro}")
```

## Erros durante o processamento

Uma falha numa linha não interrompe a execução, exceto as que impedem qualquer linha seguinte, descritas em [Falhas que interrompem a execução](#falhas-que-interrompem-a-execucao). A linha recebe status `'error'`, o motivo vai para `_error_details` e o processamento segue para a próxima. O texto em `_error_details` tem a forma `[Falhou após N tentativa(s)] Classe: mensagem`, com o número de tentativas feitas; no modo por campo, as da chamada que falhou. A falha levantada fora do laço de tentativas, como a da gravação do resultado, grava `[Falhou sem nova tentativa] Classe: mensagem`, e o erro que não ganha nova tentativa, `[Erro não-recuperável] Classe: mensagem`. O texto permite filtrar por tipo:

```python
if '_dataframeit_status' in resultado.columns:
    erros = resultado[resultado['_dataframeit_status'] == 'error']
    sobrecarga = erros[erros['_error_details'].str.contains('ProviderOverloadedError', na=False)]
```

As classes abaixo classificam a falha e decidem se ela ganha nova tentativa. Todas estão em `dataframeit` e em `dataframeit.errors`.

```
RuntimeError
└── ProviderError                     falha definitiva reportada pelo provider
    ├── ProviderTransientError        transitória: ganha nova tentativa
    │   ├── ProviderOverloadedError   sobrecarga ou limite de taxa do provider
    │   └── ProviderRejectedOutputError  resposta recusada pela validação (também ValueError)
    └── ProviderAbortError            impede qualquer linha seguinte: a execução para
        ├── ProviderUsageLimitError   cota de uso da conta esgotada
        └── ProviderBuildError        montagem do modelo ou da busca falhou

ValueError
├── ProviderConfigurationError        configuração local incompatível com o provider
└── ProviderOutputError               resposta definitiva fora do contrato de saída
```

| Exceção | Nova tentativa | Situação típica |
|---------|----------------|-----------------|
| `ProviderError` | Não | Erro definitivo do provider, como autenticação recusada ou orçamento do `claude_code` esgotado |
| `ProviderTransientError` | Sim | Falha de rede ou do serviço que costuma passar sozinha |
| `ProviderOverloadedError` | Sim | Sobrecarga ou HTTP 429 do provider |
| `ProviderRejectedOutputError` | Sim | A resposta não passou na validação do modelo Pydantic, ou veio vazia. A nova tentativa leva ao modelo a resposta recusada e o erro |
| `ProviderOutputError` | Não | A linha terminou sem resposta utilizável, e a linha não é tentada de novo: o agente de busca atingiu o limite de passos ou, na saída nativa do Claude, esgotou as correções, a linha montada no modo por campo não passa no modelo Pydantic ou o turno do `codex` terminou interrompido |
| `ProviderAbortError` | Não | Falha depois da qual nenhuma linha passaria, como o runtime do `codex` encerrado ou a resposta cujo `model_dump` cai com `TypeError: unhashable type`, por uma chave de dict que é submodelo, também no modo por campo, ou traz um iterador no lugar dos itens, por um campo `Iterable` ou `Generator`, na primeira resposta em que ele não é `None`; a execução para |
| `ProviderUsageLimitError` | Não | Cota de uso da conta esgotada, como a do `codex`, o `insufficient_quota` da OpenAI, o limite do plano ou do pay-as-you-go do Tavily (status 432 ou 433) e o crédito ou o orçamento esgotado do Exa (status 402) e, no Bedrock, a cota de serviço da conta (`ServiceQuotaExceededException`) e a cota diária de tokens (`ThrottlingException` com "per day"); a execução para |
| `ProviderBuildError` | Não | A montagem do modelo LangChain, do modelo com saída estruturada, do agente de busca ou da ferramenta de busca falhou, como pelo endpoint ou pela credencial ausente; a mesma configuração falharia em toda linha, e a execução para |

O `ProviderError` e as subclasses trazem em `status_code` o status HTTP que o provider informou fora da mensagem, ou `None` quando ele não informou: no `claude_code`, o `api_error_status` do SDK; no `codex`, o status HTTP do turno que falhou, e 401 no código `unauthorized`. A caixa do aviso de falha da linha sai da classe e desse status, e não da mensagem, que pode trazer texto do modelo. A classe decide primeiro: o `ProviderOverloadedError` dá a caixa de limite de requisições, com ou sem status, e o `ProviderRejectedOutputError` dá a caixa da validação. Nas demais classes, o status decide: 401 dá a caixa de autenticação, 403 a de permissão, e 408 ou 504, num `ProviderTransientError`, a de timeout. Sem classe nem status que decidam, a caixa é a genérica, com o tipo e a mensagem em até três linhas, terminada em reticências quando passa disso. A caixa de conexão, que só o texto decide, não sai para o `ProviderError`.

Erros dos providers via LangChain não usam essas classes. Eles são classificados pelo tipo que a própria LangChain declara, pelo status HTTP e pela mensagem. Os detalhes estão em [Tratamento de Erros](../guides/error-handling.md).

A falha do provedor de busca chega como `SearchToolError`, de `dataframeit.search` e subclasse de `RuntimeError`. Ela traz em `provider` o provedor de busca (`'tavily'` ou `'exa'`), em `status_code` o status HTTP que o cliente pôs no texto, ou `None`, e em `error` o erro original; a mensagem é o tipo e o texto desse erro. O aviso de falha da linha aponta a chave e o plano do provedor de busca, e não os do provider de LLM.

## Erros do lote

O `submit_batch()` e o `collect()` do [lote no Azure OpenAI](../guides/azure-batch.md) levantam estas exceções, subclasses de `RuntimeError`. O argumento inválido levanta `ValueError`, e a falha ao montar o modelo, `ProviderBuildError`.

| Exceção | Quando ocorre |
|---------|---------------|
| `BatchError` | O Azure recusou o lote, a criação não foi confirmada ou há outro lote por recolher no mesmo checkpoint. A mensagem diz o que fazer |
| `BatchNotReadyError` | O lote ainda está em processamento. É subclasse de `BatchError` |

## Falhas que interrompem a execução

`ProviderAbortError` e as subclasses `ProviderUsageLimitError` e `ProviderBuildError` não chegam a quem chama o `dataframeit()`. Quando uma linha recebe uma delas, a execução para de despachar linhas: a linha que recebeu o erro e as que ainda não tinham sido despachadas ficam sem status, e, no modo paralelo, as que já estavam em andamento terminam e ficam com status `'processed'`. O checkpoint, quando há um, é gravado, e um aviso diz quantas ficaram pendentes e como retomar. Rodar de novo com `resume=True` processa só as pendentes quando a chamada recebe o status da execução interrompida. Com entrada `pd.DataFrame`, isso vale para a mesma entrada, que é [modificada no lugar](api.md#entrada-modificada-no-lugar), e para a saída devolvida. Com entrada polars, vale só para a saída devolvida: a entrada não é alterada, e repetir a chamada sobre ela processa todas as linhas de novo. Com entrada que não é DataFrame, como `list`, a saída não traz o texto, e só o mesmo `checkpoint_path` permite retomar. Com `checkpoint_path`, repetir a chamada com a mesma entrada retoma do checkpoint, inclusive com polars e `list`; ver [Checkpoints em Execuções Longas](../guides/performance.md#checkpoints-em-execucoes-longas). Com `reprocess_columns`, as linhas já processadas que não chegaram a ser reprocessadas, inclusive a que recebeu o erro, ficam com status `'processed'` e os valores anteriores, marcadas em `_error_details`, a linha `'error'` com valor num campo do modelo, como a que guarda os valores de um reprocessamento que falhou, fica como estava, e `resume=True` sozinho não as refaz. Para refazê-las, repita a chamada com `reprocess_columns`, que processa de novo todas as linhas. Os casos do `codex` estão em [Provedores](../guides/providers.md#openai-codex-experimental).

Nos providers do LangChain, o modelo, o modelo com saída estruturada, o agente de busca e a ferramenta de busca são montados na primeira linha, antes do laço de tentativas, a partir da configuração da execução. Se a montagem falha, como pelo endpoint ou pela credencial ausente, ela falharia igual em toda linha, e a execução para com `ProviderBuildError`, sem marcar nenhuma linha com `'error'`. O aviso traz a falha original e a caixa que diz o que passar ou conferir, como o `azure_endpoint` do Azure OpenAI. No modo paralelo, só as linhas já em andamento chegam a montar de novo antes da parada, e também ficam sem status. Corrigida a configuração, `resume=True` processa as linhas que ficaram sem status.
