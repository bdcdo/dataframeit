# Performance

Otimize o processamento com paralelismo, rate limiting e tracking de tokens.

## Processamento Paralelo

Use `parallel_requests` para acelerar o processamento. Até `parallel_requests` linhas ficam em voo ao mesmo tempo, e uma linha nova é despachada assim que outra termina: o worker que acabou cedo não espera o mais lento.

```python
resultado = dataframeit(
    df,
    Model,
    PROMPT,
    parallel_requests=5  # 5 requisições simultâneas
)
```

### Recomendações por Tamanho

| Dataset | Configuração |
|---------|--------------|
| < 50 linhas | `parallel_requests=1` (padrão) |
| 50-500 linhas | `parallel_requests=3` a `5` |
| > 500 linhas | `parallel_requests=5` a `10` |

### Auto-redução em Rate Limits

Quando uma linha falha depois de todas as tentativas com erro de rate limit, o DataFrameIt reduz pela metade o teto de linhas em voo; as que já estão em voo terminam:

```
Início: 10 workers
Rate limit detectado → 5 workers
Rate limit detectado → 2 workers
Rate limit detectado → 1 worker
```

No `codex`, o rate limit e a sobrecarga do app-server são reconhecidos pelo código ou pelo status do erro, sem ler a mensagem. No `claude_code`, o rate limit (429) e a sobrecarga (529) são reconhecidos pelo status que o SDK informa. Nos providers do LangChain, o rate limit é reconhecido pelo status 429 ou pela classe do erro e, quando o erro não traz nenhum dos dois, pelo texto da mensagem; a sobrecarga 529 da Anthropic também reduz os workers, e o 503 não. A caixa de limite de requisições, no aviso de falha da linha, sai para os erros reconhecidos como rate limit desse modo, também quando não há workers a reduzir, como no modo sequencial.

!!! info "Segurança"
    Workers são apenas **reduzidos**, nunca aumentados automaticamente. Isso evita custos inesperados.

### Callback por Linha

`on_row_done` recebe um `RowResult` a cada linha processada nesta chamada, inclusive em erro, depois de a linha estar gravada no DataFrame. A linha pulada por `resume` não é entregue.

```python
from dataframeit import RowResult, dataframeit

def ao_concluir(linha: RowResult) -> None:
    print(linha.position, linha.index, linha.success, linha.values)

resultado = dataframeit(
    df,
    Model,
    PROMPT,
    parallel_requests=5,
    on_row_done=ao_concluir,
)
```

Os campos do `RowResult` estão na [referência da API](../reference/api.md#rowresult).

!!! warning "Thread do worker"
    Com `parallel_requests` > 1, o callback roda na thread do worker que processou a linha, enquanto as outras seguem gravando. O que ele compartilha (contador, fila, tela) precisa de sincronização própria, e o que ele precisa da linha vem do `RowResult`, não do DataFrame. Uma exceção dentro dele vira aviso, e a execução segue.

No fim da execução, um `UserWarning` informa os workers do início e do fim e sugere usar o número final em `parallel_requests`.

## Rate Limiting

Use `rate_limit_delay` para prevenir erros de rate limit:

```python
resultado = dataframeit(
    df,
    Model,
    PROMPT,
    rate_limit_delay=1.0  # cada worker pausa 1 segundo depois de cada linha
)
```

### Calculando o Delay Ideal

`rate_limit_delay` é uma pausa de cada worker depois de cada linha concluída com sucesso. Com vários workers, as pausas correm em paralelo, e a taxa máxima de requisições é `parallel_requests × 60 / rate_limit_delay` por minuto. Para ficar abaixo de um limite:

```
delay = 60 × parallel_requests / requisições_por_minuto

Exemplos:
- 60 req/min,  1 worker   → delay = 1.0s
- 60 req/min,  5 workers  → delay = 5.0s
- 500 req/min, 5 workers  → delay = 0.6s
```

A taxa real fica abaixo desse teto, porque cada chamada ao modelo também leva tempo.

### Por Provider

O limite de requisições por minuto depende do modelo e do nível da conta, e muda com frequência. Consulte o valor da sua conta na página oficial e aplique a fórmula acima:

- [Google Gemini](https://ai.google.dev/gemini-api/docs/rate-limits)
- [OpenAI](https://developers.openai.com/api/docs/guides/rate-limits)
- [Anthropic](https://platform.claude.com/docs/en/api/rate-limits)
- [Groq](https://console.groq.com/docs/rate-limits)

### Combinando com Paralelismo

```python
# 5 workers, cada um pausando 0,5s depois de cada linha: até 600 req/min
resultado = dataframeit(
    df,
    Model,
    PROMPT,
    parallel_requests=5,
    rate_limit_delay=0.5
)
```

## Checkpoints em Execuções Longas

Em datasets grandes (milhares de linhas, horas de execução), um kill/crash perde
todo o progresso em memória. Use `batch_size` + `checkpoint_path` para persistir
o DataFrame a cada N linhas processadas:

```python
resultado = dataframeit(
    df,
    Model,
    PROMPT,
    batch_size=100,
    checkpoint_path="checkpoint.csv",
)
```

Formato inferido pela extensão do arquivo (`.csv`, `.xlsx`, `.parquet`). Numa base grande, prefira `.csv` ou `.parquet`, que gravam mais rápido: o `.xlsx` refaz a planilha inteira na primeira gravação de cada execução e, nas seguintes, os blocos de linhas que mudaram. Em qualquer formato, os campos de estrutura do modelo, isto é, lista, tupla, `deque`, conjunto, dict, `Sequence`, `AbstractSet`, `Mapping`, `TypedDict`, `NamedTuple` e modelo aninhado, são gravados como texto JSON, o conjunto em ordem fixa, e o `Enum`, pelo valor; o campo `set` ou `frozenset` de submodelos já sai da execução como lista, com o dict de cada item, na ordem do texto JSON dele, e volta a mesma lista, e o mesmo vale para o conjunto de submodelos dentro de outro submodelo, de uma lista, de uma tupla ou dos valores de um dict. O campo que guarda um conjunto desses abaixo do primeiro nível é escrito sem o `model_dump` do pydantic: nele, um `SerializeAsAny` em qualquer posição da anotação vale para os conjuntos de todas as posições, o item de uma subclasse declarada em outra posição sai com os campos dela, e o serializador posto no `Annotated` de um tipo de dentro do campo não roda; a lista, o dict e a tupla que um campo `Any` recebeu também são gravados como texto JSON, e a retomada os devolve como lista e dict: a tupla de um campo `Any` volta lista, porque o JSON não a distingue; o texto de um campo `Any` que se leria como estrutura, como `"[1, 2]"`, é gravado como texto JSON entre aspas e volta o mesmo texto, e no CSV e no XLSX também o que o leitor devolveria como número, bool ou ausência, como `"123"`, `"true"`, `"NaN"` e `""`; assim, no CSV, o número e o bool de um campo `Any` voltam número e bool também ao lado de um texto na mesma coluna. A união de `str` com `int`, `float`, `bool`, `Decimal`, `date`, `datetime`, `time` ou `Literal`, como `Union[float, str]` ou `Union[date, str]`, segue a mesma regra no CSV e no XLSX: o texto que o leitor devolveria como número, bool ou ausência, como `"123"`, `"N/A"` e `""`, é gravado com um par de aspas em volta e volta o mesmo texto, e, no CSV, o número e o bool voltam número e bool ao lado de um texto. A data, a hora e o `Decimal` dessa união que dividem a coluna do CSV com um texto voltam em texto, como o `Decimal` NaN dela nos dois formatos, porque a célula não diz qual dos tipos a gravou. No XLSX, o float inteiro de um campo `Any`, ou de uma união com `int` e `float`, como `2.0`, volta o inteiro `2` ao lado de um texto na mesma coluna, porque a célula guarda só o número. `read_df` devolve as estruturas, e a retomada devolve ao tipo declarado as estruturas e os campos de data, hora, `datetime`, `Enum`, `int` e `bool`, inclusive com `strict=True`: a data gravada como texto, o inteiro relido como float e a tupla relida como lista voltam a `date`, `int` e `tuple`. O CSV e o XLSX gravam o texto vazio e o `None` na mesma célula vazia. Na retomada, ela volta `""` no campo de texto que não admite `None`, como `str` ou `str = "padrão"`, e `None` no campo que o admite, como `Optional[str]` ou `str | None = "x"`, nunca o default dele; para guardar o `""` de um campo opcional, use parquet. No campo `str` cujo default é `None`, dado direto ou pela fábrica, ela também volta `None`. No campo de texto que não admite `None` e cuja fábrica lê os outros campos, o CSV e o XLSX gravam entre aspas o texto vazio e o que o leitor devolveria como número, bool ou ausência, como `"123"` e `"N/A"`. A retomada pelo `checkpoint_path` e o `read_df` com o modelo usam o arquivo de assinatura, quando ele descreve o arquivo lido, para devolver o texto sem as aspas e preservar também o texto que já as trazia. Uma célula vazia sem essa marca continua a receber o valor da fábrica. O validador que troca uma resposta por `None` num campo `str` dá um valor que o tipo do campo recusa. No parquet, a retomada acusa esse `None` para reprocessar. No CSV e no XLSX, ela acusa o campo quando o validador troca o próprio texto vazio por `None`, e devolve `""` quando ele troca outra resposta, como `"N/A"`, porque a célula vazia não diz qual das duas foi gravada. Para guardar esse `None`, declare o campo como `Optional[str]`. O parquet grava o texto vazio e o `None` à parte, e a retomada devolve o texto vazio como foi gravado. No CSV, a data com hora e a duração de uma resposta vão sempre por inteiro, como `2026-01-02 00:00:00` e `3:00:00`, e a retomada as devolve ao tipo do campo; num campo `Any`, ou numa união com `str`, voltam texto, como a data à meia-noite em `Union[date, datetime]` e a duração negativa que não é de dias inteiros, gravada em ISO 8601 (`-PT3H`), que a retomada recusa num campo com `strict=True`. O número ou o bool que divide a coluna do CSV com uma data ou uma duração, como em `Union[int, date]`, também volta em texto. No XLSX, o texto que começa com `=` e o igual a um código de erro do Excel, como `#N/A`, são gravados como texto, e não como fórmula nem erro. A data e a hora com fuso, que o XLSX não aceita, e a duração vão como texto, como `2026-01-02 03:04:05-03:00`, e a retomada as devolve ao tipo do campo, com o deslocamento do fuso e sem o nome dele; num campo `Any`, ou numa união com `str`, voltam texto, como a duração negativa em qualquer campo, gravada em ISO 8601 (`-PT3H`). O XLSX não aceita caracteres de controle, como `\x02` e `\x0b`: o arquivo guarda um espaço no lugar de cada um, com um aviso por execução para cada coluna, e a resposta retomada dele traz o espaço, enquanto o DataFrame devolvido pela execução que a recebeu mantém o original. A célula do Excel guarda no máximo 32.767 caracteres: o arquivo corta o texto que passa disso, com um aviso por execução para cada coluna, e a resposta retomada dele vem cortada; a retomada recusa a lista, o dict ou o modelo aninhado cujo JSON foi cortado, que num campo `Any` ou numa união com `str` volta como o texto cortado. O DataFrame devolvido pela execução continua inteiro; com respostas ou textos desse tamanho, use `.parquet` ou `.csv`. O XLSX guarda número como double, e um inteiro acima de 2**53 volta arredondado dele, também com aviso; para ids desse tamanho, use CSV ou parquet. O NaN de um campo `float`, de uma união com `float` ou de um campo `Any` é gravado à parte da célula vazia da linha pendente e da resposta `None`: como o texto `NaN` no CSV e no XLSX, e como NaN, e não nulo, no parquet, na coluna que só tem float e inteiro até 2**53, que volta float. A retomada o devolve NaN; no campo que também admite texto, como `Union[float, str]`, o CSV e o XLSX gravam entre aspas o texto `NaN` que o modelo devolveu, e ele volta texto. No parquet, a coluna que recebeu também bool, texto ou inteiro acima de 2**53 continua com o NaN gravado como nulo, que volta `None`. O CSV e o XLSX gravam como texto o `Decimal` de um campo `Decimal` ou `Optional[Decimal]`, e a retomada o devolve com todos os dígitos e com o zero do fim: `1.10` volta `1.10`. O `Decimal` NaN de um campo que o aceita, como `Annotated[Decimal, Field(allow_inf_nan=True)]`, quieto ou sinalizador, é gravado como o texto `NaN` ou `sNaN`, no parquet com os demais `Decimal` da coluna também em texto, e a retomada o devolve como `Decimal` NaN. No parquet, o inteiro acima de 2**63 - 1 ao lado de uma linha pendente e o inteiro acima de 2**53 ao lado de um float na mesma coluna não são gravados, e a gravação do checkpoint falha com aviso. Em caso de interrupção, rode a mesma chamada de novo, com a mesma entrada: com `resume=True`, o padrão, e o arquivo presente, a execução continua do checkpoint. A cada gravação, `<checkpoint>.dataframeit.json` é gravado ao lado dele com a assinatura da execução (prompt, provider, modelo, `model_kwargs` menos as credenciais, `timeout`, `max_retries`, `retries`, `service_tier` e `prompt_cache_options`, schema, busca e as colunas de texto e de status), o hash do texto de cada linha e o hash do próprio checkpoint. O checkpoint só é retomado quando os três batem; com outra configuração, outra entrada ou um arquivo que não é o que a assinatura descreve, a execução avisa, começa do zero e o sobrescreve. Numa linha já concluída, com sucesso ou com erro, os campos do modelo vêm do checkpoint, sobre o que a entrada trazia neles. Nos três formatos, o `None` que a execução gravou num campo que admite `None` volta `None`, e não o default do campo, como em `str | None = "x"` ou `Optional[int] = 5`; o default só preenche o campo cuja coluna não está na entrada nem no checkpoint. O campo com `exclude=True` não sai no `model_dump`, e a execução não o grava: o checkpoint não traz a coluna dele, que volta `None` como na execução, e a retomada não confere o campo, nem quando ele é obrigatório. O campo que o `model_dump` deixa de fora conforme a resposta, pelo `exclude_if` do campo ou pelo `@model_serializer` do modelo que o tira do dump, também não é gravado na linha em que fica de fora: a célula vazia dele volta `None`, sem o default nem o texto vazio, e não é conferida, nem quando o campo é obrigatório; a célula com valor é conferida como a de qualquer campo. No CSV e no XLSX, a célula vazia desse campo volta `None` também onde a execução gravou `""`. O `@model_serializer` conta para o campo que ele tira com `None` em todos os campos; o que ele tira só com alguns valores é conferido como os outros. Para manter uma saída corrigida à mão como está, passe-a com a coluna de status, e o checkpoint não é relido. Nessa entrada, o NaN de um campo `Any` numa coluna sem nenhum `None`, como a do checkpoint completo relido com `read_df`, conta como a célula vazia de um arquivo e volta `None`, com aviso; pelo `checkpoint_path`, ele volta NaN. A saída completa sai sem ela, e a coluna volta com `saida["_dataframeit_status"] = "processed"` (ou o nome passado em `status_column`). Com `resume=False`, o arquivo é ignorado e sobrescrito.

Na assinatura, o schema é o JSON Schema do modelo. Quando o `json_schema_extra` de um campo ou o do `model_config` de um modelo, inclusive aninhado, tem uma função, como a condição de `field_condition`, ou um conjunto com valor que não é inteiro, como `{"in": {"pf", "mei"}}` numa `condition`, entram no lugar dele os atributos de cada campo, com o conjunto em ordem e a função pelo nome qualificado e pelo código: bytecode, constantes e nomes que ela lê. O `functools.partial` entra pela função que embrulha e pelos argumentos fixados; o objeto com `__call__`, pelo código do `__call__` e pelos atributos da instância, inclusive os de `__slots__`, e, quando é subclasse de tipo embutido, como `int` ou `NamedTuple`, também pelo valor; o `DataFrame` e a `Series` do pandas, pelo conteúdo de todas as células, pelo índice e pelos nomes e tipos das colunas; e o método ligado, pelo código do método e pelo dono: o objeto entra pelos atributos, e a classe do `classmethod`, só pelo nome. Editar a função, o `__call__`, o método ou um argumento do `partial`, ou mudar um atributo do objeto, muda a assinatura, e a execução recomeça. O que ela lê de fora do próprio código não entra: com outro valor numa variável global ou do escopo de fora, outro valor padrão de argumento ou outro corpo numa função que ela chama, a assinatura é a mesma, e a retomada aceita as linhas já concluídas, em que o campo foi pedido ou pulado pela condição anterior. Para mudar a condição por um desses caminhos, passe `resume=False` ou outro `checkpoint_path`. O bytecode muda de uma versão menor do Python para outra, como da 3.11 para a 3.12, e o checkpoint de um modelo com função não é retomado depois dessa troca. O mesmo vale para o modelo que entra por esses atributos sem função nenhuma, como o que só tem um conjunto de texto no `json_schema_extra`, quando um campo dele usa `Literal`, `Annotated` dentro de outro tipo, `Union` ou `Optional`: o `Literal` e, do Python 3.13 em diante, o `Annotated` entram pelo código de uma função interna do `typing`, e a união entra pelo nome da classe dela, que é `UnionType` até o 3.13 e `Union` no 3.14. O custo da assinatura, calculada antes da primeira linha, cresce exponencialmente quando a condição é um objeto chamável que guarda referência a vários outros, e eles se referenciam entre si ou são compartilhados (quando cada um referencia todos os outros, 7 objetos levaram 0,3 s, e 8, 2,4 s); nesse caso, escreva a condição como dict ou função simples.

Para inspecionar o que já foi processado, `read_df` carrega o arquivo com listas, dicts e textos nos tipos do modelo. Esse DataFrame também serve de entrada para a retomada, e aí o arquivo não é lido de novo:

```python
from dataframeit import read_df

df_parcial = read_df("checkpoint.csv", Model)
resultado = dataframeit(
    df_parcial, Model, PROMPT,
    resume=True, batch_size=100, checkpoint_path="checkpoint.csv",
)
```

Quando o provider informa uma falha que impede qualquer linha seguinte, como a cota de uso esgotada (`ProviderUsageLimitError`), o runtime do `codex` encerrado (`ProviderAbortError`) ou a montagem do modelo que falha (`ProviderBuildError`), a execução para de despachar linhas, grava o checkpoint e avisa quantas ficaram sem status. As colunas de controle ficam na saída. Em que casos rodar de novo com `resume=True` processa só as pendentes, e o que acontece com `reprocess_columns`, está em [Falhas que interrompem a execução](../reference/exceptions.md#falhas-que-interrompem-a-execucao).

## Tracking de Tokens

Monitore uso e custos com `track_tokens=True`:

```python
resultado = dataframeit(
    df,
    Model,
    PROMPT,
    track_tokens=True
)
```

Ao final, o DataFrameIt registra um resumo (sempre em português) no logger `dataframeit.stats`, em nível INFO. Sem logging configurado, o resumo sai em stderr; com logging configurado, sai pelos handlers da aplicação:

```
============================================================
ESTATISTICAS DE USO
============================================================
Modelo: gpt-6-luna
Total de tokens: 15,432
  - Input:  12,345 tokens
  - Output: 3,087 tokens
------------------------------------------------------------
METRICAS DE THROUGHPUT
------------------------------------------------------------
Tempo total: 45.2s
Workers paralelos: 5
Requisicoes: 100
  - RPM (req/min): 132.7
  - TPM (tokens/min): 20,478
============================================================
```

A seção de throughput só aparece com `parallel_requests > 1`. Linhas de cache e raciocínio aparecem quando o provider informa esses tokens. Com busca web, o resumo ganha a seção de buscas e créditos; com `claude_code`, o custo informado pelo SDK.

Para silenciar o resumo e manter as colunas de uso, suba o nível do logger:

```python
import logging

logging.getLogger("dataframeit.stats").setLevel(logging.WARNING)
```

### Colunas Adicionadas

O resultado registra o uso por linha; a [Referência LLM](../reference/llm-reference.md#colunas-adicionadas-automaticamente) define as colunas e como interpretar valores nulos ou zero em `_cached_input_tokens`.

### Calculando Custos

```python
resultado = dataframeit(df, Model, PROMPT, track_tokens=True)

# Exemplo: preços do gpt-6-luna
preco_input = 0.10 / 1_000_000    # $0.10 por 1M tokens
preco_output = 0.50 / 1_000_000   # $0.50 por 1M tokens

custo_input = resultado['_input_tokens'].sum() * preco_input
custo_output = resultado['_output_tokens'].sum() * preco_output
custo_total = custo_input + custo_output

print(f"Custo estimado: ${custo_total:.4f}")
```

## Cache de Prompt

Toda linha repete o mesmo começo de chamada: o schema do modelo Pydantic e o trecho do prompt antes de `{texto}`. Os providers de API cobram esse prefixo com desconto quando ele já está em cache, e o dataframeit monta as chamadas para aproveitar isso:

| Provider | O que o dataframeit faz |
|---|---|
| `anthropic` | Marca o fim da parte fixa do prompt com `cache_control`. O texto da linha vai num bloco seguinte, fora do cache. Com busca web, cada passo do agente também marca o fim da conversa, e o seguinte lê do cache o texto e as buscas anteriores; com `base_url` própria, essa segunda marca não é enviada. |
| `openai` | Do GPT-5.6 em diante, marca o fim da parte fixa com `prompt_cache_breakpoint`. Sem busca web, manda também `prompt_cache_options` com `mode: "explicit"`, e o texto da linha não é gravado no cache; com busca, o modo padrão da OpenAI grava a conversa de cada passo, que o seguinte lê. Nos modelos anteriores, o cache de prefixo é automático e gravar não tem custo extra. Em todos, envia `prompt_cache_key`, a mesma em todas as linhas, que nos modelos anteriores ao GPT-5.6 ajuda as chamadas a cair no mesmo servidor. Com `base_url` própria (servidor compatível com a API da OpenAI, ou o Azure), nada disso é enviado sozinho; ver [Cache no Azure](providers.md#cache-de-prompt-e-uso). |
| `google_genai` | O cache implícito dos modelos Gemini é automático; o prefixo já sai igual em todas as linhas. |
| `claude_code` | Marca o fim da parte fixa do prompt com `cache_control`, até antes da última palavra que precede `{texto}`. O CLI marca o schema e o fim do pedido, com validade de 5 minutos, que prevalece sobre `ENABLE_PROMPT_CACHING_1H`. `DISABLE_PROMPT_CACHING=1` no ambiente desliga os dois. |

Para o cache funcionar, coloque `{texto}` no **fim** do prompt, como o dataframeit já faz quando o template não tem `{texto}`. O que vem depois de `{texto}` muda com a linha e não é lido por outra. Prefixos curtos também ficam de fora: cada provider tem um tamanho mínimo, em geral entre 512 e 4096 tokens, conforme o modelo.

Na Anthropic, gravar no cache custa 1,25 vez o preço da entrada, e ler, no máximo um décimo dele. Na busca web, a entrada sai um pouco mais cara quando o agente não busca, ou busca uma vez só com texto curto; nos demais casos, sai mais barata.

Na OpenAI, do GPT-5.6 em diante, gravar também custa 1,25 vez o preço da entrada, e ler, 0,1 ou 0,05 vez, conforme o modelo. O mínimo é de 1.024 tokens, somados o schema e a parte fixa: abaixo dele, a chamada sem busca paga a entrada comum. O `prompt_cache_options` que você passar em `model_kwargs` prevalece, com a marca da parte fixa mantida: `ttl: "12h"`, só na Responses API (na chamada sem busca, passe também `use_responses_api=True`), guarda por mais tempo e grava a 2,5 vez. Com busca web, não use `mode: "explicit"`, que tira do cache a conversa entre os passos.

### Qual opção de cache usar

O GPT-5.6 em diante, no Azure ou num host regional da OpenAI, pede uma opção sua, o `prompt_cache_options`, dentro de `model_kwargs`:

| Onde o modelo roda | Sem busca web | Com `use_search=True` |
|---|---|---|
| OpenAI (`api.openai.com`), qualquer modelo | Nada a passar | Nada a passar |
| OpenAI em host regional (`base_url` com `eu.api.openai.com`, por exemplo), GPT-5.6 em diante | `{'mode': 'explicit'}` | `{'mode': 'implicit'}` |
| Azure, GPT-5.6 em diante, pago por uso (inclusive com `service_tier='flex'`) | `{'mode': 'explicit'}` | `{'mode': 'implicit'}` |
| Azure, GPT-6 em diante, provisionado (PTU) | `{'mode': 'explicit'}` | `{'mode': 'implicit'}` |
| Azure, GPT-5.6 provisionado (PTU) | Não passe | Não passe |
| Azure, modelos anteriores ao GPT-5.6 | Não passe: erro 400 em toda linha | Não passe: erro 400 em toda linha |
| Outros modelos do Foundry (DeepSeek, Grok, Llama, Mistral) | Não passe | Não passe |
| `anthropic`, `google_genai`, `codex`, `claude_code`, `antigravity` | Não passe: a opção é da OpenAI | Não passe: a opção é da OpenAI |

No Azure, vale o modelo que está no deployment, e não o nome dele. Sem saber qual é, não passe a opção: a extração funciona igual, só sai mais cara. O exemplo completo está em [Cache no Azure](providers.md#cache-de-prompt-e-uso).

Para conferir, rode umas 5 linhas com `parallel_requests=1`: com 1.024 tokens ou mais de schema e parte fixa, `_cached_input_tokens` deve ficar acima de zero da segunda linha em diante.

A coluna `_cached_input_tokens` (com `track_tokens=True`) mostra quantos tokens de entrada vieram do cache em cada linha. Nos providers `codex` e `antigravity`, o próprio runtime cuida do cache.

## Métricas de Throughput

A seção de throughput do resumo acima mostra as requisições e os tokens por minuto efetivos. Use esses números para calibrar `parallel_requests` e `rate_limit_delay` para os limites da sua conta.

## Configuração Otimizada

### Para Máxima Velocidade

```python
resultado = dataframeit(
    df,
    Model,
    PROMPT,
    parallel_requests=10,     # Muitos workers
    rate_limit_delay=0.0,     # Sem delay
    max_retries=5,            # Retry agressivo
    track_tokens=True
)
```

### Para Estabilidade

```python
resultado = dataframeit(
    df,
    Model,
    PROMPT,
    parallel_requests=3,      # Poucos workers
    rate_limit_delay=1.0,     # Delay conservador
    max_retries=3,
    base_delay=2.0,
    track_tokens=True
)
```

### Para Economia

No Azure OpenAI, o [lote](azure-batch.md) custa metade do preço e tem meta de 24 horas.

```python
resultado = dataframeit(
    df,
    Model,
    PROMPT,
    parallel_requests=1,      # Sequencial
    rate_limit_delay=1.5,     # Delay alto
    model='gpt-6-luna',       # Modelo barato
    track_tokens=True
)
```
