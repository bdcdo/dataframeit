# Lote no Azure OpenAI

O Azure OpenAI processa um arquivo de pedidos em segundo plano e cobra metade do preço do Global Standard. A meta é terminar em 24 horas, mas não há garantia: o lote que atrasa continua rodando. Serve para bases grandes sem pressa. Para testar o prompt, use o `dataframeit()` com poucas linhas antes.

São duas etapas, que podem ficar em dias diferentes: `submit_batch()` envia as linhas, e `collect()` traz as respostas. Validação, checkpoint e formato da saída são os do `dataframeit()`.

## Criar o deployment

O lote precisa de um deployment próprio. O deployment comum (Global Standard) não aceita lote, e o de lote não aceita chamadas comuns.

1. No [portal do Foundry](https://ai.azure.com), implante o modelo e escolha o tipo **Global Batch** ou **Data Zone Batch**.
2. Anote o nome do deployment, que vai em `azure_deployment`.
3. Confira a cota de tokens enfileirados. A Microsoft recomenda ligar a cota dinâmica.

No Global Batch, o texto pode ser processado em qualquer região do Azure, mesmo com o recurso em Brazil South. No Data Zone Batch, só dentro da zona do recurso (Estados Unidos ou União Europeia). Nenhum dos dois serve para dados que não podem sair do Brasil.

## Enviar

```python
import pandas as pd
from typing import Literal
from pydantic import BaseModel
from dataframeit import submit_batch

class Decisao(BaseModel):
    resultado: Literal['procedente', 'improcedente', 'parcial']

PROMPT = "Classifique o resultado da decisão.\n\n{texto}"
df = pd.read_parquet('decisoes.parquet')  # com a coluna 'texto'

job = submit_batch(
    df, Decisao, PROMPT,
    model='gpt-5.4-mini',  # o ID do modelo
    checkpoint_path='decisoes_lote.parquet',
    model_kwargs={
        'azure_endpoint': 'https://<seu-recurso>.openai.azure.com/',
        'azure_deployment': '<nome-do-deployment-de-lote>',
        'api_version': '<versão-da-api>',
    },
)
print(job.id)
print(job.status())  # BatchStatus(state='in_progress', total=1000, completed=120, failed=0)
```

A chave vem de `AZURE_OPENAI_API_KEY` ou de `api_key`. Com o Microsoft Entra ID, passe `azure_ad_token_provider`, como em [Azure OpenAI](providers.md#azure-openai).

No [endpoint v1](providers.md#endpoint-v1), que a Microsoft recomenda para os modelos novos, o `model` é o nome do deployment:

```python
job = submit_batch(
    df, Decisao, PROMPT,
    provider='openai',
    model='<nome-do-deployment-de-lote>',
    checkpoint_path='decisoes_lote.parquet',
    api_key='sua-chave',
    model_kwargs={'base_url': 'https://<seu-recurso>.openai.azure.com/openai/v1/'},
)
```

## Recolher

```python
resultado = job.collect()
```

Antes de o lote terminar, `collect()` levanta `BatchNotReadyError` com o andamento. `collect(wait=True)` consulta o lote a cada 60 segundos até ele terminar. As respostas são gravadas no `checkpoint_path`, e recolher de novo lê o arquivo, sem ir à rede.

## Reabrir o notebook

Rode de novo a célula do `submit_batch()` com os mesmos argumentos. Ela não envia outro lote: o ID fica em `<checkpoint_path>.batch.json`, e a função devolve o lote já enviado. Não é preciso guardar o ID à mão. Depois do recolhimento, a mesma célula devolve um job sem lote (`id` é `None`), e `collect()` lê o checkpoint.

A credencial pode mudar entre o envio e o recolhimento, como um token do Entra ID renovado. A exceção é a credencial passada em `default_headers`, que conta como configuração: com ela trocada, o lote não é reencontrado.

Não edite o arquivo do checkpoint nem apague o `.batch.json` com um lote em andamento: sem o `.batch.json`, a mesma célula envia e paga outro lote. Enquanto ele existe, o `dataframeit()` recusa o mesmo `checkpoint_path`.

## Erros e linhas pendentes

| Situação | O que acontece | O que fazer |
|----------|----------------|-------------|
| Resposta fora do modelo Pydantic, ou pedido recusado (como pelo filtro de conteúdo) | A linha fica com status `'error'` e o motivo em `_error_details` | Refazer com um deployment comum, como abaixo |
| Lote expirado ou cancelado, ou falha transitória numa linha | As respostas prontas são gravadas, e as outras linhas ficam sem status, com aviso | Repetir o `submit_batch()`, que envia só as pendentes |
| Cota de tokens enfileirados excedida | `BatchError` no envio ou no recolhimento, conforme a região; nenhuma linha é processada | Esperar os outros lotes, aumentar a cota ou dividir a base; depois, repetir o `submit_batch()` |
| O Azure não confirma a criação do lote (queda de rede) | `BatchError`; nada é reenviado | Repetir o `submit_batch()`, que procura o lote no Azure. Se ele não aparecer, a mensagem diz como conferir no portal e liberar o envio |
| Prompt, modelo, schema ou textos mudaram com o lote em andamento | `BatchError` | Recolher com os argumentos originais ou usar outro `checkpoint_path` |

### Refazer as linhas com erro

O lote faz uma tentativa por linha e nunca chama outro deployment por conta própria, porque essa chamada custa o preço cheio. A decisão de refazer é sua.

Antes, repita o `submit_batch()` até não sobrar linha sem status: o `dataframeit()` processa também essas linhas, a preço cheio. Para refazer as linhas com erro, limpe o status delas e use um deployment comum, a preço cheio:

```python
from dataframeit import dataframeit

if '_dataframeit_status' in resultado.columns:
    com_erro = resultado['_dataframeit_status'] == 'error'
    resultado.loc[com_erro, ['_dataframeit_status', '_error_details']] = None
    resultado = dataframeit(
        resultado, Decisao, PROMPT,
        batch_size=100,
        checkpoint_path='decisoes_refeitas.parquet',
        provider='azure_openai',
        model='gpt-5.4-mini',
        model_kwargs={
            'azure_endpoint': 'https://<seu-recurso>.openai.azure.com/',
            'azure_deployment': '<nome-do-deployment-comum>',
            'api_version': '<versão-da-api>',
        },
    )
```

O resultado refeito fica no `checkpoint_path` novo. O do lote continua com os erros, e é ele que `collect()` devolve.

## Arquivos no Azure

O arquivo de entrada, com os textos, e os de resultado, com as respostas, ficam no Azure sem prazo. O `dataframeit` não pede expiração nem os apaga depois do recolhimento. Se os dados forem sensíveis, apague os arquivos no portal ou com o SDK da OpenAI, **depois** do `collect()`: sem o arquivo de resultado, as respostas se perdem.

```python
from openai import OpenAI

client = OpenAI(
    base_url='https://<seu-recurso>.openai.azure.com/openai/v1/',
    api_key='sua-chave',
)
lote = client.batches.retrieve(job.id)
for arquivo in (lote.input_file_id, lote.output_file_id, lote.error_file_id):
    if arquivo:
        client.files.delete(arquivo)
```

O `job` é o do envio. Se o notebook foi reaberto depois do recolhimento, `job.id` é `None`: pegue o ID do lote no portal.

## Limites

- Até 100.000 linhas e 200 MB por lote. Acima disso, divida a base, com um `checkpoint_path` para cada parte.
- Um recurso guarda até 500 arquivos de entrada de lote ([como apagar](#arquivos-no-azure)).
- Sem busca web, `reprocess_columns` nem streaming. A entrada não pode trazer a coluna de status.
- Para cancelar um lote, use o portal do Foundry. O trabalho já feito é cobrado, e `collect()` o traz.
- Só o Azure OpenAI é aceito. A API da OpenAI (`api.openai.com`) e o `azure_ai` são recusados.

## Modelos e regiões

Consulta em 26/12/2026 à [documentação do lote](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/batch) e à [de cotas](https://learn.microsoft.com/en-us/azure/foundry/openai/quotas-limits). O `dataframeit` não confere o modelo: quem decide é o Azure.

| Modelo | Versão | Global Batch | Data Zone Batch |
|--------|--------|--------------|-----------------|
| `gpt-5.4` | 2026-03-05 | Sim | Só nos EUA |
| `gpt-5.4-mini` | 2026-03-17 | Sim | Só nos EUA |
| `gpt-5.1` | 2025-11-13 | Sim | Só nos EUA |
| `gpt-5` | 2025-08-07 | Sim | Só nos EUA |
| `o3` | 2025-04-16 | Sim | EUA e UE |
| `o4-mini` | 2025-04-16 | Sim | EUA e UE |
| `o3-mini` | 2025-01-31 | Sim | Só nos EUA |
| `gpt-4.1`, `gpt-4.1-mini`, `gpt-4.1-nano` | 2025-04-14 | Sim | EUA e UE |
| `gpt-4o` | 2024-08-06 e 2024-11-20 | Sim | EUA e UE |
| `gpt-4o` | 2024-05-13 | Sim | Não |
| `gpt-4o-mini` | 2024-07-18 | Sim | EUA e UE |

O Global Batch está em 22 regiões, entre elas Brazil South, East US 2 e Sweden Central. O Data Zone Batch não está em Brazil South.

As duas páginas da Microsoft divergem: a de cotas lista também `gpt-5.2`, `gpt-5.4-nano` e `gpt-5.5`, que não estão na tabela de regiões. Confira no portal, ao criar o deployment, o que a sua região oferece.

Para os modelos a partir do GPT-5.6, o desconto do Azure é o [processamento Flex](flex.md#azure).
