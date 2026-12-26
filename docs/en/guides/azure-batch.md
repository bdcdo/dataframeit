# Azure OpenAI Batch

Azure OpenAI processes a file of requests in the background and charges half the Global Standard price. The target is to finish within 24 hours, with no guarantee: a late batch keeps running. It suits large datasets with no rush. To test the prompt, run `dataframeit()` on a few rows first.

There are two steps, which can happen on different days: `submit_batch()` sends the rows, and `collect()` brings the responses. Validation, checkpoint and output format are the same as in `dataframeit()`.

## Create the deployment

The batch needs its own deployment. A regular deployment (Global Standard) does not accept batches, and a batch deployment does not accept regular calls.

1. In the [Foundry portal](https://ai.azure.com), deploy the model and choose the **Global Batch** or **Data Zone Batch** type.
2. Note the deployment name, which goes in `azure_deployment`.
3. Check the enqueued token quota. Microsoft recommends turning on dynamic quota.

With Global Batch, the text may be processed in any Azure region, even with the resource in Brazil South. With Data Zone Batch, only within the resource's zone (United States or European Union). Neither suits data that cannot leave Brazil.

## Submit

```python
import pandas as pd
from typing import Literal
from pydantic import BaseModel
from dataframeit import submit_batch

class Decision(BaseModel):
    outcome: Literal['granted', 'denied', 'partial']

PROMPT = "Classify the outcome of the decision.\n\n{texto}"
df = pd.read_parquet('decisions.parquet')  # with a 'text' column

job = submit_batch(
    df, Decision, PROMPT,
    model='gpt-5.4-mini',  # the model ID
    checkpoint_path='decisions_batch.parquet',
    model_kwargs={
        'azure_endpoint': 'https://<your-resource>.openai.azure.com/',
        'azure_deployment': '<batch-deployment-name>',
        'api_version': '<api-version>',
    },
)
print(job.id)
print(job.status())  # BatchStatus(state='in_progress', total=1000, completed=120, failed=0)
```

The key comes from `AZURE_OPENAI_API_KEY` or `api_key`. With Microsoft Entra ID, pass `azure_ad_token_provider`, as in [Azure OpenAI](providers.md#azure-openai).

On the [v1 endpoint](providers.md#v1-endpoint), which Microsoft recommends for new models, `model` is the deployment name:

```python
job = submit_batch(
    df, Decision, PROMPT,
    provider='openai',
    model='<batch-deployment-name>',
    checkpoint_path='decisions_batch.parquet',
    api_key='your-key',
    model_kwargs={'base_url': 'https://<your-resource>.openai.azure.com/openai/v1/'},
)
```

## Collect

```python
result = job.collect()
```

Before the batch finishes, `collect()` raises `BatchNotReadyError` with the progress. `collect(wait=True)` checks the batch every 60 seconds until it finishes. The responses are saved to `checkpoint_path`, and collecting again reads the file, without going to the network.

## Reopen the notebook

Run the `submit_batch()` cell again with the same arguments. It does not send another batch: the ID is stored in `<checkpoint_path>.batch.json`, and the function returns the batch already sent. You do not need to keep the ID yourself. After collecting, the same cell returns a job with no batch (`id` is `None`), and `collect()` reads the checkpoint.

The credential may change between submitting and collecting, such as a renewed Entra ID token. The exception is a credential passed in `default_headers`, which counts as configuration: if it changes, the batch is not found again.

Do not edit the checkpoint file or delete the `.batch.json` while a batch is running: without the `.batch.json`, the same cell sends and pays for another batch. While it exists, `dataframeit()` refuses the same `checkpoint_path`.

## Errors and pending rows

| Situation | What happens | What to do |
|-----------|--------------|------------|
| Response outside the Pydantic model, or refused request (such as by the content filter) | The row gets status `'error'`, with the reason in `_error_details` | Redo it with a regular deployment, as below |
| Expired or cancelled batch, or transient failure on a row | The finished responses are saved, and the other rows stay without a status, with a warning | Repeat `submit_batch()`, which sends only the pending rows |
| Enqueued token quota exceeded | `BatchError` on submit or on collect, depending on the region; no row is processed | Wait for other batches, raise the quota or split the data; then repeat `submit_batch()` |
| Azure does not confirm the batch creation (network drop) | `BatchError`; nothing is sent again | Repeat `submit_batch()`, which looks for the batch on Azure. If it does not show up, the message says how to check the portal and allow a new submission |
| Prompt, model, schema or texts changed while the batch is running | `BatchError` | Collect with the original arguments or use another `checkpoint_path` |

### Redo the rows with errors

The batch makes one attempt per row and never calls another deployment on its own, because that call costs full price. Redoing them is your decision.

First, repeat `submit_batch()` until no row is left without a status: `dataframeit()` also processes those rows, at full price. To redo the rows with errors, clear their status and use a regular deployment, at full price:

```python
from dataframeit import dataframeit

if '_dataframeit_status' in result.columns:
    failed = result['_dataframeit_status'] == 'error'
    result.loc[failed, ['_dataframeit_status', '_error_details']] = None
    result = dataframeit(
        result, Decision, PROMPT,
        batch_size=100,
        checkpoint_path='decisions_redone.parquet',
        provider='azure_openai',
        model='gpt-5.4-mini',
        model_kwargs={
            'azure_endpoint': 'https://<your-resource>.openai.azure.com/',
            'azure_deployment': '<regular-deployment-name>',
            'api_version': '<api-version>',
        },
    )
```

The redone result goes to the new `checkpoint_path`. The batch one keeps the errors, and it is the one `collect()` returns.

## Files on Azure

The input file, with the texts, and the result files, with the responses, stay on Azure with no expiration. `dataframeit` does not request one, nor does it delete them after collecting. If the data is sensitive, delete the files in the portal or with the OpenAI SDK, **after** `collect()`: without the result file, the responses are lost.

```python
from openai import OpenAI

client = OpenAI(
    base_url='https://<your-resource>.openai.azure.com/openai/v1/',
    api_key='your-key',
)
batch = client.batches.retrieve(job.id)
for file_id in (batch.input_file_id, batch.output_file_id, batch.error_file_id):
    if file_id:
        client.files.delete(file_id)
```

`job` is the one from the submission. If the notebook was reopened after collecting, `job.id` is `None`: get the batch ID in the portal.

## Limits

- Up to 100,000 rows and 200 MB per batch. Above that, split the data, with one `checkpoint_path` per part.
- A resource holds up to 500 batch input files ([how to delete them](#files-on-azure)).
- No web search, `reprocess_columns` or streaming. The input cannot carry the status column.
- To cancel a batch, use the Foundry portal. Work already done is charged, and `collect()` brings it.
- Only Azure OpenAI is accepted. The OpenAI API (`api.openai.com`) and `azure_ai` are refused.

## Models and regions

Checked on 2026-12-26 against the [batch documentation](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/batch) and the [quota documentation](https://learn.microsoft.com/en-us/azure/foundry/openai/quotas-limits). `dataframeit` does not check the model: Azure decides.

| Model | Version | Global Batch | Data Zone Batch |
|-------|---------|--------------|-----------------|
| `gpt-5.4` | 2026-03-05 | Yes | US only |
| `gpt-5.4-mini` | 2026-03-17 | Yes | US only |
| `gpt-5.1` | 2025-11-13 | Yes | US only |
| `gpt-5` | 2025-08-07 | Yes | US only |
| `o3` | 2025-04-16 | Yes | US and EU |
| `o4-mini` | 2025-04-16 | Yes | US and EU |
| `o3-mini` | 2025-01-31 | Yes | US only |
| `gpt-4.1`, `gpt-4.1-mini`, `gpt-4.1-nano` | 2025-04-14 | Yes | US and EU |
| `gpt-4o` | 2024-08-06 and 2024-11-20 | Yes | US and EU |
| `gpt-4o` | 2024-05-13 | Yes | No |
| `gpt-4o-mini` | 2024-07-18 | Yes | US and EU |

Global Batch is available in 22 regions, including Brazil South, East US 2 and Sweden Central. Data Zone Batch is not available in Brazil South.

The two Microsoft pages disagree: the quota page also lists `gpt-5.2`, `gpt-5.4-nano` and `gpt-5.5`, which are not in the region table. When creating the deployment, check in the portal what your region offers.

For models from GPT-5.6 onward, the Azure discount is [Flex processing](flex.md#azure).
