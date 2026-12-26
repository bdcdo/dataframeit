# Flex Processing

Flex charges 50% of the normal price, on input and output, in exchange for slower responses with no capacity guarantee. The call is still synchronous: just pass `service_tier='flex'` in `model_kwargs`. The model is the same, and so is the quality of the response.

It suits runs that can take a while, such as coding a whole dataset overnight. The subscription providers (`claude_code`, `codex` and `antigravity`) do not use `service_tier`.

| Provider | How the request carries the tier | Status |
|---|---|---|
| `azure_openai` and `openai` with an Azure `base_url` | `service_tier` in the body | Preview |
| `openai` | `service_tier` in the body | To be retired, no date yet |
| `google_genai` | `serviceTier` in the body | Preview |
| `google_vertexai` | `X-Vertex-AI-LLM-Shared-Request-Type` header | Preview |

## Azure

### 1. Create the deployment

In the Foundry portal, deploy a [model with Flex](#models-with-flex-on-azure) using the **Global Standard** deployment type. The same deployment serves Flex and normal calls, and both share its quota.

!!! warning "Data that must stay in Brazil"
    Global Standard may process the request in any Azure region, even with the resource in Brazil South. If the data cannot leave the country, use the "Standard" deployment type, which has no Flex: see [Brazilian region](providers.md#azure-brazil-south).

### 2. Run with `service_tier='flex'`

Through the [v1 endpoint](providers.md#v1-endpoint), with an API key:

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='openai',
    model='<deployment-name>',
    api_key='your-key',
    model_kwargs={
        'base_url': 'https://<your-resource>.openai.azure.com/openai/v1/',
        'service_tier': 'flex',
        'timeout': 900,           # seconds per call
        'prompt_cache_options': {'mode': 'explicit'},  # with use_search=True, 'implicit'
    },
    max_retries=6,
    base_delay=10,
    max_delay=600,
    batch_size=50,
    checkpoint_path='output.csv',
)
```

With Microsoft Entra ID, drop `api_key` from the call and pass the token function in `model_kwargs`:

```python
from azure.identity import DefaultAzureCredential, get_bearer_token_provider  # pip install azure-identity

model_kwargs={
    'base_url': 'https://<your-resource>.openai.azure.com/openai/v1/',
    'api_key': get_bearer_token_provider(DefaultAzureCredential(), 'https://ai.azure.com/.default'),
    'service_tier': 'flex',
    'timeout': 900,
    'prompt_cache_options': {'mode': 'explicit'},  # with use_search=True, 'implicit'
}
```

Through the [`azure_openai`](providers.md#azure-openai) provider, with an API key:

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='azure_openai',
    model='gpt-6-luna',  # the model ID
    api_key='your-key',
    model_kwargs={
        'azure_endpoint': 'https://<your-resource>.openai.azure.com/',
        'azure_deployment': '<deployment-name>',
        'api_version': '<api-version>',
        'service_tier': 'flex',
        'timeout': 900,
        'prompt_cache_options': {'mode': 'explicit'},  # with use_search=True, 'implicit'
    },
    max_retries=6,
    base_delay=10,
    max_delay=600,
    batch_size=50,
    checkpoint_path='output.csv',
)
```

With Entra ID, replace `api_key` with `azure_ad_token_provider` in `model_kwargs`:

```python
'azure_ad_token_provider': get_bearer_token_provider(
    DefaultAzureCredential(), 'https://cognitiveservices.azure.com/.default'
),
```

Microsoft's documentation only has Flex examples on the v1 endpoint and does not say which `api_version` accepts it. When in doubt, prefer v1.

### 3. Check which tier served the call

The `service_tier` field of the response tells which tier processed it. `dataframeit` does not store it in the result; check it with a one-off call, using the same parameters:

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model='<deployment-name>',
    api_key='your-key',
    base_url='https://<your-resource>.openai.azure.com/openai/v1/',
    service_tier='flex',
    timeout=900,
)
print(llm.invoke('Answer ok.').response_metadata['service_tier'])  # flex
```

For the whole run, look in the Azure portal:

- **Usage:** in the resource, under **Metrics**, the **Azure OpenAI Requests** metric with the filter `ServiceTierRequest` equal to `flex`.
- **Billing:** in **Cost analysis**, group by **Meter**. Flex has its own meters.

### Models with Flex on Azure

Checked on 2026-12-26 in the [official region table](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure-region-availability?pivots=standard#flex-processing-for-global-standard-preview). The list changes: check the table before creating the deployment.

| Model | Version | Regions |
|---|---|---|
| `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra` | 2026-07-09 | 28, including `brazilsouth` |
| `gpt-6-astra` | 2026-09-03 | 28, including `brazilsouth` |
| `gpt-6-luna`, `gpt-6-sol` | 2026-09-22 | 28, including `brazilsouth` |
| `gpt-6.1-sol` | 2026-09-29 | 28, including `brazilsouth` |
| `gpt-6.2-astra`, `gpt-6.2-sol` | 2026-11-17 | 27, including `brazilsouth` but not `eastus2` |

For a model outside the list, Azure responds 400 and does not fall back to the normal price: every row fails. A text too long for Flex on that model also gets a 400. Run a sample before the whole dataset.

### Flex or batch

The model decides: on the same date, Azure's Flex and Batch lists for OpenAI models do not overlap. Flex starts at GPT-5.6, and Batch goes up to GPT-5.4. The batch also charges half the price, but its target is 24 hours: see [Azure OpenAI Batch](azure-batch.md).

## OpenAI

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='openai',
    model='gpt-6-luna',
    model_kwargs={'service_tier': 'flex', 'timeout': 900},
    max_retries=6,
    base_delay=10,
    max_delay=600,
    batch_size=50,
    checkpoint_path='output.csv',
)
```

- OpenAI [will retire Flex](https://developers.openai.com/api/docs/guides/flex-processing), with no date yet, and will not bring it to new models. `gpt-6.2-sol`, `gpt-6.2-astra` and `gpt-6.3-astra` have no Flex on the OpenAI API, although Azure offers it on the first two. The [pricing page](https://developers.openai.com/api/docs/pricing) shows the models that have it.
- To check the tier, use the one-off call from the Azure section, without `base_url`.

## Google Gemini

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='google_genai',
    model='gemini-3.8-flash',
    model_kwargs={'service_tier': 'flex', 'timeout': 900},
    max_retries=6,
    base_delay=10,
    max_delay=600,
    batch_size=50,
    checkpoint_path='output.csv',
)
```

- Google expects 1 to 15 minutes per response and recommends a timeout of 10 minutes or more.
- For a model without Flex, the Gemini API responds 400 **or serves the call at the normal price, without warning**. Check first that the model is on the [list](https://aistudio.google.com/docs/flex-inference).
- LangChain does not pass on the tier that served the call. Check it with a one-off call through Google's SDK:

```python
from google import genai

client = genai.Client()
response = client.models.generate_content(
    model='gemini-3.8-flash',
    contents='Answer ok.',
    config={'service_tier': 'flex'},
)
print(response.usage_metadata.service_tier)
```

### Vertex AI

Use `provider='google_vertexai'` with the same `service_tier='flex'`. Flex on Vertex AI [only exists in the `global` region](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/flex-paygo), which is the default. It does not work with another region in `location` or in the `GOOGLE_CLOUD_LOCATION` variable, such as `southamerica-east1`. The maximum time per call is 30 minutes. In the API response, `usageMetadata.trafficType` is `ON_DEMAND_FLEX` when Flex served the call.

## Wait parameters

Without capacity, OpenAI and Azure respond 429, and the rejected attempt is not billed. The Gemini API responds 503 or 429. `dataframeit` retries on its own, but the defaults (`max_retries=3`, `max_delay=30`) give up after about 3 seconds or, when the API asks for a longer wait, after about a minute.

| Parameter | Suggested value | Why |
|---|---|---|
| `max_delay` | `600` | Cap on each wait. OpenAI gives a `Retry-After` of 300 seconds as an example, which the default of 30 would cut short |
| `max_retries` | `6` | Total attempts, counting the first |
| `base_delay` | `10` | Without `Retry-After`, waits 10, 20, 40, 80 and 160 seconds, about 5 minutes in total |
| `timeout`, in `model_kwargs` | `900` | Seconds per call. Flex takes longer than normal |
| `batch_size` and `checkpoint_path` | `50` and a file | Keep the progress of a long run |

With a `Retry-After` of 300 seconds on every attempt, a row takes about 25 minutes to fail. When it fails with a 429, `dataframeit` also [reduces the workers](performance.md#auto-reduction-on-rate-limits).

## Finishing at the normal price

`dataframeit` does not switch tiers on its own, because that would double the cost without you asking. `service_tier` is not part of the checkpoint signature, so switching keeps what is already done.

- **Interrupted run:** run the same call with another `service_tier`. The rows without a status are processed in the new tier.
- **Rows with an error:** resuming leaves them as they are. Clear their status first:

```python
from dataframeit import read_df

df = read_df('output.csv', Model)
failed = df['_dataframeit_status'] == 'error'
df.loc[failed, ['_dataframeit_status', '_error_details']] = None

# Repeat the call with this df, the same checkpoint_path and the normal tier
```

The normal tier is `'default'` on OpenAI and Azure and `'standard'` on Gemini. Without `service_tier`, the tier configured in the OpenAI project or in the Azure deployment applies, which may be Priority, a more expensive one.

## Tokens and cost

The token columns count the same in any tier, including `_cached_input_tokens` and `_reasoning_tokens`. To [estimate the cost](performance.md#calculating-costs), use the Flex prices. The prompt cache discount adds to it on OpenAI and Azure; on Azure, caching the fixed part depends on `prompt_cache_options`, as in the examples above ([which option to use](performance.md#which-cache-option-to-use)).
