# Contribuindo com o DataFrameIt

Obrigado pelo interesse. Este guia cobre o ambiente, o fluxo de PR e as convenções do projeto.

## Ambiente

O projeto usa [uv](https://docs.astral.sh/uv/). Os testes e o build da documentação rodam com os mesmos extras que o CI usa:

```bash
git clone https://github.com/bdcdo/dataframeit.git
cd dataframeit

uv run --extra dev pytest                     # suíte de testes
uv run --extra dev --extra all --extra search-all --extra polars --extra excel --extra codex pytest --count=2 --repeat-scope=session  # suíte duas vezes no mesmo processo, sem pular teste
uv run --extra dev ruff check src tests example  # lint
uv run --extra docs mkdocs serve              # documentação em http://127.0.0.1:8000
```

O `uv run` instala as versões do `uv.lock`, as mesmas do CI. Quem muda uma dependência no `pyproject.toml` roda `uv lock` e manda o lock no mesmo PR, porque o CI reprova o lock desatualizado.

Os testes não chamam nenhum provider de verdade e não precisam de chave de API. Alguns testes só rodam com o extra correspondente instalado, como `--extra codex` ou `--extra search-all`; sem ele, são pulados.

A cobertura de ramos exigida, 100%, é a soma de duas execuções, como no CI: o ramo de `codex.py` que trata o SDK ausente só roda sem o extra `codex`, e o código que usa o SDK só roda com ele. O `--exact` tira do ambiente os pacotes dos extras não pedidos, que o `uv run` deixaria instalados. O relatório confronta as linhas gravadas com o fonte no disco quando é gerado, e um arquivo de `src/` editado durante a execução sai com linhas executadas dadas como não cobertas.

```bash
COVERAGE_FILE=.coverage.unit uv run --exact --extra dev --extra all --extra search-all pytest --cov --cov-report= --cov-fail-under=0
COVERAGE_FILE=.coverage.codex uv run --exact --extra dev --extra codex pytest --cov --cov-report= --cov-fail-under=0
uv run --extra dev coverage combine .coverage.unit .coverage.codex
uv run --extra dev coverage report  # exige 100%
```

### Pre-commit

Os hooks do [pre-commit](https://pre-commit.com/), definidos em `.pre-commit-config.yaml`, rodam a cada commit que toca `src/`, `tests/` ou `example/`. Eles fazem as conferências do job `quality` do CI, menos o `zizmor`. O `ruff format` reformata os arquivos e interrompe o commit; basta adicionar os arquivos reformatados e repetir. O hook `pytest-rapido` roda a suíte sem os testes lentos, listados no `.pre-commit-config.yaml`, e dispara também com `docs/` e os READMEs, cujos exemplos os testes rodam; a suíte completa fica com o CI e com os comandos `pytest` acima. A instalação é uma vez por clone:

```bash
uv run --extra dev pre-commit install
uv run --extra dev pre-commit run --all-files  # todos os hooks nos arquivos que os disparam
```

### Teste de mutação

O [mutmut](https://mutmut.readthedocs.io/) altera o código dos módulos listados em `only_mutate`, no `[tool.mutmut]` do `pyproject.toml`, e confere se algum teste falha com cada alteração. O workflow `mutation.yml` o roda toda segunda-feira e sob demanda, fora do CI do PR, porque leva minutos por módulo, e reprova quando algum mutante sobrevive. Antes dos testes, o `ty` confere os mutantes (`type_check_command`) e conta como detectado o que quebra um tipo, como o `None` no lugar do `False` num argumento `bool`. O sobrevivente que muda o resultado vira teste; o que não muda, como a troca de `strict=False` do `zip` pelo default, que é o mesmo, ganha um `# pragma: no mutate` na linha, com o motivo num comentário.

```bash
uv run --extra dev --extra all --extra search-all --extra polars --extra excel --extra codex --with mutmut==3.8.1 mutmut run
uv run --extra dev --with mutmut==3.8.1 mutmut results  # mutantes não mortos
uv run --extra dev --with mutmut==3.8.1 mutmut show <nome-do-mutante>  # a alteração
```

No macOS, rode com `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES`: sem ela, os processos que o mutmut cria por `fork` travam ou abortam, e os mutantes saem como timeout. O mutmut envolve cada função mutada num trampolim, que acrescenta quadros à pilha; por isso `_user_stacklevel`, que conta os quadros até `dataframeit()`, e a própria `dataframeit()`, cujo quadro ele procura, ficam fora da mutação, e os avisos dos módulos mutados usam `_user_stacklevel()` no lugar de um `stacklevel` fixo.

## Fluxo

1. Abra uma issue antes de uma mudança grande, para combinar o desenho.
2. Crie uma branch a partir da `main` com o prefixo do tipo de mudança: `feature/`, `fix/`, `docs/` ou `refactor/`.
3. Escreva o teste junto com a mudança. Uma correção de bug vem com o teste que falhava antes dela. Um aviso que escapa do teste o reprova: o aviso esperado fica num `pytest.warns` com `match`.
4. Abra o PR contra a `main`. O CI roda lint, a auditoria dos workflows pelo `zizmor`, testes em Python 3.11, 3.13 e 3.14, a suíte duas vezes no mesmo processo, que reprova o teste que só passa na primeira execução, os testes com as versões mínimas das dependências e o build da documentação. Fora o job das versões mínimas, o CI instala as versões do `uv.lock`. Toda segunda-feira, fora do CI do PR, o workflow `upgrade.yml` roda o `ty` e a suíte com as versões mais novas que o `pyproject.toml` aceita.

## Convenções

As regras de versionamento, de `CHANGELOG.md` e de escrita de documentação estão em [`CLAUDE.md`](CLAUDE.md), que vale para pessoas e para assistentes de código. Em resumo:

- Toda mudança de código entra no `CHANGELOG.md`, na seção `[Unreleased]`, no formato Keep a Changelog.
- A documentação descreve o estado atual. O histórico fica no `CHANGELOG.md` e no git, sem notas do tipo "desde a versão X".
- O número de versão só muda na preparação de um release.

Os workflows de `.github/workflows/` fixam cada action pelo SHA do commit, com a versão em comentário (`uses: dono/action@<sha> # v1.2.3`), e o `actions/checkout` leva `persist-credentials: false`. O passo `zizmor` do job `quality`, em `tests.yml`, reprova a action referida por tag ou branch no lugar do SHA, o `actions/checkout` sem a chave `persist-credentials` e a permissão de escrita no nível do workflow. O `zizmor --offline` não confere o comentário de versão e aceita `persist-credentials: true`, e essas duas partes da convenção ficam a cargo da revisão do PR. O mesmo comando do passo roda na máquina local.

Código, teste ou guia que depende de um campo ou função de uma integração (por exemplo, o `client` do `ChatAnthropic`) é conferido também no piso do `pyproject.toml` antes do push, porque o job `lowest-direct` instala o piso: `uv run --no-sync --with "langchain-anthropic==<piso>" pytest <arquivo de teste>` roda em segundos sobre o ambiente do projeto, sem mexer no `.venv`. Se o piso não tem o recurso, o PR sobe o piso e roda `uv lock`.

A documentação tem duas árvores com o mesmo conteúdo: `docs/` em português, que é o idioma padrão do site, e `docs/en/` em inglês. Uma mudança numa página vale para as duas.

## Áreas

### Saída estruturada da Anthropic

Com o Claude, a resposta estruturada sai da integração LangChain do provider por dois caminhos de `src/dataframeit`: a chamada direta (`build_structured_llm` e `call_langchain`, em `llm.py`), da extração sem busca, e o agente de busca (`build_search_agent` e `call_agent`, em `agent.py`), da extração com busca em todos os modos (por linha, por campo, por grupo, aninhado e por item). Os providers `claude_code` e `antigravity` não passam por aqui: o schema vai no prompt ou na linha de comando do CLI. O Claude no Microsoft Foundry (Azure) passa: é `provider="anthropic"` com o cliente `AnthropicFoundry` em `model_kwargs["client"]` (campo do `ChatAnthropic` desde o langchain-anthropic 1.7.13), e o `model` é o nome do deployment.

O Claude chega também por outros providers, e a regra vale pela classe do modelo LangChain, e não pelo nome do provider (`_claude_model_id`, em `llm.py`):

| `provider` | Classe | Modelo reconhecido | Saída nativa | Cache da parte fixa |
|---|---|---|---|---|
| `anthropic` | `ChatAnthropic` | Qualquer nome, como veio | Sim | Sim |
| `anthropic_bedrock`, `bedrock_mantle_anthropic` | `ChatAnthropicBedrock`, `ChatAnthropicMantle` (derivam do `ChatAnthropic`) | Qualquer nome, sem o prefixo e a versão do Bedrock | Com `structured_output` no perfil que o langchain-aws tem para o ID (`_native_output_supported`) | Sim |
| `google_anthropic_vertex` | `ChatAnthropicVertex` | Qualquer nome, sem a data depois de `@` | Não | Sim |
| `bedrock_converse`, `bedrock` | `ChatBedrockConverse`, `ChatBedrock` | ID com `anthropic.claude-`, ou o `base_model_id` do perfil de inferência de aplicação | Não | Não |

O `google_vertexai` (`ChatVertexAI`) serve só o Gemini. Nos modelos que não são o Claude, vale o padrão de cada integração.

Estado-alvo:

- Nas classes que derivam do `ChatAnthropic`, o schema que cabe na saída nativa (`native_structured_output`) vai por `output_config.format`, sem ferramenta da resposta.
- Fora da saída nativa, uma só regra, `forces_tool_choice`, decide se a ferramenta da resposta é forçada, na chamada direta e no agente. Ela não força no nome de modelo sem perfil na integração nem no langchain-anthropic (o deployment do Foundry com nome próprio, o ARN de um perfil de inferência do Bedrock ou o modelo lançado depois da versão instalada; vale o perfil que as integrações têm para o nome, e não o passado em `model_kwargs`), no modelo que recusa a ferramenta forçada (lista `_ANTHROPIC_NO_FORCED_TOOL`, da documentação da Anthropic, somada à lista privada do langchain-anthropic) nem quando o corpo da chamada leva thinking ligado, explícito ou ligado pela integração a partir de `reasoning_effort`/`effort`.
- Quando a regra diz "não forçar", a chamada direta monta a ferramenta sem `tool_choice` (`_unforced_tool_output`), e o agente só busca e responde por uma chamada final, que usa o mesmo modelo. A resposta sem a ferramenta volta ao modelo com o pedido de correção.

| Schema | Modelo | `thinking` ou esforço em `model_kwargs` | Chamada direta | Agente de busca |
|---|---|---|---|---|
| Cabe na saída nativa, em classe que deriva do `ChatAnthropic` e com o modelo que a aceita (ver a tabela de providers) | Qualquer | Qualquer | Saída nativa | Saída nativa (`ProviderStrategy`) |
| Fora da saída nativa | Nome sem perfil na integração nem no langchain-anthropic (deployment do Foundry com nome próprio, ARN do Bedrock, modelo novo) | Qualquer | Ferramenta sem forçar | Chamada final |
| Fora da saída nativa | Fable 5.1 e 5.2, Mythos 5.1 e 5.2, Opus 5.5, Sonnet 5.5 | Qualquer | Ferramenta sem forçar | Chamada final |
| Fora da saída nativa | Os demais | `thinking` `enabled` ou `adaptive` (no `thinking` do `ChatAnthropic`, em `additional_model_request_fields` no Converse ou em `model_kwargs` no Vertex e no `bedrock`) | Ferramenta sem forçar | Chamada final |
| Fora da saída nativa | Os demais, com `xhigh` no perfil (Opus 4.7 e 4.8, Opus 5, Sonnet 5, Fable 5) | `reasoning_effort` ou `effort`, sem `thinking` | Ferramenta sem forçar | Chamada final |
| Fora da saída nativa | Os demais | Nenhum, `thinking` `disabled`, ou esforço num modelo sem `xhigh` no perfil (Opus 4.5 e 4.6, Sonnet 4.6, Haiku 5.5) | Ferramenta forçada (`tool_choice` `tool`) | Ferramenta forçada (`ToolStrategy`, `tool_choice` `any`) |

Definição de pronto:

- [x] Nenhum corpo de chamada força a ferramenta num modelo da lista que a recusa.
- [x] Nenhum corpo de chamada força a ferramenta com `thinking` `enabled` ou `adaptive`.
- [x] Nenhum corpo de chamada força a ferramenta num nome de modelo sem perfil no langchain-anthropic, como o deployment do Foundry que não leva o ID do modelo.
- [x] O Claude pelo `anthropic_bedrock`, `bedrock_mantle_anthropic`, `bedrock_converse`, `bedrock` e `google_anthropic_vertex` segue a mesma regra, com a saída nativa e o cache nas classes indicadas na tabela de providers (testes sem rede em `tests/test_claude_em_outros_providers.py`, no job `claude-cloud` e no `upgrade.yml`, com o grupo de dependências `claude-cloud`).
- [x] O pedido pelo `AnthropicFoundry`, com o token do Entra ID, sai para o endpoint `/anthropic/v1/messages` do recurso com a saída nativa ou a ferramenta sem forçar, e a resposta é lida (teste sem rede, com o transporte do cliente interceptado).
- [x] A chamada direta e o agente decidem pela mesma função, `forces_tool_choice`, e o caminho de cada linha da tabela acima confere com ela.
- [x] A resposta que vem sem a ferramenta volta ao modelo com o texto dela e o pedido de correção, nos dois caminhos, e conta no teto de `max_retries`.
- [x] O modelo e a configuração que já forçavam a ferramenta e funcionavam continuam a forçá-la, salvo motivo registrado nesta seção.
- [x] Os testes de `tests/test_saida_estruturada_anthropic.py` montam o corpo real do langchain-anthropic, sem rede, para a matriz de modelos e configurações, na chamada direta e no agente, e reprovam a volta dos casos acima. O `upgrade.yml` os roda com a versão mais nova da integração.

Limites conhecidos:

- A lista de modelos que recusam a ferramenta forçada é mantida à mão. Um modelo novo que a recuse, que esteja no perfil do langchain-anthropic e não esteja nela nem na lista privada da integração falha com erro 400 até entrar. O modelo novo que ainda não tem perfil na integração vai sem a ferramenta forçada.
- O perfil da integração casa o nome exato, e o nome sem perfil não força a ferramenta também no modelo que a aceitaria. Deixam de forçá-la os modelos, aliases e IDs com data que a versão instalada do langchain-anthropic não lista, como o `claude-sonnet-4-5`, o `claude-opus-4-1`, o `claude-sonnet-4-5-20250929` e o `claude-mythos-preview`: sem saber o modelo, a regra fica com o que todo modelo aceita, e a resposta que vem sem a ferramenta volta ao modelo com o pedido de correção.
- No Foundry, o caminho com o `AnthropicFoundry` foi conferido só sem rede, com o corpo e os cabeçalhos do SDK. Nenhuma chamada real confirmou o Foundry: que ele aceita a saída nativa vem da documentação da Microsoft, e que ele recusa a chave em `Authorization: Bearer` (o `ChatAnthropic` com `base_url` e `api_key`) vem do SDK da Anthropic, que a manda em `x-api-key` para o Foundry.
- O thinking ligado a partir do esforço segue a regra do langchain-anthropic 1.9.1: só com `xhigh` no perfil do modelo. Se a integração mudar a regra, os testes da matriz reprovam no `upgrade.yml`.
- Pela documentação da Anthropic, o thinking adaptive não impede a ferramenta forçada: a API a aceita, e a resposta forçada sai sem raciocínio. O Opus 5 e o Haiku 5.5, que pensam por padrão, seguem com a ferramenta forçada e respondem sem raciocinar quando a configuração não pede thinking nem esforço. A documentação não diz se o Sonnet 5, o Fable 5 e o Mythos 5 aceitam a ferramenta forçada; eles não estão na lista dos que a recusam e seguem forçando, sem confirmação por chamada real.
- O Haiku 5.5 e o Mythos 5 não têm níveis de esforço (`reasoning_effort_levels`) no perfil do langchain-anthropic 1.9.1, e com esforço a integração não liga o thinking: a ferramenta continua forçada.
- O Claude pelo Bedrock e pelo Vertex AI foi conferido só sem rede, com o corpo que o langchain-aws 1.10.3 e o langchain-google-vertexai 3.3.0 montam. Que a saída nativa e o cache por marcador valem no `bedrock-runtime` e no Mantle vem da documentação da Anthropic (páginas do Claude no Amazon Bedrock e de structured outputs), sem chamada real.
- O `bedrock_converse` e o `google_anthropic_vertex` respondem por tool calling também quando o schema cabe na saída nativa. O Converse tem saída nativa (`outputConfig`, `method="json_schema"`), mas manda o schema sem tirar as restrições de valor que a API não aceita, como `ge` e `max_length`; o `ChatAnthropicVertex` não tem o método. O Converse também não leva o cache da parte fixa: ele descarta o `cache_control`, e o dataframeit não manda o `cachePoint` do Converse.
- O ARN de um perfil de inferência no `anthropic_bedrock` e no `bedrock_mantle_anthropic` não diz qual é o modelo: a resposta vem pela ferramenta, sem forçar. O modelo que o perfil do langchain-aws não lista, como o Mythos 5.1 no Mantle, também fica sem a saída nativa. No `bedrock_converse` e no `bedrock`, o `base_model_id` informa o modelo; sem ele, o ARN não é reconhecido como Claude e vale o padrão da integração.
- O provider `azure_ai` do `init_chat_model` (langchain-azure-ai) vai pela API compatível com a da OpenAI do Foundry, e não pela Messages API; a classe do langchain-azure-ai para o Claude (`AzureAIAnthropicChatModel`) não tem provider no `init_chat_model`.

## Exemplos

Os notebooks de `example/` são versionados sem saídas. O teste `tests/test_exemplos.py` confere que eles usam só parâmetros que existem em `dataframeit()`. O `ruff check` confere os exemplos só com as regras de correção, listadas em `example/ruff.toml`, sem as de estilo de biblioteca, como docstring e anotação de tipo.
