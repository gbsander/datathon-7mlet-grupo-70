# Datathon 7MLET — Plataforma de Experimentação Adaptativa para Ofertas

Projeto da Fase 5 (MLET) do curso POSTECH: uma solução end-to-end de Machine Learning
Engineering que decide, para cada cliente elegível, **qual canal de contato usar**
(`cellular` ou `telephone`) para maximizar a conversão de uma oferta — usando um
**bandit adaptativo (multi-armed bandit)** em vez de uma regra fixa, com baseline,
avaliação, serviço demonstrável e tracking de experimentos.

## Visão do problema

Instituições financeiras digitais decidem, em vários canais, qual oferta/mensagem/canal
apresentar a cada cliente. Regras fixas e testes A/B longos desperdiçam tráfego e
demoram a reagir a mudanças de contexto. Este projeto demonstra uma abordagem
adaptativa: um bandit contextual equilibra **exploração** (testar o que ainda não se
sabe) e **explotação** (usar o que já se sabe que funciona), aprendendo com as
respostas observadas em vez de congelar a decisão em uma regra estática.

Não é um sistema bancário real — é uma demonstração de maturidade técnica: formular o
problema, construir um baseline, preparar dados, servir um modelo, avaliar qualidade,
documentar limitações e registrar experimentos.

## Base de dados

**[bank-marketing (henriqueyamahata)](https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing)**
— campanhas de telemarketing de um banco português (mesmo conteúdo do
`bank-additional-full.csv`, base UCI Bank Marketing, 41.188 linhas). `src/data.py`
baixa automaticamente esse CSV do repositório oficial da UCI (mesma tabela do Kaggle,
sem exigir credenciais); para usar o CSV baixado manualmente do Kaggle, basta salvá-lo
em `data/raw/bank-additional-full.csv`.

**Framing do desafio nessa base:**

| Conceito do desafio | Coluna usada | Observação |
|---|---|---|
| Braço do bandit (ação) | `contact` | Canal usado no contato: `cellular` ou `telephone` — decisão real já presente no log, sem necessidade de dados sintéticos. |
| Recompensa | `y` | Cliente assinou o depósito a prazo (conversão). |
| Contexto do cliente | `age`, `job`, `marital`, `education`, `default`, `housing`, `loan`, `month`, `day_of_week`, `campaign`, `pdays`, `previous`, `poutcome` | Usado para segmentar a decisão (ver abaixo). |
| Vazamento descartado | `duration` | Duração da ligação só é conhecida **depois** da ligação — nunca estaria disponível no momento da decisão. Removida em `src/data.py`. |

**Segmento de contexto**: faixa etária (`<=25`, `26-35`, `36-45`, `46-60`, `60+`)
combinada com `poutcome` (resultado da campanha anterior: `success`/`failure`/`nonexistent`)
— um dos preditores mais fortes de conversão da base. Isso é "como o contexto entra na
decisão": cada segmento tem sua própria distribuição de crença sobre qual canal
converte melhor.

**Governança de dados**: nenhum dado sensível é usado (sem identificadores, renda,
patrimônio, gênero ou raça) — apenas atributos de perfil de campanha já públicos na
base Kaggle/UCI, sob a licença do próprio dataset. A base é usada só como referência
factual para fins didáticos; nenhuma decisão real de crédito ou oferta é tomada. Em um
cenário de produção, decisões sensíveis (ex.: negar uma oferta, alterar condições de
crédito) manteriam humano no loop, e a base legal, finalidade, minimização e retenção
dos dados de clientes reais seriam documentadas antes de qualquer uso.

## Metodologia (Etapas 3 e 4)

### Justificativa da escolha algorítmica

O enunciado permite Thompson Sampling, Epsilon-Greedy, UCB ou outra variação
contextual, desde que a escolha seja justificada. Implementamos **duas** políticas
adaptativas de propósito — não só uma — para poder comparar, em vez de implementar só a
exigida:

- **Thompson Sampling é a política principal** (a servida pela API — ver
  `artifact["primary_policy"]` em `scripts/train.py`). A recompensa é binária
  (conversão sim/não), então o par conjugado Beta-Bernoulli é exato: cada braço, em
  cada segmento, tem uma distribuição de probabilidade sobre sua taxa de conversão,
  atualizada de forma fechada a cada observação — sem hiperparâmetro de exploração para
  calibrar manualmente.
- **Epsilon-Greedy entra como política de comparação**, não como principal. Optamos por
  não implementar UCB porque UCB e Epsilon-Greedy são heurísticas frequentistas com a
  mesma limitação central: dependem de um parâmetro de exploração ajustado à mão
  (`epsilon`, ou a constante de confiança do UCB). Comparar Thompson Sampling
  (bayesiano) contra Epsilon-Greedy (heurístico) produz uma análise mais rica do
  trade-off exploração/conversão do que comparar duas variantes heurísticas parecidas
  entre si.
- **A escolha é validada empiricamente**, não só por argumento teórico: variando
  `epsilon` de 0,01 a 0,30 no replay de avaliação (ver notebook, seção "Sensibilidade
  do Epsilon-Greedy"), o uplift vs. baseline oscila entre **+1,6% e -5,6%** dependendo
  do valor escolhido — ou seja, o desempenho do Epsilon-Greedy depende de um
  hiperparâmetro sensível e nem sempre supera o baseline. O Thompson Sampling não tem
  esse parâmetro (a exploração vem da incerteza da própria posterior Beta) e supera o
  baseline de forma mais robusta (+7,4%). Por isso ele foi escolhido como política
  principal.

- **Baseline determinístico**: sempre recomenda o braço com maior conversão histórica
  (calculado nos primeiros 70% das linhas, em ordem cronológica) — representa a regra
  fixa que a instituição manteria indefinidamente.
- **Thompson Sampling contextual** (`src/policies.py::ThompsonSamplingBandit`):
  Beta-Bernoulli por par (segmento, braço), prior uniforme `Beta(1,1)` (nenhuma crença
  inicial sobre o melhor canal). A cada decisão, amostra da posterior de cada braço no
  segmento e escolhe o maior — exploração vem naturalmente da incerteza bayesiana.
- **Epsilon-Greedy contextual** (`src/policies.py::EpsilonGreedyBandit`): com
  probabilidade `epsilon=0.05` escolhe um braço aleatório (exploração), senão escolhe o
  de maior média observada no segmento (explotação).
- **Avaliação por replay** (`src/evaluate.py`, método de Li et al. — offline policy
  evaluation não-enviesada): percorre o log em ordem; a cada linha, a política decide um
  braço para o segmento daquele cliente. Só quando o braço escolhido bate com o braço
  realmente usado no histórico o evento é aceito — aí a recompensa observada é
  contabilizada e (para os bandits) a política é atualizada. Os bandits começam
  "frios" (sem histórico) exatamente no ponto em que o baseline foi calculado (últimos
  30% da base) e aprendem online durante a avaliação.

### Resultado (última execução de `scripts/train.py`)

| Política | Conversão (replay) | Eventos aceitos | Uplift vs. baseline |
|---|---|---|---|
| Baseline (sempre `cellular`) | 25,23% | 11.106 (89,9% do replay) | — |
| **Thompson Sampling** | **27,09%** | 7.806 (63,2% do replay) | **+7,4%** |
| Epsilon-Greedy (ε=0,05) | 25,64% | 9.191 (74,4% do replay) | +1,6% |

Gráfico comparativo: [`artifacts/comparison.png`](artifacts/comparison.png).

**Trade-off exploração vs. conversão**: o Thompson Sampling supera o baseline mesmo
começando sem histórico, porque aprende rápido que `cellular` converte mais na maioria
dos segmentos, e a incerteza bayesiana evita trocar de braço com base em pouco dado em
segmentos pequenos. O Epsilon-Greedy também supera o baseline com `epsilon=0,05`, mas
por margem bem menor (+1,6%) — e essa margem não é estável: a varredura de `epsilon`
no notebook mostra uplift de **+0,5%** (`epsilon=0,01`), **-1,9%** (`0,02`), **+1,6%**
(`0,05`), **-5,6%** (`0,10`), **-1,6%** (`0,20`) e **-5,0%** (`0,30`) — ou seja, valores
maiores de exploração tendem a ficar **abaixo** do baseline neste horizonte finito,
porque a exploração aleatória "desperdiça" tráfego em vez de aproveitar o que já foi
aprendido. Essa sensibilidade a `epsilon` é justamente o motivo de usar Thompson
Sampling como política primária servida pela API (ver justificativa completa acima).

**Limitação conhecida**: o replay assume que a política de log original (como o banco
escolheu `contact` historicamente) foi aproximadamente independente do contexto — isso
não é garantido aqui, então os números acima são uma aproximação didática para comparar
políticas, não uma medição pronta para produção sem validação adicional (ex.: A/B test
controlado).

### Golden Set (Etapa 4)

5 clientes de exemplo com a recomendação de cada política — ver
[`artifacts/golden_set.md`](artifacts/golden_set.md) (gerado por `scripts/train.py`) ou
a última seção do notebook de EDA. Em um dos exemplos (segmento `26-35|success`), o
Thompson Sampling diverge do baseline e recomenda `telephone` — reflexo de um segmento
pequeno onde o histórico observado favorece levemente esse canal; é um bom exemplo de
decisão sensível ao contexto, mas também uma decisão com mais incerteza por ter poucas
observações.

## Estrutura do projeto

```
├── data/raw/                      # CSV bruto (baixado automaticamente por src/data.py)
├── notebooks/01_eda_baseline_bandit.ipynb   # EDA + baseline vs. bandit + golden set (Etapas 1–4)
├── src/
│   ├── data.py                    # download, limpeza, contexto/ação/target, segmentação
│   ├── policies.py                # BaselinePolicy, ThompsonSamplingBandit, EpsilonGreedyBandit
│   ├── evaluate.py                # avaliação por replay + gráfico comparativo
│   └── golden_set.py              # golden set de 5 clientes
├── scripts/train.py                # orquestra tudo + loga no MLflow + salva artifacts/policy.joblib
├── api/main.py                     # FastAPI: POST /recommend (Etapa 5)
├── artifacts/                      # comparison.png, golden_set.md, policy.joblib (gerados)
└── mlflow.db                       # tracking local do MLflow (gerado)
```

## Como rodar localmente

```bash
python3 -m venv .venv && source .venv/bin/activate   # opcional, mas recomendado
pip install -r requirements.txt
```

**1. Treinar (baseline + bandits + avaliação + MLflow + artefato da API):**

```bash
python scripts/train.py
```

Baixa a base automaticamente na primeira execução, imprime a comparação
baseline-vs-bandit, salva `artifacts/comparison.png`, `artifacts/golden_set.md` e
`artifacts/policy.joblib`, e registra um run no MLflow local.

**2. Ver os experimentos no MLflow:**

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Abra `http://127.0.0.1:5000` — o run `baseline_vs_bandits` no experimento
`datathon-adaptive-offer-bandit` tem os parâmetros (priors, epsilon, split) e métricas
(conversão e uplift de cada política) da Etapa 3.

**3. Subir a API de recomendação:**

```bash
uvicorn api.main:app --reload
```

```bash
curl -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"age": 32, "poutcome": "success"}'
```

**4. Rodar o notebook de EDA:**

```bash
jupyter notebook notebooks/01_eda_baseline_bandit.ipynb
```

## Arquitetura-alvo em nuvem (AWS) — Etapa 6

Para colocar esse projeto no ar, os dados brutos e processados, o artefato treinado
(`policy.joblib`) e os artefatos do MLflow ficariam em um bucket **S3**, versionado por
data/run. O treino (`scripts/train.py`) rodaria como um job agendado (ex.: **EventBridge
Scheduler** disparando uma task no **AWS Batch** ou uma função **Lambda**, dependendo do
volume de dados), publicando o novo `policy.joblib` no S3 e registrando o run em um
**MLflow Tracking Server** gerenciado em um pequeno **ECS Fargate** (ou EC2) com o
backend de metadados em **RDS/Aurora** e artefatos no S3, substituindo o `mlflow.db`
local usado neste projeto didático.

A API FastAPI (`api/main.py`) seria empacotada em container e servida por **ECS
Fargate** atrás de um **Application Load Balancer**, exposta via **API Gateway** para
autenticação/throttling; para picos de tráfego baixos e esporádicos, uma alternativa
mais simples seria **Lambda + API Gateway** com o `policy.joblib` carregado do S3 no
cold start. **CloudWatch** cobriria logs, métricas de latência/erro da API e alarmes
sobre queda abrupta na taxa de conversão observada (drift); **IAM** restringiria quem
pode disparar retraining ou promover um novo artefato para produção — mantendo humano
no loop para qualquer mudança de política que afete clientes reais.

## Ciclo de vida MLOps — Etapa 7

O tracking de experimentos usa **MLflow local** (`sqlite:///mlflow.db`, ver
`scripts/train.py`). Cada execução de `python scripts/train.py` cria um run no
experimento `datathon-adaptive-offer-bandit`, registrando:

- **Parâmetros**: dataset, colunas de braço/alvo, split treino/avaliação, priors do
  Thompson Sampling (`alpha0`, `beta0`), `epsilon` do Epsilon-Greedy, seed.
- **Métricas**: taxa de conversão e taxa de eventos aceitos (match rate) de cada
  política no replay, e o uplift percentual dos bandits vs. o baseline.
- **Artefatos**: gráfico comparativo, tabela do golden set e o `policy.joblib` treinado
  (o mesmo artefato consumido pela API).

## Vídeo Pitch — roteiro sugerido (Etapa 8)

1. **Problema (30s)**: por que uma regra fixa/A-B longo é ruim para decidir canal de
   contato; o que um bandit adaptativo resolve.
2. **Modelo (1–2 min)**: baseline vs. Thompson Sampling contextual, mostrar a tabela de
   resultados acima e o gráfico `artifacts/comparison.png`.
3. **Demo ao vivo (1–2 min)**: subir `uvicorn api.main:app` e chamar `/recommend` com 2–3
   clientes diferentes (ex.: os do golden set), mostrando a recomendação mudar conforme
   o contexto.
4. **Fechamento (30s)**: limitações (replay não-enviesado assume log ~independente do
   contexto) e próximos passos (contexto mais rico, teste A/B controlado antes de
   produção).

## Checklist

- [x] Repositório organizado com código e dependências (`requirements.txt`).
- [x] Notebook de EDA com a base Kaggle limpa e referenciada.
- [x] Modelo Baseline e Modelo Adaptativo implementados e comparados.
- [x] Notebook/README com 5 casos de teste (golden set) e recomendações geradas.
- [x] Código executável (API FastAPI) retornando a predição.
- [x] README com link da base, parágrafo de infraestrutura AWS e instruções de execução.
- [x] Tracking de experimentos via MLflow.
- [ ] Vídeo de apresentação (até 5 min) — gravar antes do Demo Day.
