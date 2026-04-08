# 🤖 Bot Previsao.io — Sistema Completo de Trading Automatizado

Sistema de trading algorítmico com **aprendizado contínuo baseado em 30 dias de histórico**, integração com a [API Previsao.io](https://app.previsao.io) e bot Telegram multiusuário. Taxa zero em todas as ordens via API.

---

## 📁 Estrutura do Projeto

```
previsao_bot/
├── run_bot.py            # 🚀 Entry point (verificações + inicia bot)
├── bot.py                # Bot Telegram + jobs periódicos
├── dashboard_api.py      # API FastAPI + hub web
├── hub_routes.py         # Rotas do hub (Rua/Bitcoin/Rodovia)
├── trading_engine.py     # Motor de trading: escaneia mercados e executa ordens
├── learning_engine.py    # Motor de aprendizado: scores e features históricas
├── rua_ai_probability.py # Probabilidade Rua (histórico + IA local + indicadores + FR)
├── bitcoin_ai_probability.py # Probabilidade Bitcoin no hub (histórico + dropout)
├── rua_technical_indicators.py # Indicadores técnicos da Rua
├── signal_generator.py   # Gerador de sinais Rua (módulo dedicado; CLI: `python signal_generator.py`)
├── signal_monitor.py     # Monitor em loop do sinal Rua (stdout)
├── static/
│   └── signal_dashboard.html  # Página simples em /static/signal_dashboard.html (mesmo servidor)
├── backtest.py           # Simulação histórica otimizada
├── simulator.py          # Gerador de dados sintéticos vetorizado (numpy)
├── rebuild_features.py   # Rebuild standalone de features históricas
├── api_client.py         # Cliente assíncrono da API Previsao.io
├── database.py           # Banco SQLite + CRUD completo
├── security.py           # Criptografia de chaves API (Fernet/AES-128)
├── strategies/
│   ├── __init__.py       # Roteador de estratégias por tipo
│   ├── rodovia.py        # Mean-reverting por padrão horário
│   ├── rua.py            # Mean-reverting + anomalia
│   └── bitcoin.py        # Detecção de regime (EMA) + RSI + Bollinger
├── utils/
│   ├── __init__.py
│   ├── formatters.py     # Formatação de mensagens Telegram
│   └── validators.py     # Validação de inputs
├── tests/
│   ├── conftest.py
│   └── test_all.py       # Suite unitária e de integração
├── requirements.txt
├── pytest.ini
└── .env.example
```

---

## 🚀 Instalação e Execução

### 1. Pré-requisitos
- Python 3.11+
- Bot Telegram criado via [@BotFather](https://t.me/BotFather)
- Conta Previsao.io com API Key (`pk_...`) e Secret Key (`sk_...`)

### 2. Instalar dependências

```bash
cd previsao_bot
pip install -r requirements.txt
```

### 3. Configurar o token do bot

```bash
cp .env.example .env
# Edite .env e coloque seu BOT_TOKEN
```

Ou diretamente:
```bash
export BOT_TOKEN="7xxxxxxx:AAxxxxxxxxxxxxxxxxxxxxxx"
```

### 4. Iniciar

```bash
python run_bot.py
```

Na **primeira execução**, o sistema:
1. Cria o banco SQLite em `data/previsao_bot.db`
2. Gera **30 dias de dados sintéticos** (86.000+ eventos em ~2s)
3. Calcula 10.000+ features agregadas por padrão horário
4. Inicia jobs periódicos (scan a cada 5min, verificação a cada 15min)

---

## 📊 Dashboard (rede local / internet)

Com o servidor no ar (`python run_bot.py`), abra no navegador da mesma máquina:

**`http://127.0.0.1:8080`**

Na rede local (mesmo Wi-Fi/LAN), usa o IP da máquina:

**`http://SEU_IP_LOCAL:8080`**

Por padrão o dashboard já inicia em `0.0.0.0`. Também podes configurar no `.env`:

```env
DASHBOARD_HOST=0.0.0.0
DASHBOARD_PORT=8080
```

Para acesso externo (internet), além disso é necessário:
1. Liberar a porta no Firewall do Windows.
2. Fazer port-forward no roteador para o IP local da máquina.
3. (Recomendado) usar túnel HTTPS (`cloudflared`/`ngrok`) ou reverse proxy com autenticação.

A interface web é o ficheiro `hub.html` servido em `/` (eventos Palpita + ChromaDB + SQLite).

*(Opcional, futuro: [Mini App](https://core.telegram.org/bots/webapps) no Telegram exige HTTPS público — túnel tipo `cloudflared` ou domínio próprio, além de ajustes no bot e no @BotFather.)*

---

## 🤖 Comandos Telegram

| Comando | Descrição |
|---|---|
| `/start` | Apresentação e lista de comandos |
| `/cadastrar pk_xxx sk_yyy` | Registra chaves API (mensagem deletada por segurança) |
| `/ligar` | Liga operação automática |
| `/desligar` | Desliga (mantém ordens abertas) |
| `/status` | Status, desempenho e pesos das estratégias |
| `/historico` | Últimas 10 operações |
| `/config` | Exibe ou altera configurações de risco |
| `/backtest` | Simulação histórica dos últimos 30 dias |

### Exemplos de `/config`

```
/config score_minimo 70
/config pct_banca_por_operacao 2.5
/config tipos_habilitados rodovia,rua
```

Cada aposta usa esse % do saldo BRL livre lido na API no momento; sem teto diário nem stop/take fixos no bot.

### Exemplos de `/backtest`

```
/backtest                   # todos os tipos, score >= 65
/backtest rodovia           # só rodovias
/backtest bitcoin 70        # bitcoin com score >= 70
```

---

## 🧠 Sistema de Aprendizado

### Banco de Dados (5 tabelas)

| Tabela | Conteúdo |
|---|---|
| `usuarios` | Credenciais criptografadas + configurações |
| `historico_eventos` | Eventos dos últimos 30 dias (janela deslizante) |
| `features_agregadas` | Cache de padrões por grupo (tipo/local/dia/faixa_10min) |
| `operacoes` | Registro completo de todas as ordens |
| `pesos_estrategias` | Pesos adaptativos por estratégia |

### Score de Decisão (0–100)

| Componente | Pontos máx |
|---|---|
| Alinhado com padrão histórico (±1σ) | +25 |
| Dentro da média esperada (±10%) | +15 |
| Tendência histórica confirmada | +20 |
| Frequência hist. de alta/baixa confirmada | +20 |
| Multiplicador de confiança (n_amostras/30) | ×0.7 a ×1.0 |

**Score ≥ 65 → executa ordem** (configurável via `/config score_minimo`)

### Estratégias por tipo (visão geral)

| Tipo | Motor de execução (`strategies/`) | Backtest (dados sintéticos) |
|---|---|---|
| **Rodovia** | Mean-reverting por padrão horário | **73–75% de acerto** |
| **Rua** | Mean-reverting vs média do horário + anomalias | **58–60% de acerto** |
| **Bitcoin** | Regime (EMA) + RSI + Bollinger (squeeze evita entrada) | ~53% sintético; **melhor com dados reais** |

Há **duas camadas** para Rua e Bitcoin:

1. **Execução automática** — `trading_engine.py` chama `strategies/rua.py` ou `strategies/bitcoin.py` com histórico de preços e score de aprendizado.
2. **Painel no hub** — `rua_ai_probability.py` e `bitcoin_ai_probability.py` produzem P(Mais)/P(Até) ou P(Sobe)/P(Desce) a partir do histórico Palpita/SQLite (e, na Rua, mercado/orderbook para FR). São independentes da lógica de BUY/HOLD do motor, mas alimentam o dashboard e o laboratório offline.

---

#### Rua — execução (`strategies/rua.py`)

- Score base via `learning_engine.score_rua` (padrões históricos por horário).
- Penalidade em fins de semana (`score × 0.85`).
- Compara o preço atual à **média histórica** da faixa de 10 minutos: acima de ~3% da média tende a **BUY** nesta perna; abaixo reduz score e mantém **HOLD** (a perna complementar é preferida).
- Anomalia forte (acima de ~6%): bônus de score no BUY; abaixo de ~6% marca contrato «barato».

#### Rua — probabilidade no hub (`rua_ai_probability.py` + `rua_lab_param.py`)

Ordem lógica: base estatística (histórico oficial ponderado + racha nas três últimas rodadas) → **ΔP(Mais)** pelos indicadores → filtro **fluxo relativo (FR)** → mistura opcional com **IA local** (`LOCAL_AI_*`).

- **Indicadores** (`rua_technical_indicators.py`, desligáveis com `RUA_INDICADORES_ATIVOS=0`): streak, z-score, RSI, médias (SMA/EMA), Bollinger, momentum, correlação com duração da rodada, taxa normalizada, mais sinais derivados (ex. alternância, ciclo horário). A força global do bloco é `RUA_INDICADORES_FORCA`; pesos relativos: `RUA_IND_PESO_STREAK`, `RUA_IND_PESO_ZSCORE`, `RUA_IND_PESO_RSI`, `RUA_IND_PESO_MEDIAS`, `RUA_IND_PESO_BOLLINGER`, `RUA_IND_PESO_MOMENTUM`, `RUA_IND_PESO_DURACAO`, `RUA_IND_PESO_TAXA_NORM`. Há **regras de proteção** que limitam ajustes em streaks longos, z-score extremo e combinações RSI/Bollinger em zonas extremas.
- **Fluxo relativo (FR):** estimado a partir do mercado Palpita e do orderbook (`fluxo_relativo` em `fatores_temporais`). Com FR nos extremos (`RUA_FR_EXTREMO_ALTO` / `RUA_FR_EXTREMO_BAIXO`), a probabilidade não é «encolhida» para o meio; no **meio-termo**, `RUA_FR_MEIO_TERMO_ENCOLHER` puxa P(Mais) em direção a 0,5 (incerteza).
- **Saída «Mais» / «Até»:** `RUA_INVERT=1` troca P(Mais) ↔ P(Até) na apresentação.
- **Cache / IA:** `RUA_PROB_CACHE_TTL_SEC`, `RUA_IA_HTTP_TIMEOUT_SEC`; para não usar a IA na Rua: `RUA_IA_DISABLE=1`.

**Sinais dedicados** — `signal_generator.py` usa confiança mínima **40** e histórico **80** rodadas (valores fixos no código, não via `.env`).

---

#### Bitcoin — execução (`strategies/bitcoin.py`)

- **Regime** por cruzamento EMA5 vs EMA10 confirmado por 3 ticks; confiança aumenta com mais ticks alinhados.
- **RSI(14)** filtra zonas extremas; **Bollinger(20)** mede largura de banda: **squeeze** forte (`bb_bandwidth` muito baixo) penaliza o score e evita entrada.
- Pernas **Sobe** / **Desce** são mapeadas pelo rótulo do contrato; entradas BUY alinham «fade» ao regime (ex. regime de alta com RSI não extremo na perna Desce). RSI abaixo de 25 ou acima de 75 nas pernas correspondentes reforçam o sinal.

#### Bitcoin — probabilidade no hub (`bitcoin_ai_probability.py`)

Modelo **reduzido** e **distinto** do motor de trading: frequência histórica ponderada (Laplace) sobre resultados Bitcoin no SQLite, com **ajuste por dropout** do hub (erros recentes nas análises). Não usa médias móveis nem padrão horário neste módulo.

- `BITCOIN_INVERTER_SINAL` / `INVERT_BTC`: troca P(Sobe) ↔ P(Desce) na saída.
- `BITCOIN_NEUTRAL_MARGIN` (ou `MARGIN_BTC`): se \|P(Sobe) − 0,5\| ≤ margem, o payload marca **zona neutra** (útil no hub e no laboratório para cenários «abster»).

> **Nota:** Nos dados sintéticos, indicadores de curto prazo do **motor** aproximam 50%. Com preços reais da API, o regime no `strategies/bitcoin.py` tende a funcionar melhor à medida que o preço converge para a resolução.

---

### Aprendizado por Resultado

Após cada mercado resolvido:
- `WIN` → peso da estratégia **+0.05** (max 3.0)
- `LOSS` → peso da estratégia **−0.03** (min 0.1)

Estratégias que acertam mais ganham mais influência no score.

---

## 🔄 Jobs Automáticos

| Job | Intervalo | O que faz |
|---|---|---|
| Ciclo de trading | 5 minutos | Escaneia mercados abertos, calcula scores, executa ordens |
| Verificação de posições | 15 minutos | Detecta mercados resolvidos, registra WIN/LOSS, ajusta pesos |
| Purga de histórico | 24 horas | Remove eventos com mais de 30 dias (janela deslizante) |

---

## 🧪 Testes

```bash
python -m pytest tests/ -v
```

Suite cobrindo: segurança, validadores, banco de dados, engine de aprendizado, estratégias, formatadores, simulador e módulos de probabilidade/hub.

---

## 🔐 Segurança

- Chaves API criptografadas com **Fernet (AES-128-CBC + HMAC-SHA256)**
- Chave derivada do `BOT_TOKEN` via **PBKDF2-SHA256** (390.000 iterações)
- Mensagens com credenciais deletadas automaticamente
- Inputs validados com regex antes de qualquer operação

---

## 🛠️ Utilitários Standalone

### Rebuild de features (sem iniciar o bot)

```bash
python rebuild_features.py --dias 30
```

Reconstrói todas as features em ~1s usando SQL batch + numpy vetorizado.

---

## ⚠️ Aviso

Este sistema é fornecido para fins educacionais e de automação. Trading em mercados de previsão envolve risco de perda de capital. Configure limites de risco adequados com `/config`.
