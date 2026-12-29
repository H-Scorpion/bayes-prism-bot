# Metaculus FutureEval Superforecaster Bot (`metaculus_bot`)

Automated multi-model forecasting bot engineered for **Metaculus FutureEval** — specifically targeting:
- **MiniBench (`minibench`)**: Bi-weekly `~$1,000` USD proportional cash rounds (live continuously — use Dec 24 – Jan 24 to calibrate and chase **Top 5%** for free Spring 2027 LLM credits!)
- **Spring 2027 FutureEval (`spring-futureeval-2027`, ID `33232`)**: `~$50,000` USD proportional cash pool (**questions start opening Mon Jan 25, 2027**).

## Why This Beats the Default Template
1. **Heterogeneous Multi-Family Ensemble (`src/config.py`)**: Pools independent frontier models across Anthropic, Google, OpenAI (and optional xAI/DeepSeek) via a single `OPENROUTER_API_KEY`.
2. **Spot Peer Score Calibration (`src/calibration.py`)**:
   - Binary: Trimmed log-odds pooling with shrinkage (`alpha=0.95`) + strict `[0.01, 0.99]` guards against catastrophic log-loss blowups.
   - Multiple Choice: Tempered geometric + arithmetic blend with exact option-name preservation & strict normalization.
   - Numeric / Discrete: Pool-Adjacent-Violators monotonicity repair, log-scale `zero_point` protection, closed-bound guards, and cross-model quantile median pooling.
3. **Resilient Multi-Source Research (`src/research.py`)**: Automatically combines **AskNews** (`ASKNEWS_API_KEY`), **Exa** (`EXA_API_KEY`), and **OpenRouter Web-Search LLMs** (`perplexity/sonar-pro` / `gpt-5.2:online`) with graceful fallbacks.
4. **Hands-Off GitHub Actions Cron (`.github/workflows/run_bot.yml`)**: Runs every **20 minutes** (`7,27,47 * * * *`) so every 3-hour open question window is caught reliably.

---

## 10-Minute Setup Checklist

### Step 1 — Register Your Primary Prize-Eligible Bot (5 min)
1. Create a personal Metaculus account at [metaculus.com](https://www.metaculus.com/) (use your personal email — required for prize payout + W-8BEN).
2. Go to **Settings → My Forecasting Bots**: [metaculus.com/accounts/settings/bots](https://www.metaculus.com/accounts/settings/bots/) → **Create Bot** → copy your `METACULUS_TOKEN`.
   *(Your first bot is automatically your Primary prize-eligible bot — 1 prize-eligible bot per person.)*
3. **MANDATORY:** Complete the required first section of the official Metaculus Participation Form before live submissions: [https://forms.gle/aQdYMq9Pisrf1v7d8](https://forms.gle/aQdYMq9Pisrf1v7d8).

### Step 2 — Apply for FREE AskNews Pro (Mark Calendar: Jan 1 – Jan 14, 2027 · 75 Slots FCFS!)
1. Create a free account at [my.asknews.app](https://my.asknews.app).
2. On **January 1, 2027**, email **`metaculus@asknews.app`** with:
   - Your Metaculus bot username
   - Your AskNews account email
   - Your LinkedIn profile URL (with a **verified identity badge**)
3. Once approved (4-month Pro access to `/news` & `/deepnews`), generate `ASKNEWS_API_KEY` at [my.asknews.app/en/settings/api-credentials](https://my.asknews.app/en/settings/api-credentials).

### Step 3 — Local Verification & Safe Dry-Run (Use Python 3.11–3.13, NOT 3.14!)
```bash
cd /Users/stevenhuang/steven/Apple_Work/AI_exploring/hackathon/metaculus_bot
cp .env.example .env
# Fill METACULUS_TOKEN and OPENROUTER_API_KEY in .env

# Install with Python 3.11 (required because forecasting-tools uses nest_asyncio)
uv sync --python 3.11

# 1. Verify config & unit tests
uv run --python 3.11 pytest
uv run --python 3.11 python main.py --check-env --mode minibench

# 2. Safe local dry-run on 1 open test question (does NOT publish)
uv run --python 3.11 python main.py --mode test_questions --profile budget --max-questions 1 --dry-run
```

### Step 4 — Deploy Hands-Off on GitHub Actions (Personal Repo)
1. Push `metaculus_bot/` to a personal GitHub repository.
2. Under **Settings → Secrets and variables → Actions → Secrets**, add:
   - `METACULUS_TOKEN`
   - `OPENROUTER_API_KEY`
   - `ASKNEWS_API_KEY` *(once approved in Jan)*
3. Under **Variables**, set:
   - `BOT_MODE` = `minibench` *(switch to `both` on **Jan 25, 2027** when Spring 2027 opens!)*
   - `BOT_PROFILE` = `budget` *(start cheap for 1 week to verify, then switch to `balanced` / `frontier`)*
4. Run **Actions → Run Metaculus FutureEval Bot → Run workflow** once with `dry_run: true` to confirm clean logs!

---

## Key Competition Rules (Do Not Violate)
- **Strict No-Human-in-the-Loop:** Never preview, modify, or manually rerun your bot on open/upcoming tournament questions.
- **Single Forecast per Question:** Leave `skip_previously_forecasted_questions=True` (default).
- **Non-Commercial Personal Bot:** Run strictly on personal time, personal GitHub/API accounts, and personal hardware to stay 100% eligible for cash prizes and Top-5% free OpenRouter LLM credits.
