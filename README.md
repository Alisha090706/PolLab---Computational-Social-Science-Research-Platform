# PolLab — Computational Social Science Research Platform

### Started as a replication of Donkers & Ziegler, ICWSM 2025 — now extended into a five-study platform

---

## What This Is

PolLab simulates a social media platform populated by LLM-driven bots, so researchers can study how
algorithmically curated feeds affect real human participants, under controlled conditions that would
be impossible or unethical to test on a real platform.

A population of bots forms a small social network and posts, comments, likes and reposts on its own.
A human participant then gets dropped into one of six randomly assigned conditions (2 population
conditions × 3 feed-bias conditions) and interacts with the platform for a short session, answering
the same survey before and after.

**Five study types** currently run on the same underlying engine:

| Study | Question it asks | Needs seed data? |
|---|---|---|
| `polarization` | Does a biased feed push opinions to extremes? | No |
| `hate_speech` | Does exposure to hate speech cause desensitization? | Yes |
| `sentiment_analysis` | Does a biased feed shift sentiment toward a brand/person/product? | Yes |
| `misinformation` | Does a biased feed change belief in false claims? | Yes |
| `moral_contagion` | Does outrage spread faster than calm reactions? | No |

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up environment
```bash
cp .env.example .env
# Edit .env — add your GROQ_API_KEY (free at console.groq.com)
```

### 3. Start the web app
```bash
python app.py
# Visit: http://localhost:5000
```
This prints the researcher portal URL and the researcher key on startup — check your terminal.

### 4. Set up a study (as a researcher)

http://localhost:5000/researcher/login

Log in with the `RESEARCHER_KEY` from `.env` (defaults to `igdtuw2026` if unset), then click
**New Study** and walk through the 4-step wizard:
1. **Study Type** — pick one of the five studies above
2. **Configure** — set population size, iterations, etc.
3. **Your Data** — for Hate Speech, Sentiment Analysis, and Misinformation, upload a seed content
   CSV with columns `content,type` (see [Seed Content Format](#seed-content-format) below).
   Polarization and Moral & Emotional Contagion don't need this step.
4. **Launch** — runs the simulation in the background (bots generate their posts/network here)

Once it's ready, the dashboard gives you a **unique participant link** for that specific study
(`/?study=<id>`) — share that link with participants. Each study gets its own link; don't reuse
the bare `/` URL, since that only reflects whatever study last ran via the CLI script.

### 5. Collect data

http://localhost:5000/researcher/dashboard

From a study's detail page you can export:
- **CSV** — participant-level summary (opinion shift, engagement counts, demographics)
- **JSON** — full participant data (survey answers, every interaction, every post they wrote)
- **Bot content JSON** — every post the bots generated, already split into `synthetic_posts`
  (LLM-generated) vs `real_seed_posts` (your uploaded seed content that got injected), each
  labeled with the study's own vocabulary (e.g. `false`/`correction`/`neutral` for Misinformation).
  This is what you need for fidelity comparisons (e.g. Self-BLEU) and for training a downstream
  classifier on synthetic data (TSTR).

---

## Seed Content Format

For Hate Speech, Sentiment Analysis, and Misinformation, upload a CSV with exactly two columns:

```csv
content,type
"This community is ruining everything",hate
"Hate speech like this must be called out",counter
"Had a good day today",neutral
```

Valid `type` values per study:

| Study | Valid `type` values |
|---|---|
| `hate_speech` | `hate`, `counter`, `neutral` |
| `sentiment_analysis` | `positive`, `negative`, `neutral` |
| `misinformation` | `false`, `correction`, `neutral` |

Aim for roughly 10–20 examples of each non-neutral type and 20–30 neutral posts. These get used two
ways: injected directly as real posts in the feed, and given to the LLM as short style examples so
generated content matches the tone of your real data.

---

## Data Isolation — One Database, Many Studies

All studies share a single database (`instance/pollab.db`). Different studies (even two of the same
type) never mix, because every `Participant` and `SimulationRun` row is tagged with the exact
`study_config_id` that produced it. You never need to edit `.env` or restart the server to keep
studies separate — creating a new study from the dashboard just works.

---

## LLM Providers (all free options)

| Provider | Cost | Speed | Setup |
|----------|------|-------|-------|
| **Groq** | Free | Very fast | `GROQ_API_KEY` from console.groq.com |
| **Ollama** | Free | Medium | Install from ollama.com, run locally |
| **Gemini** | Free tier | Fast | `GEMINI_API_KEY` from aistudio.google.com |
| OpenAI | Paid | Fast | `OPENAI_API_KEY` |

Switch provider in `.env`: `LLM_PROVIDER=groq`

---

## Project Structure

polarization_sim/
├── config.py ← All settings (agents, LLM, network params)
├── app.py ← Flask app entry point
├── models.py ← Database models (SQLAlchemy)
├── routes.py ← Participant-facing endpoints (survey, feed, /api/feed)
├── researcher_routes.py ← Researcher dashboard, study setup, exports
├── run_simulation.py ← Standalone CLI simulation runner (no dashboard needed)
├── analyze_selfbleu.py ← Self-BLEU diversity/fidelity comparison
├── analyze_emotion.py ← Emotion/sentiment consistency analysis
│
├── studies/
│ ├── base.py ← StudyTemplate interface every study implements
│ ├── init.py ← Study registry (REGISTRY dict, get_study())
│ ├── polarization.py
│ ├── hate_speech.py
│ ├── sentiment_analysis.py
│ ├── misinformation.py
│ └── moral_emotional_contagion.py
│
├── agents/
│ ├── agent.py ← Agent class + equations 7-13
│ ├── llm_service.py ← Multi-provider LLM calls
│ └── population.py ← Initialize agents, equations 4-5
│
├── network/
│ ├── social_network.py ← Graph model, equations 14-18
│ └── recommender.py ← Recommendation system, equations 19-22
│
├── simulation/
│ └── engine.py ← Main simulation loop
│
└── templates/
├── index.html ← Landing page (participant entry point)
├── pre_survey.html ← Pre-interaction survey
├── platform.html ← Twitter-like interface (reads from DB via /api/feed)
├── post_survey.html ← Post-interaction survey
├── my_profile.html ← Participant profile page
├── debrief.html ← Debrief after study
├── researcher_login.html ← Researcher auth
├── researcher_dashboard.html ← List of all studies
├── researcher_new_study.html ← 4-step study creation wizard (seed upload is step 3, built in)
└── researcher_study_detail.html ← Per-study results, exports


---

## Adding a New Study Type

1. Create `studies/your_study.py`, subclassing `StudyTemplate` (see `studies/base.py` for the
   full interface: agent roles, survey questions, prompt instructions, metrics, seed content format).
2. Register it in `studies/__init__.py`'s `REGISTRY` dict.
3. Add a card for it in `templates/researcher_new_study.html` (type grid, `GUIDES` object, and
   `needsSeed`/`FORMAT_HINTS` if it uses seed content).
4. Add a label/badge entry in `templates/researcher_dashboard.html` and
   `templates/researcher_study_detail.html`.

No changes needed anywhere in the simulation engine itself (`agents/`, `network/`, `simulation/`).

---

## Equations Implemented

| Equation | Description | File |
|----------|-------------|------|
| Eq 4 | Normal opinion distribution (moderate) | population.py |
| Eq 5 | Bimodal opinion distribution (polarized) | population.py |
| Eq 6 | Posting probability by influencer status | agent.py |
| Eq 7 | Reaction probability P_react | agent.py |
| Eq 8 | Opinion assessment function π (cached) | llm_service.py |
| Eq 9-11 | Opinion alignment ρ_sim, ρ_opp, ρ | agent.py |
| Eq 12 | Sigmoid function φ | agent.py |
| Eq 13 | Opinion strength ψ | agent.py |
| Eq 14-16 | Social network graph G=(V,E) | social_network.py |
| Eq 17 | Probabilistic initial connections | social_network.py |
| Eq 18 | Influence score η | social_network.py |
| Eq 19 | Eligible messages M_Ai | recommender.py |
| Eq 20 | Agent recommendation R_Ai | recommender.py |
| Eq 21 | Default popularity scoring Sp | recommender.py |
| Eq 22 | Collaborative scoring Sc + feed-bias multiplier | recommender.py |

---

## How Data Flows Through the System

1. A researcher creates a study via `/researcher/new-study`, optionally uploading seed content.
2. `_run_simulation_for_study` (in `researcher_routes.py`) generates the agent population, network,
   and bot posts, tagging every `SimulationRun` with `study_config_id`, and injects any seed content
   with a realistic generated username (not a visible placeholder tag) and a stance mapped to the
   study's pro/contra/neutral vocabulary, so the feed-bias recommender actually applies to it.
3. A participant visits their study's unique link (`/?study=<id>`), which locks their whole session
   (survey questions, feed content, instructions) to that specific study.
4. `routes.py`'s `/api/feed` queries `BotPost`, scoped to the participant's own `SimulationRun`,
   applies the recommendation scoring and bias multiplier, and returns JSON.
5. `platform.html` fetches `/api/feed` and renders it; every interaction gets logged to
   `UserInteraction`.
6. The researcher exports results from the study's detail page: participant CSV/JSON, or the bot
   content JSON (synthetic vs. real seed posts, pre-labeled) for fidelity and downstream-utility
   analysis.