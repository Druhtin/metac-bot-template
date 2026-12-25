# Agent forecaster tools

Small command-line tools that let an AI agent session do the research and forecasting itself and post the
result, with `main.py` left running as a low-cost safety net (`FORECAST_ONLY_WHEN_MINUTES_LEFT`).

- `oppna.py [--alla]` – list open tournament questions the agent has not forecast yet (JSON).
- `underlag.py marknader "query" ...` – prediction-market candidates (Kalshi, Polymarket, Manifold).
- `underlag.py raknare '<spec JSON>' [lo hi]` – computed baseline for price, index, rate and crypto questions.
- `posta.py file.json` – post a forecast and its rationale comment (`--torr` for a dry run).
- `oppettider.py` – histogram of the hours at which tournament questions open.

All of them read `METACULUS_TOKEN` from `.env` and make no paid model calls.
