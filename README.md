# ☕ Arabic Café Cashier — LiveKit Voice Agent

A real-time voice AI agent that plays the role of an Arabic-speaking café cashier. Built with [LiveKit Agents](https://github.com/livekit/agents), it takes voice orders in Arabic, remembers returning customers, and can optionally recognize them by face via webcam.

This is a personal learning project exploring the practical challenges of building a production-style voice AI pipeline: multilingual STT/TTS, structured tool-calling for order state, local persistence, and basic biometric identification.

## Features

- 🗣️ **Arabic voice conversation** — takes orders, answers questions about the menu, and confirms totals, all in Arabic
- 🧠 **Customer memory** — recognizes returning customers by name (and optionally by face) and recalls their last order via a local SQLite database
- 👤 **Face recognition (optional)** — uses the laptop's webcam and [DeepFace](https://github.com/serengil/deepface) to identify returning customers without asking their name
- 🧾 **Structured order tool-calling** — the LLM calls explicit tools (`add_order_item`, `checkout`) rather than freeform text, so totals are calculated deterministically, not hallucinated

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  Deepgram    │ --> │  OpenAI LLM  │ --> │ ElevenLabs   │
│  STT (ar)    │     │  gpt-4.1-mini│     │  TTS (ar)    │
└─────────────┘     └──────┬───────┘     └─────────────┘
                            │
                     tool calls (order state)
                            │
                     ┌──────▼───────┐
                     │   db.py       │  SQLite: customers, orders, face embeddings
                     └──────┬───────┘
                            │
                     ┌──────▼───────┐
                     │  face_id.py   │  Webcam capture + DeepFace matching
                     └───────────────┘
```

## Project structure

```
.
├── agent.py              # Entry point: voice pipeline + cashier agent logic
├── config.py              # Centralized non-secret settings (menu, models, thresholds)
├── config/
│   └── menu.json          # Editable menu data — change prices without touching code
├── db.py                  # Async SQLite layer: customers, orders, face embeddings
├── face_id.py             # Webcam capture + face embedding/matching
├── tests/
│   ├── test_db.py         # Unit tests for the database layer
│   └── test_face_id.py    # Unit tests for face-matching logic
├── pyproject.toml
├── uv.lock
├── .env.example           # Template for required environment variables
└── .github/workflows/ci.yml
```

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone <your-repo-url>
cd live-kit-voice-agent
uv sync
cp .env.example .env   # then fill in your API keys
```

Environment variables needed (see `.env.example`):

| Variable | Used for |
|---|---|
| `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` | LiveKit server connection, and billing for STT/LLM/TTS via LiveKit Inference |

STT (Deepgram Nova-3), LLM (OpenAI), and TTS (ElevenLabs) are all configured in `config.py` using LiveKit's Inference string syntax (e.g. `"deepgram/nova-3:ar"`), so no separate provider API keys are required for the default setup. If you swap any of these for a direct plugin instead (see commented-out keys in `.env.example`), you'll need that provider's own API key.

## Running it

**Quick local test (mic/speakers, no LiveKit room):**
```bash
uv run agent.py console
```

**Full pipeline against a real LiveKit room** (needed to test webcam face recognition, since that requires a video track):
```bash
uv run agent.py dev
```
Then connect from the [Agents Playground](https://agents-playground.livekit.io) using your `LIVEKIT_URL`.

## Testing

```bash
uv run pytest -v
```

Unit tests cover the database layer and face-matching math directly, without needing a live microphone, webcam, or any API keys. CI runs these automatically on every push via GitHub Actions.

## Notes & known limitations

- **Face recognition is a learning-project feature, not production-hardened.** Face embeddings are stored locally and never leave the machine, but there's no consent flow, encryption at rest, or deletion UI — don't use this as-is with real customers without adding those safeguards.
- **Customer identification by name is exact-match only.** Name variations (nicknames, spelling differences) are treated as different customers.
- `cafe.db` is created automatically on first run and is git-ignored — it's local state, not something to commit.

## License

MIT — see [LICENSE](LICENSE).