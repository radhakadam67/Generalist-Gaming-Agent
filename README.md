# Generalist-Gaming-Agent
one offline agent that plays real-time browser games and help solve a core industry bottleneck for live software agents that must act while the world keeps moving.




# Generalist Gaming Agent — Single‑File Submission

A CPU‑only, weight‑free agent built for the Generalist Gaming Agent (GGA) competition.  
It plays 32 unseen browser games across 10 genres, learns which controls move the screen by watching pixel changes, and resets itself at the start of every new game.

> **No GPU. No pre‑trained weights. No external APIs. Just raw pixels and a 621‑dimensional feature vector.**

---

## The problem

The competition drops your agent into games it has never seen.  
Each game gives you:

- `obs.image` — a raw screen frame (JPEG / PNG bytes or PIL image)
- `obs.info` — a short text brief with the game objective and controls
- `obs.width`, `obs.height` — viewport size
- `obs.elapsed_s` — seconds left in the current game

The game runs at **20 frames per second** with a decision point every **200 ms**.  
It does **not** wait for you. You must reply with an action (`click`, `hold_keys`, `press_key`, …) or the game keeps moving without you.

There is **no score signal** in the observation. Your agent only knows what it sees on screen.

---

##  How the data is given (step 1 — basics)

Every decision point calls your agent like this:

```python
step(obs, tools) -> Action
```

| Field | Type | What it means |
|-------|------|---------------|
| `obs.image` | PIL Image / bytes / ndarray | Current screen frame |
| `obs.frames` | list | Frames since the last decision |
| `obs.history` | list | Up to 8 earlier full frames |
| `obs.info` | dict | `description`, `controls`, `remaining_s`, `width`, `height` |
| `obs.last_action` | object | Why your previous reply was accepted or refused |
| `tools` | list of ToolSpec | Which tools are available this game (keyboard, mouse, etc.) |

Your job: inspect the pixels, figure out what the game is doing, and return an `Action`.

---

## Architecture (step 2 — how it thinks)

The agent is built in three layers inside one file:

```
┌─────────────────────────────────────────┐
│  PERCEPTION   (VisualEncoder)           │
│  → turns raw screen → 621‑dim vector    │
│     grid, motion, colour, blobs, etc.   │
└─────────────────────┬───────────────────┘
                      │
┌─────────────────────▼───────────────────┐
│  WORLD MODEL   (StatePredictor)         │
│  → predicts next state from (state, act)│
│     surprise = prediction error         │
└─────────────────────┬───────────────────┘
                      │
┌─────────────────────▼───────────────────┐
│  POLICY        (ContextualBandit)       │
│  → chooses action via Q + curiosity     │
│     reward = fraction of pixels changed │
└─────────────────────────────────────────┘
```

1. **Perception** — deterministic feature extraction from every frame. No neural network, no randomness. Same screen always yields the same vector.
2. **World model** — online nearest‑neighbour predictor that learns “if I press X here, what happens next?” from the current game’s own transitions.
3. **Policy** — tabular bandit. Because there is no explicit score, the agent uses **visual delta** (how much the screen changed) as intrinsic reward. It learns which controls actually do something.

---

## Step‑wise setup (step 3 — notebook cells)

### Cell 1 — Write the agent file

```python
%%writefile /kaggle/working/agent.py
# paste the entire agent.py block below
```

### Cell 2 — Launch the server (run unconditionally)

```python
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
server = GGAInferenceServer()
server.run()
```

Then **Save & Run All** → **Submit to Competition**.

Kaggle reruns your notebook against all 32 games on its own servers.  
You do **not** need to keep your laptop on. Score appears on the leaderboard in about **6 hours**.

---

## 📁 Repository structure

```text
gga-single-file-agent/
├── agent.py              # the complete submission agent (one file)
├── README.md             # this file
└── LICENSE               # optional
```

---

## Design principles

- **Generalizes to hidden games** — no hard‑coded key names or per‑game rules
- **CPU‑safe** — imports only `numpy`, `PIL`, `io`, `collections`
- **Deterministic** — same history → same action; important for stable leaderboard runs
- **Per‑game reset** — clears all state when `obs.elapsed_s` drops near 0
- **Fast startup** — loads in under a second, well within the 15‑minute budget

---

##  Notes

- The local run writes a placeholder `submission.parquet`. That is expected; it is never scored.
- The real scoring happens during the competition rerun after you submit.
- Only public scores are visible during the competition; the private leaderboard decides the final rank.

---

##  License

MIT — feel free to fork, modify, and submit your own version.
