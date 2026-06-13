# Football Shorts Mode

A second, parallel pipeline that turns a full football match video into
short-form **9:16 clips of its key moments** (goals, great saves, cards, skills)
— each with a branded event banner and an upload-ready metadata sidecar, ready
to wrap in your own reaction/overlay and post.

It lives in [`core/football/`](../core/football) and runs **completely
independently** of the meeting/podcast pipeline in `core/`. It reuses the shared
infrastructure (ingestion, the Whisper model, ffmpeg, the transcript model) but
swaps in a different "brain" and a different renderer.

## Why a separate pipeline?

The meeting pipeline finds clips by reading the **transcript** and scoring
*conversational* hooks. That is the wrong signal for football: a goal is not a
good sentence — it is an **acoustic + visual event**. Bolting football onto the
meeting graph would entangle two products and rot both, so football is its own
package with its own typed state, graph, and nodes.

## The brain: lazy two-tier detection

Processing 90 minutes cheaply is the whole game. The trick is to spend the
expensive compute only on the few seconds that matter.

```
            whole match (90 min)
                   │
   ┌───────────────▼───────────────┐
   │ Tier 1  audio_events.py        │  cheap, deterministic, no LLM
   │ RMS energy envelope → peaks    │  crowd roar + commentator spikes
   └───────────────┬───────────────┘
        a handful of candidate windows (~15s each)
                   │
   ┌───────────────▼───────────────┐
   │ Tier 2  commentary + classifier│  expensive, only on candidates
   │ transcribe window → LLM agent  │  confirm + type + hook + facts
   └───────────────┬───────────────┘
                   │
        rank (fuse signals) → render → metadata
```

### Tier 1 — audio-energy peaks ([audio_events.py](../core/football/audio_events.py))

The single most reliable "something happened" signal in football is a sustained
spike in loudness. We compute a short-time **RMS energy envelope** over the whole
match (a single vectorised cumulative-sum pass — O(n)), smooth it so a lone
whistle is not a moment, and keep frames above an **adaptive threshold**
(`mean + k·std`). Contiguous loud frames collapse to their peak, near-duplicate
peaks merge (a goal's roar and celebration are one moment), and each survivor
becomes a padded `[peak − PRE_ROLL, peak + POST_ROLL]` window (buildup →
celebration).

No LLM, and **no new dependency** — `convert_to_wav` already emits 16 kHz mono
PCM, which stdlib `wave` + the existing `numpy` read directly.

### Tier 2 — commentary + classifier ([commentary.py](../core/football/commentary.py), [classifier.py](../core/football/classifier.py))

Only the candidate windows are transcribed: the WAV is loaded once and Whisper
runs on a **numpy slice per window**, so cost scales with candidate seconds, not
match length. An LLM agent (Mistral, structured output) then reads each
window's commentary and decides:

- **is it a real highlight** (otherwise the peak is a false alarm, dropped),
- **event type** (goal / save / near_miss / card / foul / skill / celebration),
- a **punchy hook title** and a **confidence**, and
- **team / player / minute / score — only if commentary states them** (never
  guessed; no fabricated scoreboards).

**Design decision — the LLM never sets timestamps.** Clip boundaries come from
the deterministic audio window; the model cannot see the video, so letting it
invent times would be guesswork. Detection stays grounded in the signal; the LLM
only classifies. If commentary is too thin to read, the moment is kept on audio
evidence alone (energy-derived confidence) so a real goal with garbled audio is
never silently dropped.

### Ranking ([events.py](../core/football/events.py))

`final = W_ENERGY·energy + W_CONFIDENCE·confidence + W_PRIORITY·type_priority`
(a goal outranks a foul). Overlapping windows are de-duplicated (keep the
higher-scored), and the best `TOP_N` survive.

## The renderer ([renderer.py](../core/football/renderer.py))

Football is wide and the ball is small, so the podcast pipeline's blurred-fill
9:16 leaves the action a speck. Instead each short is **letterboxed**:

```
┌────────────────────┐  1080 x 1920, dark branded canvas
│   ⚽ GOAL — 78'      │  ← event/score banner (ASS, top dark band)
│  2-1 • Real Madrid  │
│█ match full-width  █│  ← match scaled to 1080 wide, centred (real aspect)
│                     │  ← empty dark band for YOUR reaction/overlay
└────────────────────┘
```

The match keeps its real aspect (no cropping), the banner reads instantly on a
muted feed, and the lower band is left clear to composite a reaction cam. Text is
drawn with **ASS** (fonts by name, `PlayRes` pinned to the true 1080×1920) — the
same approach that fixed the podcast caption-size bug — not brittle ffmpeg
`drawtext` font paths. The banner shows only facts the pipeline established.

## Output

Per moment, in `outputs/football/`:

- `clip_NN.mp4` — the rendered 9:16 short.
- `clip_NN.meta.json` — facts + an upload-ready YouTube title, description, and
  hashtags ([metadata.py](../core/football/metadata.py)). You upload manually;
  nothing is auto-published.

## Run it

```bash
python football.py
# or non-interactively:
FB_SOURCE=<url-or-local-path> FB_LANGUAGE=auto python football.py
```

> **Copyright:** official broadcast footage is Content-ID protected. This tool
> is built to feed your own **reaction/overlay** workflow (you composite your
> cam/commentary into the clear lower band); use footage you have the right to.

## Tuning (all `FB_*` env vars, see [config.py](../core/football/config.py))

| Knob | Default | Effect |
|---|---|---|
| `FB_THRESHOLD_K` | 1.8 | peak sensitivity (`mean + k·std`); **lower = more candidates** on a quiet feed |
| `FB_MIN_GAP_SEC` | 25 | merge peaks closer than this into one moment |
| `FB_PRE_ROLL_SEC` / `FB_POST_ROLL_SEC` | 8 / 7 | buildup / celebration padding |
| `FB_TOP_N` | 5 | how many shorts to render |
| `FB_W_ENERGY` / `FB_W_CONFIDENCE` / `FB_W_PRIORITY` | 0.3 / 0.4 / 0.3 | ranking weights |
| `FB_BANNER` / `FB_CAPTIONS` | on / off | top event banner / bottom commentary captions |
| `FB_BG_COLOR` | `0x0E1116` | branded canvas colour |

## Scope boundaries (honest)

- **Audio thresholds need tuning on real footage.** The defaults are a starting
  point; tune `FB_THRESHOLD_K` per feed.
- **Score/minute are best-effort** — shown only when commentary states them.
- **Smart action-crop (ball tracking) is out of scope.** Letterboxing is the
  deliberate, robust choice; ball-tracking is a CV project of its own and a
  potential phase-2 upgrade.
- **Classification quality** depends on commentary clarity/language; the
  classifier's `is_event` gate is what filters false audio peaks.
