# Parley

A self-hosted, local-first server for talking characters. A client connects over a WebSocket and gets four things:
- a character that answers in short sentences, streamed from a local LLM;
- a WAV for each sentence, from its own voice service (Coqui TTS with XTTS-v2), which comes with a Voice Studio to record, clone and fine-tune voices;
- a turn engine that handles interruptions, events from the client, and what the user actually heard;
- speech input: the client streams its microphone, and the brain transcribes it with Whisper on the CPU.

Use it for any app with a talking character: a game NPC, a 3D avatar, a kiosk, a desktop companion or a web page. It runs entirely on your machine.

- **[The user guide](https://parareal.systems/Parley/),** for people who use Parley rather than run it: chatting, characters, scenarios, voices. A small VitePress site, in [guide/](guide/README.md); its pages are also readable as they are, from [Your first chat](guide/start.md).
- **[docs/PROTOCOL.md](docs/PROTOCOL.md):** the WebSocket protocol, for writing a client.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md):** how the brain works, and what's planned.

## Quick start

    ./ParleyServer.sh                 brain + llama.cpp (CUDA) with the models in models/ + the voice service
    ./ParleyServer.sh --cpu           the same without a graphics card (Without a graphics card, below)
    ./ParleyServer.sh --fake-llm      canned replies instead of llama.cpp: no model needed
    ./ParleyServer.sh --no-llm        an LLM you run yourself (PARLEY_LLM_URL) instead of llama.cpp
    ./ParleyServer.sh --no-voice      without the voice service: replies are text only
    ./ParleyCluster.sh                all of it on k3s instead (On Kubernetes, below)

| Address | What's there |
|---|---|
| `http://127.0.0.1:8770/` | The studio, the one page for everything. **Characters:** every character, to make, edit, copy, import, export or delete (each in a popup). **Scenarios:** what a new chat can start from, to make, edit, copy or delete. **Chat:** pick a character and a scenario, chat, watch chunks and state stream in, interrupt, regenerate. Its **Details** panel has the character's voice and the chat's reply profile (Character), events, contexts, flags and actions, with `say` and `narrate` lines word for word or written by the model (Events), the prompt the next reply would get (Prompt), and the protocol's frames (Log). **Voices** (while a trainer runs: Voice training, below): the Voice Studio, inside the page: make a voice by reading a script aloud or by uploading a recording you already have, check the takes, compile it, train it, try any voice. **Speech tools:** hear any voice, see how a line is rewritten for speaking, and, while a trainer runs, change the voice in a recording. **Status:** the services' state (LLM, model, GPU, voice service, and a trainer while one runs), the feature switches and the hosted providers. **API:** every endpoint of both services, with a console to send any request. The sidebar has the model, for every client, and whether each service answers; it folds to icons, and on a phone it slides in. With **Speak replies** on, it plays each chunk's audio like a real client and shows the time to first audio. **Hold to talk** speaks to the character through your microphone. |
| `ws://127.0.0.1:8770/ws` | Parley protocol v2, for your client. |
| `http://127.0.0.1:8771/` | llama.cpp: its own page and the OpenAI-compatible `/v1` API. |
| `http://127.0.0.1:8765/` | The voice service: the speech API (`/tts`, `/voices`) and the Voice Studio page (Voice, below). |
| `https://<this machine>:8766/` | The Voice Studio from a phone or another computer on your network (browsers allow the microphone only on https pages). The script prints the address and a QR code. |

- **Network:** the containers use the host network and bind 127.0.0.1, except the Voice Studio's https port 8766, which is open to your network so a phone can record. `PARLEY_VOICE_UI_BIND=127.0.0.1` closes it.
- **The voice service through the studio:** the brain passes `/voice/<path>` on to the voice service (`PARLEY_VOICE_URL`), so its page and its whole API also answer at `http://127.0.0.1:8770/voice/`, behind the brain's own checks (host, origin, `PARLEY_TOKEN`).
- **Stop and logs:** stop with `docker compose down`. Logs are in `docker compose logs -f brain` (or `llm`, `voice`).
- **Data:** `data/` holds the SQLite database, `settings.json` and generated audio. With no database, the brain makes a new one with the starter character, Wren, and five example scenarios; the studio's character library has more characters (**Add from library**). A database file that is damaged (or isn't SQLite) is never used or deleted: the brain renames it to `parley.sqlite.broken-<date>-<time>` (with its `-wal` and `-shm` files), starts a new one, and says so in its log. To start over on purpose, stop the brain and move `data/parley.sqlite*` away. `models/` holds the GGUF files (and an optional `presets.ini`). `stt/` holds the speech model (Speech input, below). `voice/` holds the speech models (`voice/models/`), the voices and Voice Studio projects (`voice/voices/`), cached lines and the https certificate; `PARLEY_VOICE_DIR` in `.env` puts it somewhere else. All are git-ignored, and the script creates them. Chats, generated audio and recordings are kept for 4 hours (Keeping data, below).
- **Permissions:** the containers run as your user, so their files stay yours.

**Features and .env.** This machine's settings live in `.env`, which is git-ignored. The first `./ParleyServer.sh` makes it from `example.env`, the template, which explains every line; or copy it yourself (`cp example.env .env`). docker compose reads it for the containers and the script reads it for its own switches. What you change on the studio's **Settings** page wins over `.env` (Settings in the studio, below), a variable set in your shell over that, and a script flag over all. After a change, run `./ParleyServer.sh` again (or `docker compose up -d`, which restarts only the containers whose settings changed). The switches, each `on` or `off`:

| Switch | Default | Off means |
|---|---|---|
| `PARLEY_HOSTED_MODELS` | off | only the local models; no provider is listed or contacted, even with a key set (Hosted models, below) |
| `PARLEY_HOSTED_VOICES` | off | only the local voices; no provider or speech server is offered (Hosted voices, below) |
| `PARLEY_BREEZE` | off | no Breeze voices; nothing of it is downloaded (Breeze voices, below) |
| `PARLEY_CHARACTER_MODELS` | on | every character replies with the model picked in the studio; setting a character's own one is refused |
| `PARLEY_TTS` | on | replies are text only; the voice lists and the Voice Studio keep working |
| `PARLEY_STT` | whisper | `off`: no speech input, and no speech model download |
| `PARLEY_SUMMARY` | on | no rolling summary |
| `PARLEY_AUTO_ACTIONS` | on | the model never picks a declared action; a client's `action.run` still works |
| `PARLEY_ATTITUDE` | on | characters feel the same about the user whatever happens (Attitude, below) |
| `PARLEY_VOICE_SERVICE` | on | the script doesn't start the voice service (as `--no-voice`) |
| `PARLEY_VOICE_UI_BIND` | 0.0.0.0 | `127.0.0.1`: the https Voice Studio answers only on this machine |
| `PARLEY_LAN` | off | Kubernetes only. `on`: the pages also answer to every device on your network, without a login (On Kubernetes, below) |

The brain logs its switches at startup (`Features: …`), clients get them in `welcome.features`, and the studio's Status page lists them.

**Settings in the studio.** The Settings page shows every setting of `.env` with its value and where it comes from (`.env`, `settings.json`, the default, or changed here), and changes them. A value set there wins over `.env`; *Reset* goes back to it. `.env` itself is never written.
- **Keys and tokens are never shown,** only whether one is set. A new one is sent once and never comes back.
- **Saving** first lists what changes and what starts again for it: the brain (a few seconds), the voice service (about 15 s), or llama.cpp (which loads its model again). The services restart themselves; nothing needs Docker or Kubernetes rights. Settings that decide how the containers are made (`PARLEY_DEVICE`, `PARLEY_VOICE_DIR`, `PARLEY_VOICE_SERVICE`, `PARLEY_LAN`, `PARLEY_VOICE_UI_BIND`) count from the next `./ParleyServer.sh` or `./ParleyCluster.sh`; a bare `docker compose up` doesn't know them.
- **Who may:** a browser on this machine, or anyone with `PARLEY_TOKEN` when one is set. Over `PARLEY_LAN` without a token the page shows nothing and refuses changes: the settings hold keys and decide where those are sent.
- **Not while a voice trains:** a restart would take the GPU back from it.
- **Where they are:** `data/overrides/overrides.json`, readable by you only. Each other service gets a file with just its own settings. Deleting the folder and restarting takes every change back.
- **Not on the page:** what could lock you out of it or only makes sense inside the containers (`PARLEY_BIND`, `PARLEY_PORT`, `PARLEY_ALLOWED_HOSTS`, the folders inside the containers).

**Quality.** `PARLEY_QUALITY` sets how much of the machine Parley uses. `auto`, the default, picks a level at every start from the GPU's memory (less `PARLEY_GPU_RESERVE_GB`) and the RAM:

| Level | `auto` picks it when | Context | Speech models |
|---|---|---|---|
| `low` | under 10 GB of GPU memory, or under 12 GB of RAM | 4,096 | one; nothing waits in RAM, so a change of voice model loads it from disk (10–20 s) |
| `mid` | anything between | 8,192 | one on the GPU, up to two more parked in RAM (1.1 GB each), back in about a second |
| `high` | 20 GB of GPU memory or more | 16,384 | up to three on the GPU |

- **A voice model** is the built-in one (its speakers and `clone:` voices share it) or one `trained:` voice.
- **Layers on the GPU:** at every level llama.cpp puts as many of the chat model's layers on the GPU as fit when it loads, and leaves room for speech. `PARLEY_LLM_GPU_LAYERS` sets a number instead, and `PARLEY_LLM_CTX` a context; both then win over the level.
- **Sharing the GPU with a game or another program:** set `PARLEY_GPU_RESERVE_GB` to what it needs. Memory taken after the model has loaded isn't noticed: the next load is.

**Keeping data.** `PARLEY_KEEP_HOURS` (default 4) is how long content is kept; both services check every 10 minutes and at startup, and `0` keeps everything.

| What | Deleted when | Kept |
|---|---|---|
| Chats, with their messages, flags, summaries and fired actions | nobody has used the chat (a message, a reply, an event) for that long. A chat that is open is never deleted; it can go once it has been closed that long | characters, scenarios, settings |
| Reply audio (`data/audio`) and the voice service's cache of spoken lines (`voice/cache/*.wav`) | the file is that old | the per-voice speaker data in `voice/cache/voices/` (no text in it) |
| A Voice Studio voice's training material: its takes, uploads, the text of imported lines and the training transcripts | nobody has recorded, imported or trained on that voice for that long, and it isn't importing, waiting to train or training | its outputs: the compiled clip (`<name>.wav`, "clone: <name>.wav", the one file a clone voice uses), the trained model and an unsaved training result |

Deleted chats are overwritten in the database file (SQLite `secure_delete`), and its write-ahead log is emptied after each sweep. After the material goes, a voice can be compiled or trained again only from new recordings. Both services log what they delete (`[chats]`, `[audio]`, `[cache]`, `[studio]`). The voice service's log also holds the text of each line it speaks; `docker compose logs` keeps it until the container is removed.

**Requirements:**
- Docker with the Compose plugin;
- an NVIDIA GPU with the NVIDIA Container Toolkit, for the bundled LLM and the voices: XTTS-v2 takes about 2–3 GB of GPU memory. Or no GPU at all, much slower (Without a graphics card, below);
- a chat model: the first start offers to download the default one (7.4 GB; The model, below);
- the first start downloads XTTS-v2 (about 1.8 GB), and asks about Breeze voices (5 GB; Voice, below);
- for speech input, about 0.6 GB of RAM and some CPU (Speech input, below). No GPU.

**Without a graphics card.** `PARLEY_DEVICE` picks what is built and run: `gpu`, the default, or `cpu`.

    ./ParleyServer.sh --cpu                      build and start the CPU version (--gpu: the other one)
    PARLEY_DEVICE=cpu docker compose build       only build it

Put `PARLEY_DEVICE=cpu` in `.env` to keep it: then the script, `docker compose` and `./ParleyCluster.sh` all use it. The images have their own names (`parley-voice:cpu`), so both versions can be on one machine. They are also smaller: the voice image takes 3.4 GB instead of 11.5 GB, llama.cpp's 1.2 GB instead of 7.1 GB.
- **The chat model:** use a small one. Measured on a Core i7-14700K, a fast desktop processor:

  | Model | Replies | Reading a 1,000-token prompt (later turns reuse most of it) | RAM |
  |---|---|---|---|
  | Gemma 4 E4B (Q4_0, 5.2 GB file) | 22 tokens/s | 6 s | 3.2 GB |
  | Gemma 4 12B (Q4_K_M, the default) | 9 tokens/s | 21 s | 6.7 GB |

  On a slower processor, raise `PARLEY_LLM_TIMEOUT` (120 s) if long chats get no answer. Or run the chat model elsewhere: `--no-llm` with `PARLEY_LLM_URL`, or a hosted model.
- **Speech:** XTTS-v2 needs 0.8 to 1 s for each second of speech on that processor, and about 4 GB of RAM while it loads. On a slower one it falls behind, with pauses between sentences. Hosted voices and speech servers don't have this problem.
- **Not there:** Breeze voices, which need an NVIDIA GPU (or a Mac's: On a Mac, below). ParleyTrainer needs an NVIDIA GPU too.
- `auto` quality picks `low`. The GPU settings (`PARLEY_GPU_RESERVE_GB`, `PARLEY_LLM_GPU_LAYERS`) do nothing.

## The model

Any GGUF model that llama.cpp can run works. llama.cpp runs as a **router**: every `.gguf` in `models/` is listed, and one at a time is loaded. With none there, `./ParleyServer.sh` asks whether to download the default one; nothing is downloaded without a yes.

- **The default** is Gemma 4 12B instruct (Google, Apache-2.0): `models/gemma-4-12B-it-Q4_K_M.gguf`, 7.4 GB, from the Hugging Face repo `lmstudio-community/gemma-4-12B-it-GGUF`. It is a general-purpose instruct model, a good fit for general-audience projects.
  - The script takes a pinned revision, checks the file's SHA-256, and goes on where it stopped if the download was cut off. It asks only at a terminal, and `./ParleyCluster.sh` doesn't ask: there, put the file in `models/` first.
  - It has hybrid thinking, which stays off: llama.cpp runs with `--reasoning off` and `--reasoning-budget 0`, and the brain ignores any `reasoning_content` in the stream, so none of it is ever spoken.
- **Other models:** put another instruct GGUF in `models/` and pick it in the studio's model dropdown, or start with it: `PARLEY_LLM_MODEL=<file>.gguf ./ParleyServer.sh` (with or without `.gguf`).
- **The character card and system prompt** set the tone, whatever the model.

**Switching models.** The studio's dropdown, the `model.select` message (docs/PROTOCOL.md) and `POST /api/models/select` all do the same:
1. Replies in progress, in every chat, are interrupted.
2. The old model is unloaded and the new one loaded. Every client gets `models` frames: `loading` with progress, then `loaded`, or `failed` with the reason.
3. A message sent meanwhile waits, in state `thinking`, until the model is loaded (at most `PARLEY_MODEL_LOAD_TIMEOUT`, 300 s). A new chat's greeting comes from the card and does not wait.

The selection is the same for every client, and the last one wins. It is not saved. When the brain starts, it keeps a model the LLM already has loaded (so restarting only the brain changes nothing); otherwise it loads the default.

**A chat model per character.** A character can name its own model (the studio's character popup, **Chat model**; `character.update` with `fields.model`). Its replies, action decisions and summaries then use that model, and characters without one use the selection above. `PARLEY_CHARACTER_MODELS=off` turns this off: the field is hidden, a model already stored on a card is kept but not used, and setting one answers `feature_off`.
- **A local model** is loaded when a chat with that character opens, and again before any of its replies if another chat loaded something else meanwhile. The router holds one local model at a time, so this is a switch: replies in progress in other chats are interrupted first, and alternating between characters with different local models reloads each time.
- **A hosted model** loads nothing and interrupts nothing.
- **Other characters** go back to the selection, which `models` reports as `selected`; `current` is the model in use now.
- A character's model that disappears (a file removed, a provider's key taken out) is reported once per chat, and its replies use the selection.

A switch takes as long as reading the model file: a few seconds from an SSD or the page cache, but about 85 s for a 12B Q4 file on a spinning disk. Progress counts only the upload to the GPU, so it sits at 0% while the file is read. Keep `models/` on an SSD if you switch often.

**How llama.cpp runs it** (`docker-compose.yml` explains each flag):
- router mode: `--models-dir /models --models-max 1` (one model in VRAM at a time);
- the context window and the layers on the GPU that fit this machine (Quality, above; `charts/parley/files/llm.sh` works them out);
- q8_0 KV cache, flash attention;
- prompt caching with `--cache-reuse 256`;
- one slot, Jinja templates from the GGUF, no thinking.

Every model the router starts gets these flags.

**Per-model settings** (optional): `models/presets.ini`, a llama.cpp model preset. It is used only when it exists.

    version = 1

    [*]
    ; settings for every model

    [gemma-4-12B-it-Q4_K_M]
    ; one model, by id: its file name without .gguf
    temp = 0.6

- Keys are llama-server's long flag names without the dashes, such as `ctx-size` or `n-gpu-layers`.
- The command line wins over the preset. So a preset cannot change the flags listed above. To set one of those per model, remove it from `docker-compose.yml` and put it in the preset's `[*]` section, then override it in a model's section.
- llama.cpp reads the preset at startup: `docker compose restart llm` after editing it.

**Speed** (gemma-4-12B Q4_K_M on an RTX 4070 Ti SUPER 16 GB, 2026-12-13, beside the voice service):

| Layers on the GPU | Writes | First sentence | Reads a new prompt | GPU memory |
|---|---|---|---|---|
| 32 of 48 | 20 tok/s | 0.96 s | 1,400 tok/s | 5.5 GB |
| 40 of 48 | 29 tok/s | 0.80 s | 2,000 tok/s | 6.5 GB |
| all | 65 tok/s | 0.31 s | 3,600 tok/s | 7.7 GB |

- **The last few layers matter most,** so let them all on if the card has room. Models differ: this Gemma has 48 layers, a Mistral-based 12B has 40. `all` means all for any model.
- **The context costs little:** 8,192 tokens take about 40 MB more than 4,096 with this model.
- **When memory runs out** ("CUDA out of memory" from the LLM or the voice service, which share the GPU), set `PARLEY_GPU_RESERVE_GB` first, then a smaller model, then fewer layers.
- If another app renders on the same GPU, capping its frame rate gives the model more of the card.

**Chat templates.** A template with no system role (Mistral v3 Tekken, for example) is handled by default: the brain never sends a `system` message, and the system and character text open the first user turn (`PARLEY_LLM_SYSTEM_ROLE=merge`). Use `native` for a model whose template has a system role.

**Samplers:** temperature 0.7, top_p 1.0, min_p 0.05, DRY 0.8 / 1.75 / 2. A reply is at most 200 tokens and 3 sentences.

**Hosted models.** Besides the local model, Parley can answer with hosted models: OpenAI, Anthropic (Claude), Google Gemini, Moonshot (Kimi), OpenRouter, a local Ollama, or any OpenAI-compatible endpoint.
- **Setting one up:** in `.env`, switch them on (`PARLEY_HOSTED_MODELS=on`, off by default) and add a key (for example `ANTHROPIC_API_KEY=…`), then restart. The provider's allowlisted models then appear in the model chooser as `<provider>:<model>`, grouped by provider. Ollama and a custom endpoint need the switch too, plus their model list.
- **Picking one** loads nothing and leaves the local model in memory. Replies, action decisions and summaries go to the picked model. A character can use one as its own chat model too.
- **While the GPU is lent out** (voice training), a hosted model keeps answering. Local models, Ollama and a custom endpoint on this machine wait.
- **Privacy and cost:** conversations sent to a hosted provider leave this machine, cost money per token, and are subject to that provider's terms and content rules.
- **The Status page** shows each provider, whether it has a key (yes/no), and what it lists. Errors such as a bad key, no credit or rate limits appear as plain messages in the chat.
- **Claude's defaults:** Claude runs at low effort for quick spoken replies, and the larger Claude models use Anthropic's server-side fallbacks when a safety classifier declines. `PARLEY_HOSTED_EXTRA` changes both.
- **Starting on one:** `PARLEY_LLM_MODEL=anthropic:claude-haiku-5-5` starts the brain on a hosted model.
- **Shared key names:** `OPENAI_API_KEY` and `GEMINI_API_KEY` also turn on that provider's hosted voices (Voice, below).

**A remote endpoint** (with `--no-llm`): set `PARLEY_LLM_MODEL` to the endpoint's model name.
- An endpoint that is not a llama.cpp router serves one fixed model. The dropdown shows only that one, and selecting another answers `models_unsupported`.
- If it rejects unknown request fields, also set `PARLEY_LLM_MIN_P=0 PARLEY_LLM_DRY_MULTIPLIER=0`.

## Speech input

The brain transcribes the client's microphone itself, with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on the CPU, so the GPU stays free for the LLM. The protocol is in docs/PROTOCOL.md (Microphone).

- **The model** lives in `stt/<name>/`: `stt/small.en/` by default (English only, MIT, 0.5 GB). `./ParleyServer.sh` downloads it once from Hugging Face if it is missing:
  - it says so, checks every file's size and SHA-256 against the pinned revision, and continues without speech input if the download fails;
  - by hand: `docker run --rm -u "$(id -u):$(id -g)" -v "$PWD/stt:/stt" parley-brain python -m parley.sttmodel fetch --model small.en` (`list` shows the models it knows, `check` verifies one).
- **Other models:** `PARLEY_STT_MODEL=large-v3-turbo ./ParleyServer.sh` (multilingual, 1.6 GB) or `distil-large-v3` (English, 1.5 GB); the script downloads either. They are more accurate but take 2–4 s per utterance on a fast desktop CPU, against 0.5–1 s for small.en (docs/ARCHITECTURE.md, Speech input, has the measurements). Any other CTranslate2 Whisper model works too: put its files (`model.bin`, `config.json`, `tokenizer.json`, the vocabulary) in `stt/<name>/` and set `PARLEY_STT_MODEL=<name>`.
- **No model** (or `PARLEY_STT=off`): the brain runs as before, without speech input; `mic.start` answers `stt_unavailable`. `GET /api/info` says which under `stt`.
- **The brain never downloads anything itself:** `stt/` is mounted read-only, and Hugging Face is set offline in the container.
- **Testing without a model:** `PARLEY_STT=fake` uses an energy-threshold VAD and transcribes every utterance as `"test speech of N.N seconds"`. A brain with the fake LLM and fake speech input needs no model, GPU, voice service or `stt/`:

      docker build -t parley-brain services/brain
      docker run --rm --network host -e PARLEY_PORT=8790 -e PARLEY_LLM=fake -e PARLEY_STT=fake parley-brain

  The studio is then on `http://127.0.0.1:8790/`. Its chats are stored inside the container and go with it. Clients that ask for audio get it from the voice service on :8765 if it is running, and text only if not.

## Voice

The voice service (`services/voice`, the `voice` container) turns text into speech with [Coqui TTS](https://github.com/idiap/coqui-ai-TTS): XTTS-v2 by default, with 17 languages, cloning and fine-tuning. The brain asks it for each reply sentence; any other program on this machine can use its plain API too:

- `GET /voices`: the voice names, one per line. `GET /tts?text=..&voice=..&rate=..&volume=..&pitch=..` returns a WAV. `POST /vc?voice=..` re-voices an audio file you send. The full API is at the top of `services/voice/server/voice_server.py`.
- **Voices:** the model's built-in speakers; `clone: <file>.wav`, any clip in `voice/voices/` (6–30 s of clean speech is plenty), and the five recordings that come with Parley (`services/voice/server/samples`; a clip of yours with the same name takes the place of one); and `trained: <name>`, a voice fine-tuned in the Voice Studio. With `PARLEY_BREEZE=on`, also `breeze: <name>` for every clip (Breeze voices, below).
- **Emotion clips:** a `clone:` voice can have a clip per emotion. Next to `voice/voices/wren.wav`, put `wren.happy.wav`, `wren.sad.wav` and so on, named after the emotion tags the model writes (`[happy]`, `[sad]`; the tag's first word). A reply sentence tagged `[happy]` is then spoken with `clone: wren.happy.wav`, the other settings unchanged; a sentence without a tag, or with an emotion that has no clip, uses `wren.wav`. The brain re-reads the voice list at most every 30 s, so a new clip works within half a minute.

**The Voice Studio** (the studio's **Voices** page at `http://127.0.0.1:8770/#voices`; on its own at `http://127.0.0.1:8765/`, or the https address from a phone). It takes recordings while a trainer runs (Voice training, below); without one, the voices that are there can still be heard, compiled and deleted:
1. **New voice:** name it, pick the language, and choose how to give it your voice: read the script aloud, or upload recordings you already have (as many files as you like; they are imported straight away, as in step 2).
2. **Record:** read the script one line at a time. Each take is trimmed, levelled and checked (too quiet, clipped, noisy) as it is saved. Or **upload**: a file for one line, or *Import recordings*: pick any number of recordings of the voice, each up to 45 minutes (400 MB). Each is cut into sentences at its pauses and transcribed with Whisper, one file after another in the background, so you can add more while it works or leave the page. The page shows the file in hand, how many are waiting, and what each one gave; *Stop importing* drops the waiting files and keeps the clips already added. A file that can't be read is reported and skipped, and the rest go on. Files still waiting when the voice service restarts are dropped (send them again).
3. **Review:** every recording with its text: play one or all, redo it, fix the text (it must match what is said), delete it.
4. **Compile:** builds `voice/voices/<name>.wav` from your cleanest takes. It is listed as `clone: <name>.wav` and works straight away.
5. **Train** (optional; 100+ seconds of recordings): fine-tunes XTTS-v2 on all takes (Voice training, below).
6. **Save:** a training result is a trial until you save it. Listen to `trial: <name>`, then *Save this voice* to make it `trained: <name>`, or discard it. A saved voice keeps speaking until a new result replaces it.

Pick a voice for a character on the studio's Chat page (Details, Character; voices made on the Voices page join the list when you go back), in the character popup (**Edit**), or with `PATCH /api/characters/{id}`.

**A character from a voice.** `tools/voice_character.py` listens to a voice's recording and has the local chat model write somebody who could sound like that:

    python3 tools/voice_character.py "breeze: wren"                      print what it measured and the character
    python3 tools/voice_character.py "breeze: wren" --create             and make it on the server, with that voice
    python3 tools/voice_character.py "breeze: wren" --out wren.json      or keep it as a card file, for the studio's import

- **The voice** is a `clone:`, `breeze:` or `trained:` voice, or any audio file. Built-in and hosted voices have no recording.
- **What the voice decides:** man or woman, the temperament (a level voice gives a stoic or steady character, one that leaps about an emotional or volatile one), the way of talking, the kind of story and roughly the age. Chance decides the rest, so every run writes somebody else. `--seed` repeats a run, `--hint "a retired wizard"` says what you want, and `--tag` adds a tag.
- **The name** is the voice's, so you can tell at a glance whose voice is whose: `breeze: wren` speaks for Wren. A voice with a label for a name, such as `calm_deep`, gives a character called "Calm Deep", and the description says what people call them. `--name` picks another.
- **What is said in the recording** stays out of the character: the chat model sees it once, to tell the language, the mood and whether somebody is reading aloud.
- **What it needs:** Docker, the `parley-voice` image (and `parley-brain` for `--create`), and a loaded chat model. It measures without a network or the GPU, in about 15 s (30 to 40 s when Whisper has to write down the words, which takes 4 GB of RAM). The model then writes for about half a minute, and a chat's reply waits its turn meanwhile.
- **What it checks:** the model reads its own first line again and writes another one if a stranger wouldn't follow it or it has nothing to do with the scene. Worn-out names and props, a character who is angry for no reason, and people called only "T" are asked out too.
- **Read the character before you keep it:** a small model gets a detail wrong now and then.

**Other models.** `--model vits` (fast; 109 English speakers) or `--model fastspeech2` (fast and steady, one English voice) in the voice service's `command:`. They can't clone by themselves; a `clone:` voice is applied to them with a voice-conversion model (`--vc openvoice`, the default, `knnvc` or `freevc`).

**Breeze voices.** [Breeze 2](https://huggingface.co/BreezeBlue/Breeze-TTS-2) is the most natural of the local voices. `./ParleyServer.sh` asks once whether you want it, and writes the answer to `.env` (`PARLEY_BREEZE=on` or `off`); the switch on the Settings page changes it later. Until a yes it is off. Then every `clone:` voice is listed a second time: `clone: wren.wav` is XTTS speaking like the clip, `breeze: wren` is Breeze. There is nothing to train.
- **Emotions.** A reply's emotion tag (`[sad]`, `[whispering]`) becomes a direction for how to say the line. `/tts` takes it as `emotion=`; the other voices ignore it.
- **First use.** The voice service downloads the model (5 GB, to `voice/models/breeze/`) in the background; the Status page shows how far it is. Then Whisper writes down what each clip says, which Breeze needs to copy it: about 10 s per clip on the CPU, once.
- **GPU.** It takes 4.3 GB and needs 4.7 GB free beside the chat model. At the quality levels low and mid it takes turns with the other speech models, so the first line after a change from another voice waits 4 to 16 s (4 when the file is still in the system's disk cache, 11 and 16 seen when it had to come from an SSD). It runs in a process of its own, which ends when a training or another voice needs the memory.
- **Speed.** 0.2 to 1.2 s per sentence on an RTX 4070 Ti SUPER, faster than it plays.
- **Limits.** English and Chinese only; a line in another language is refused, and that reply is text only. It needs an NVIDIA GPU and a 64-bit Intel or AMD processor.
- **Licence.** The model and the speech it makes are for research and other non-commercial use only (Licenses, below).

**Run-on guard.** XTTS can keep talking past the end of its text: an extra word, babble or a made-up phrase, worst on short lines and on voices trained on a few long clips. Each line gets a time limit from its text (1.5 s plus 8 characters a second). A take over the limit is made again, up to 3 takes; if all run long, the shortest is cut at its first pause after the expected length. The log says `ran on past its text`. A `clone:` voice of the same speaker usually runs on far less than a voice trained on few clips; retraining on many short clips helps most.

**Spoken text.** `/tts` reads a rewrite of the text made for speaking: numbers, money, times, units, symbols and abbreviations spelled out, markup, emoji and stage directions (`[...]`, and the parentheses the brain drops, above) dropped, dashes and other asides as pauses, lone acronyms read as letters. `spoken=` reads your own rewrite instead; `rewrite=0` reads the text as it is. Each WAV carries both texts and the settings as RIFF INFO metadata.

**Voice changers.** `fx=` runs the speech through an effect, so one voice can play several characters: `deeper`, `higher`, `bigger`, `smaller`, `giant`, `tiny`, `elder`, `robot`, `alien`, `radio`, `phone`, `muffled`, `hall`, `cave`, `chorus`; join several with `+`.

**Hosted voices.** The voice service can also speak with ElevenLabs, OpenAI and Google Gemini, and with OpenAI-compatible speech servers you run yourself (openedai-speech, Kokoro-FastAPI, a Qwen-TTS server). They are off until `PARLEY_HOSTED_VOICES=on` in `.env`. Then a provider is offered once it is set up: put its key in your shell or `.env` (`ELEVENLABS_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`), or list your servers in `PARLEY_VOICE_SPEECH_SERVERS`, and restart the voice service. With the switch off, a line in a hosted voice fails with a message naming the switch. A provider's voices join every voice list, named `<provider>: <voice>`:
- `elevenlabs: <name>`: your account's voices. `elevenlabs: <voice id>` works too and survives a rename; two voices with one name are listed as `<name> (<id>)`.
- `openai: alloy`, `openai: coral`, …: `tts-1` and `tts-1-hd` have fewer voices than the default `gpt-4o-mini-tts`.
- `gemini: Kore`, `gemini: Puck`, …
- `<server>: <voice>`: a speech server's own list, or OpenAI's six standard names when it doesn't publish one.

Pick one for a character like any other voice. Each provider is also a model in the Voice Studio's *Try a voice*. Hosted lines get the same spoken-text rewrite, rate, pitch, volume, voice changers, metadata and cache as local ones, so a repeated line costs nothing. They need no GPU, so they keep speaking while a voice trains. A failure comes back as a plain sentence with its status: 400 (voice or text refused), 402 (out of credits), 429 (rate-limited), 502 (key refused or provider failed) or 504 (no answer). The brain then sends that reply as text only.

**The text of every line spoken with a hosted voice is sent to that provider,** under its own terms and content rules. Only configured providers are contacted. Keys are read from the environment only and are never logged or shown in `/api/info`. `OPENAI_API_KEY` and `GEMINI_API_KEY` are the same names the brain's hosted models read, so setting one turns on both (Hosted models, above). Speech servers, separated by `;`, each `<name>=<url>` with the URL up to `/v1`, optionally `model=` (default `tts-1`) and `voices=<a>,<b>`:

    PARLEY_VOICE_SPEECH_SERVERS="local=http://127.0.0.1:8000/v1; qwen=http://127.0.0.1:8088/v1 model=qwen3-tts"

## Voice training

**The trainer isn't public** for now, so this section describes something you can't install yet. Everything else works without it: the built-in voices, `clone:` voices from your own clips, Breeze and hosted voices.

Fine-tuning XTTS-v2 on a Voice Studio voice's recordings is the job of a project of its own, **ParleyTrainer**, in a folder beside this one. Making voices in the Voice Studio goes with it: the pages take recordings, and mention training, only while a trainer runs. Parley doesn't start it and doesn't need it to speak: the voices already there work, and a clip put into `voice/voices/` by hand is a `clone:` voice at once (Voice, above).

    cd ../ParleyTrainer && ./ParleyTrainer.sh     build it and leave it running; it finds this folder's settings

- **They share the voice folder.** ParleyTrainer mounts the same `voice/models` and `voice/voices` (or the ones under `PARLEY_VOICE_DIR`) at the same places as the voice service, so a finished voice is there at once: listen to it, save it, pick it for a character. A trained voice needs no trainer to speak.
- **How Parley notices it.** A running trainer keeps a small file in the voices folder up to date (`.trainer.json`). While it does, the studio has its **Voices** page, *Make a new voice* on the Chat page, and *Change the voice in a recording* under Speech tools; the Voice Studio has **New voice**, **Record** and **Train it**; and the Status page shows the trainer. When it stops, they go away within half a minute or so. The API takes recordings either way. Everything between the two goes through files there, so it works with docker compose and on Kubernetes alike.
- **The GPU is lent to it.** Training needs 9.6 to 12 GB of GPU memory. *Start training* checks the GPU first and asks: what is free, what will be unloaded, whether that is enough, and what pauses. Then the brain unloads the chat model and the voice service its speech models, and both load again when the training ends. Meanwhile chat replies and new speech are paused (a hosted chat model and hosted voices go on); the studio says so at the top, switches the message box off, and marks what is paused on its Status page. If the trainer dies, speech is back within half a minute and the chat model within five minutes.
- **Not on a Mac,** which has no NVIDIA GPU (On a Mac, below). Train on a machine with one, and let the Mac copy what you save there (next point).
- **Another Parley can copy the voices trained here.** Give both the same `PARLEY_VOICE_SHARE_KEY` (long and random), and the second one `PARLEY_VOICE_FOLLOW`, the address of this one's voice service. Every minute the second asks for the voices saved here and copies the new and saved-again ones (about 1.8 GB each), which it then lists as `trained: <name>`. The voice's compiled recording (`<name>.wav`) comes too, when it changes here, so the second one also has `clone: <name>.wav` and, with Breeze on, `breeze: <name>`. Nothing else travels: no takes, no result nobody saved. A voice deleted here stays there, and a recording the second one made itself under that name is never replaced.
  - **The second one has to reach this voice service.** On Kubernetes with `PARLEY_LAN=on` it is port 8782 of this machine's network address. With docker compose the voice service listens on 127.0.0.1 only; `PARLEY_VOICE_BIND=0.0.0.0` opens it, and with it the whole speech API, to your network.
  - **Without the key** the routes answer 404, and with a wrong one 403. A redirect is never followed, so the key goes nowhere else.
  - **On a Mac** the voice service's LaunchDaemon needs that machine's address allowed by macOS's Local Network privacy (docs/MAC.md, Trained voices).
- **Recordings are kept for `PARLEY_KEEP_HOURS`** (4 by default; Keeping data, above) after the last recording, import or training, never while a job waits or runs. Record and train in one sitting; the trained model and the compiled clip stay.

Its README has the rest: time and disk, training from the command line, its settings.

**Licenses.** The voice service uses [Coqui TTS](https://github.com/idiap/coqui-ai-TTS) (MPL-2.0). XTTS-v2's weights come under the [Coqui Public Model License](https://coqui.ai/cpml), which allows **non-commercial use only**; the image accepts it for you (`COQUI_TOS_AGREED=1`), so check that it fits your project. [Breeze 2](https://huggingface.co/BreezeBlue/Breeze-TTS-2/blob/main/LICENSE) allows research and **non-commercial use only**, for its weights and for the speech made with them; it is fetched only with `PARLEY_BREEZE=on`; it runs on [audio.cpp](https://github.com/0xShug0/audio.cpp) (Apache-2.0), which is in the image. The other models have licenses of their own, so check each one you use. Record or upload only voices you have permission to use.

The recordings in `services/voice/server/samples` are excerpts from the [CSTR VCTK Corpus 0.92](https://doi.org/10.7488/ds/2645) by Junichi Yamagishi, Christophe Veaux and Kirsten MacDonald, University of Edinburgh, The Centre for Speech Technology Research, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): sentences joined, levels matched, low rumble filtered out, converted to 44.1 kHz. `credits.json` beside them has the speaker and the credit line of each. Pass those on with the files.

## On Kubernetes

The Helm chart `charts/parley` runs the same services from the same folders on this machine's k3s instead of docker compose. Run one or the other: both want the same GPU memory, ports and database.

    docker compose down                     stop the docker compose stack, if it runs
    ./ParleyCluster.sh                      build the images and install or upgrade the chart

Then open **`http://10.43.0.80/`**. Nothing outside the cluster is set up: no host names, no certificates to trust, no sudo. The script only does what Helm can't, which is to build the images and hand them to k3s. After a change to `.env` or the chart alone, Helm is enough:

    helm upgrade parley charts/parley -n parley --reset-then-reuse-values --set-file env=.env \
        --set-file overrides=data/overrides/setup.env

| Address | What's there |
|---|---|
| `http://10.43.0.80/` | The studio (Chat, Characters, Scenarios, Voices, Speech tools, Status, Settings, API). Its Status page links to the logs and to start and stop |
| `http://10.43.0.81/` | The same; clients connect to `ws://10.43.0.81/ws` |
| `http://10.43.0.82/` | The voice service: the Voice Studio and the speech API |
| `http://10.43.0.83/` | llama.cpp |
| `http://10.43.0.84/mcp` | The MCP server, for other tools (below) |
| `http://10.43.0.85/` | Logs, and start or stop each service (the Scale button: 1 or 0). To restart one, delete its pod: a new one starts |

- **Only this machine can open it,** unless you open it to your network (next point). These are addresses inside the cluster (`addresses` in `values.yaml`), which your network and the internet can't reach, and no ingress or tunnel points at them. A network policy closes the services to everything else in the cluster. The one exception is the Voice Studio for phones on :8766, as with docker compose (`PARLEY_VOICE_UI_BIND=127.0.0.1` closes it).
- **From other devices:** with `PARLEY_LAN=on` in `.env`, the same pages also answer on this machine's network address, one port each, and the studio's Status page shows the address. Ports, because 80 and 443 may belong to the cluster's own ingress controller.

  | Address | What's there |
  |---|---|
  | `http://<this machine>:8780/` | The studio |
  | `http://<this machine>:8781/` | The same; clients connect to `ws://<this machine>:8781/ws` |
  | `http://<this machine>:8782/` | The voice service |
  | `http://<this machine>:8783/` | llama.cpp (`/v1` for OpenAI-compatible clients) |
  | `http://<this machine>:8784/mcp` | The MCP server |

  - **There is no login.** Every device on your network, guests' and smart-home ones too, can read and delete chats and characters, change voices, switch models and use the GPU. Only devices in the same /24 network get in; `lan.from` in `values.yaml` narrows that to single addresses.
  - **Logs, start and stop stay on this machine:** :8785 only says so.
  - Use the IP address, not a host name. It is plain http, so browsers allow no microphone there (next point).
  - `PARLEY_TOKEN` protects the studio, the protocol and the MCP server, but not llama.cpp or the voice service's own port, and clients on this machine then need it too.
- **The microphone:** browsers allow it only on secure pages, so for *Hold to talk* and recording voices use `http://127.0.0.1:8770/`, which counts as one. The addresses above also answer on https, with a certificate the chart makes; a browser warns about it until you trust its authority (`kubectl -n parley get secret tls -o jsonpath='{.data.ca\.crt}' | base64 -d`), whose key was never stored.
- **Names instead of addresses:** the pages also answer to `parley.internal`, `studio.parley.internal` and so on (`domain` in `values.yaml`), if your DNS or `/etc/hosts` knows them.
- **Native clients keep their addresses:** `ws://127.0.0.1:8770/ws`, the voice service on :8765 and llama.cpp on :8771 still answer on this machine (`localPorts` in `values.yaml`). A client with legacy TLS can use these or the `http://` addresses; https needs TLS 1.2 or newer.
- **Settings** still come from `.env`; the chart puts them in its Secret `env` (and Helm keeps them in its release Secrets). In a pod, `127.0.0.1` is the pod itself, so give an LLM or speech server you run yourself this machine's network address.
- **Voice training:** ParleyTrainer runs beside the cluster, in Docker (Voice training, above). It reaches the brain at `http://127.0.0.1:8770`, so leave `localPorts` on.
- **Without a GPU:** `PARLEY_DEVICE=cpu` in `.env`, then `./ParleyCluster.sh`. Helm alone isn't enough for this one: the images change too.
- **Starting and stopping** on the management page lasts until the next upgrade, which goes back to `.env`.
- **Removing it:** `helm -n parley uninstall parley`. Your folders stay.
- **Requirements:** k3s, helm 3.14 or newer, and, unless `PARLEY_DEVICE=cpu`, the NVIDIA Container Toolkit installed before k3s started (then `kubectl get runtimeclass nvidia` finds it). The images are stored twice more (in a small registry on 127.0.0.1:5077, and by k3s), which takes roughly 30 GB. Old versions stay in the registry; deleting the volume claim `registry` and running the script again starts it afresh.

## On a Mac

An Apple silicon Mac runs Parley too, set up by hand: **[docs/MAC.md](docs/MAC.md)** has every step, with no Homebrew, and sudo only to start it at boot. Docker on a Mac has no GPU, so the two parts that need one run on macOS itself:

| Part | Where it runs |
|---|---|
| The chat model | llama.cpp's macOS build, on Metal, started with the same flags as the `llm` service |
| The voice service | macOS, in a Python environment of its own, XTTS on the Apple GPU (`--device mps`) |
| The brain | Docker, in [Colima](https://github.com/abiosoft/colima)'s VM; it reaches the other two at `host.lima.internal` |

- **Measured on a Mac mini M4 with 16 GB,** Gemma 4 12B and XTTS: replies at 12.8 tokens a second, and the first audio of a reply after about 5 s (about 1 s on an RTX 4070 Ti SUPER). XTTS takes 0.57 s for each second of speech there, against 1.39 in the voice container on the CPU.
- **Memory is the limit.** macOS, the GPU and the VM share the 16 GB, and the 12B model keeps 8.7 GB of it.
- **Breeze runs on Metal** (audio.cpp's macOS build), but not beside a 12B model on 16 GB, and on the base M4 it is slower than real time.
- **It starts at boot with nobody logged in** (LaunchDaemons). It listens on 127.0.0.1 only, as on Linux; Caddy in front opens it to your home network at `http://<the Mac's address>/`, without a login, and without the microphone, which browsers allow only on https (docs/MAC.md, From other devices).
- **Not there:** `./ParleyServer.sh` (it needs bash 4; macOS has 3.2), the Settings page's changes to llama.cpp (its flags are fixed), and ParleyTrainer, which needs an NVIDIA GPU. The Mac copies the voices trained on another machine instead (Voice training, above); they speak there on the Apple GPU.

## MCP server

`services/mcp` lets other tools on this machine use Parley over the Model Context Protocol. It runs with the Kubernetes setup, at `http://127.0.0.1:8772/mcp` or `http://10.43.0.84/mcp` (streamable HTTP), and for other devices at `http://<this machine>:8784/mcp` with `PARLEY_LAN=on`. For example:

    claude mcp add --transport http parley http://127.0.0.1:8772/mcp

| Tool | What it does |
|---|---|
| `chat` | say something to a character and get the reply; starts a chat, or goes on with one by its id |
| `chat_history` | a chat's latest messages |
| `list_characters`, `get_character`, `create_character` | the characters |
| `list_voices`, `speak` | a line as a WAV, in a character's voice or any other |
| `status`, `select_model` | what is running, and switching the chat model |

It can't delete anything or start and stop services. It is a client like any other (docs/PROTOCOL.md), so its chats show up in the studio and expire like the rest. With `PARLEY_TOKEN` set, its clients need that token too (`Authorization: Bearer …`). Web pages are refused.

## Settings

Defaults, then `data/settings.json` (keys are the field names in
`services/brain/parley/config.py`), then `PARLEY_*` environment variables, from `.env` or your shell (Features and .env, above), then what was changed on the studio's Settings page. An on/off setting takes `on`/`off`, `true`/`false`, `yes`/`no` or `1`/`0`; anything else stops the brain with a message. The main ones:

| Variable | Default | |
|---|---|---|
| `PARLEY_PORT` / `PARLEY_BIND` | 8770 / 127.0.0.1 | where the brain listens |
| `PARLEY_TOKEN` | (off) | require `Authorization: Bearer …` or `?token=` on `/ws`, `/api`, `/audio` |
| `PARLEY_DEVICE` | gpu | what is built and run: `gpu` (NVIDIA) or `cpu` (Without a graphics card, above). Counts from the next `./ParleyServer.sh` or `./ParleyCluster.sh` |
| `PARLEY_QUALITY` | auto | how much of the machine Parley uses: `auto`, `low`, `mid` or `high` (Quality, above) |
| `PARLEY_GPU_RESERVE_GB` | 0 | GPU memory to leave to other programs, in GB |
| `PARLEY_LLM_GPU_LAYERS` | auto | the chat model's layers on the GPU: `auto` (as many as fit), `all` or a number |
| `PARLEY_LLM_CTX` | auto | the chat model's context window in tokens; `auto`: the quality level's |
| `PARLEY_ALLOWED_ORIGINS` | | sites whose web pages may use Parley from a browser, such as `https://app.example.com`, separated by commas. Whole addresses, no `*`. Their pages can do what an app can, except change settings, lend out the GPU and use the Voice Studio's API. Without `PARLEY_TOKEN` that goes for anyone who opens such a page where this server can be reached. It covers the brain, so also its `/voice/`; in the cluster nginx still turns such pages away |
| `PARLEY_SETTINGS_HOSTS` | | more host names under which the Settings page works without a token; only names that other machines can't reach (the chart fills it in) |
| `PARLEY_USER` | User | the user's name in prompts |
| `PARLEY_LLM` | openai | `fake` for canned replies |
| `PARLEY_LLM_URL` | http://127.0.0.1:8771/v1 | any OpenAI-compatible endpoint |
| `PARLEY_LLM_MODEL` | the Gemma file | the model loaded at startup: a file in `models/`, with or without `.gguf`. For other endpoints, their model name |
| `PARLEY_MODEL_LOAD_TIMEOUT` | 300 | seconds a model may take to load, and a reply may wait for it |
| `PARLEY_MODELS_DIR` | models (compose: /models) | the GGUF folder as the brain sees it, for the sizes in the model list |
| `PARLEY_LLM_SYSTEM_ROLE` | merge | `merge` or `native` |
| `PARLEY_LLM_TEMPERATURE`, `_TOP_P`, `_MIN_P` | 0.7, 1.0, 0.05 | min_p 0 = not sent |
| `PARLEY_LLM_DRY_MULTIPLIER`, `_DRY_BASE`, `_DRY_ALLOWED_LENGTH` | 0.8, 1.75, 2 | multiplier 0 = not sent |
| `PARLEY_LLM_EXTRA` | | JSON object added to every request, e.g. `{"seed": 1}` |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `MOONSHOT_API_KEY`, `OPENROUTER_API_KEY` | | API keys for hosted models. `PARLEY_<PROVIDER>_API_KEY` works too and wins. A provider lists its models only once it has a key. Keys are never logged or shown |
| `PARLEY_<PROVIDER>_MODELS` (OPENAI, ANTHROPIC, GEMINI, MOONSHOT, OPENROUTER, OLLAMA, CUSTOM) | OpenAI gpt-4.1-mini,gpt-4.1; Anthropic claude-haiku-5-5,claude-sonnet-5-5,claude-opus-5-5; Gemini gemini-2.5-flash,gemini-2.5-pro; Moonshot kimi-k2.6,kimi-k3; the others none | the provider's allowlist, comma-separated: only these can be picked |
| `PARLEY_<PROVIDER>_URL` | the provider's API (Ollama http://127.0.0.1:11434/v1) | base URL (`…/v1`), for a proxy or another region |
| `PARLEY_CUSTOM_URL`, `PARLEY_CUSTOM_API_KEY`, `PARLEY_CUSTOM_MODELS` | | any other OpenAI-compatible endpoint; it follows `PARLEY_LLM_SYSTEM_ROLE` |
| `PARLEY_HOSTED_MAX_TOKENS` | 1024 | token cap of every hosted request (a larger request cap wins); thinking models spend part of it thinking |
| `PARLEY_HOSTED_EXTRA` | | JSON fields added per provider or model, e.g. `{"openai": {"seed": 1}, "anthropic:claude-opus-5-5": {"fallbacks": null}}`; `null` removes a built-in field |
| `PARLEY_LLM_MAX_TOKENS` / `PARLEY_MAX_SENTENCES` | 200 / 3 | reply length (a card can set `extensions.parley.max_sentences`) |
| `PARLEY_CONTEXT_TOKENS` | 0 | what a prompt and its reply must fit in. 0: what the model in use holds (8192 for one that doesn't say, such as a hosted one); a number is capped at that. Prompt budgets: `budget_system` 1500, `budget_lore` 800, `budget_summary` 500, `budget_tail` 600 in settings.json |
| `PARLEY_SUMMARY` | on | the rolling summary of messages that no longer fit the prompt; `off` neither writes nor uses one |
| `PARLEY_SUMMARY_MIN_MESSAGES` | 16 | messages that must have fallen out of the prompt before a summary is written |
| `PARLEY_SUMMARY_IDLE` | 8 | seconds with no turn, speech or event before a summary is written |
| `PARLEY_REPLY_PROFILE` | balanced | quiet / balanced / talkative: 20 / 8 / 3 s between event-driven replies. The default for chats without their own (`profile.set`, scenarios) |
| `PARLEY_VOICE_URL` | http://127.0.0.1:8765 | the voice service, for speech and the studio's Voices page. An empty variable counts as unset: use `PARLEY_TTS=off` for text only |
| `PARLEY_TTS` | on | speech output (Features and .env, above) |
| `PARLEY_HOSTED_MODELS` / `PARLEY_CHARACTER_MODELS` / `PARLEY_AUTO_ACTIONS` / `PARLEY_ATTITUDE` | off / on / on / on | Features and .env, above |
| `PARLEY_DEFAULT_VOICE` | (XTTS's default speaker) | voice for characters without `extensions.parley.voice`, e.g. `clone: narrator.wav` |
| `PARLEY_NARRATOR_VOICE` | (`PARLEY_DEFAULT_VOICE`) | the narrator's voice (event route `narrate`), e.g. `clone: narrator.wav` |
| `PARLEY_VOICE_TIMEOUT` | 30 | seconds for one `/tts` request before that reply goes text only |
| `PARLEY_TTS_IN_FLIGHT` | 2 | `/tts` requests open at once |
| `PARLEY_PLAYBACK_GRACE` | 3 | seconds past a chunk's expected end before a missing playback report stops holding the turn |
| `PARLEY_LINKS` | | other pages of your installation, listed on the studio's Status page: `[{"label": "Logs", "url": "http://…", "note": "…"}]` (`address` instead of `url` for one that isn't a page). On Kubernetes the chart fills it in |
| `PARLEY_KEEP_HOURS` | 4 | hours chats, generated audio and Voice Studio training material are kept; 0 = always (Keeping data, above). It replaces `PARLEY_AUDIO_MAX_AGE`, which is now ignored (the brain notes it at startup) |
| `PARLEY_FAKE_DELAY`, `PARLEY_FAKE_LOAD` | 0.03, 2 | the fake LLM: seconds per token, and seconds to switch models |
| `PARLEY_STT` | whisper | speech input: `whisper`, `fake` (no model, for tests) or `off` |
| `PARLEY_STT_DIR` | stt (compose: /stt) | the folder holding the speech models |
| `PARLEY_STT_MODEL` | small.en | the model: a folder in `stt/` (`./ParleyServer.sh` downloads small.en, large-v3-turbo and distil-large-v3) |
| `PARLEY_STT_THREADS` | 8 | CPU threads for Whisper |
| `PARLEY_STT_BEAM_SIZE` | 5 | beam size for final transcripts (partials always use 1) |
| `PARLEY_STT_LANGUAGE` | (auto) | the language spoken, e.g. `en`; else `mic.start`'s `language`, then the character's voice language, then detection |
| `PARLEY_STT_VAD_THRESHOLD` | 0.5 | Silero speech probability that starts speech (it continues down to 0.15 less) |
| `PARLEY_STT_SILENCE_MS` | 700 | open mic: silence that ends an utterance |
| `PARLEY_STT_PREROLL_MS` | 300 | audio kept from before the speech started |
| `PARLEY_STT_MAX_SECONDS` | 30 | an utterance is cut and transcribed at this length (1–30) |
| `PARLEY_STT_MIN_SPEECH` | 0.3 | seconds of speech below which an utterance is dropped (`too_short`) |
| `PARLEY_STT_NO_SPEECH` | 0.6 | Whisper no-speech probability at or above which it is dropped (`no_speech`) |
| `PARLEY_STT_LOGPROB` | -1.0 | average log probability below which it is dropped (`low_confidence`) |
| `PARLEY_STT_PARTIAL_EVERY` | 1.0 | seconds of speech between partial transcripts; 0 = none |
| `PARLEY_STT_PTT_TIMEOUT` | 2.0 | push-to-talk: seconds without audio that end the utterance |

When an open-mic stream ends, the log says what it heard, for example `[mic] client: open mic ended (mic.stop): 10.4 s of audio, 0% of it zeros, peak -31 dBFS, speech score up to 0.22 (speech starts at 0.50), 0 utterance(s)`:
- mostly zeros: the client muted its microphone (a half-duplex client does this while its character talks);
- a low peak (below about -45 dBFS): the microphone is too quiet or the wrong device;
- a peak that's fine but a low speech score: the VAD didn't hear speech in it;
- utterances that end by `(max)` or `(stop)` in the `[stt]` lines instead of `(silence)`: noise that sounds like speech kept them going. Lower `PARLEY_STT_SILENCE_MS`, raise `PARLEY_STT_VAD_THRESHOLD`, or use headphones.

**The voice service** (read by docker-compose.yml and ParleyServer.sh):

| Variable | Default | What it does |
|---|---|---|
| `PARLEY_VOICE_DIR` | ./voice | the folder with the speech models, voices, recordings and cached lines, as a full path (wherever these docs say `voice/`). It has to exist. The Kubernetes setup and ParleyTrainer use it too. To move it: stop Parley, copy the folder's contents (`rsync -a voice/ <new folder>/`), set it in `.env`, start again |
| `PARLEY_VOICE_BIND` | 127.0.0.1 | the address of the plain-http port 8765 (speech API and Voice Studio) |
| `PARLEY_VOICE_UI_BIND` | 0.0.0.0 | the address of the https Voice Studio on 8766; `127.0.0.1` keeps it to this machine |
| `PARLEY_VOICE_HOSTS` | (this machine's LAN address and host name) | names for the https certificate and the phone link |
| `PARLEY_VOICE_ALLOWED_HOSTS` | | more host names the Voice Studio answers to |
| `ELEVENLABS_API_KEY` | (off) | ElevenLabs voices (`elevenlabs: <name>`) |
| `ELEVENLABS_TTS_MODEL` | eleven_multilingual_v2 | the ElevenLabs model |
| `OPENAI_API_KEY` | (off) | OpenAI voices (`openai: alloy`, …) |
| `OPENAI_TTS_MODEL` | gpt-4o-mini-tts | or `tts-1` / `tts-1-hd` (fewer voices) |
| `GEMINI_API_KEY` | (off) | Gemini voices (`gemini: Kore`, …) |
| `GEMINI_TTS_MODEL` | gemini-2.5-flash-preview-tts | Gemini's speech models are previews and get renamed; set the current id here |
| `PARLEY_HOSTED_VOICES` | off | hosted voices and speech servers (Features and .env, above) |
| `PARLEY_BREEZE` | off | Breeze voices (Voice, above) |
| `PARLEY_VOICE_SPEECH_SERVERS` | | OpenAI-compatible speech servers without a key: `name=url [model=…] [voices=a,b]; …` |
| `PARLEY_VOICE_SHARE_KEY` | | lets another Parley with the same key copy the voices trained here (Voice training, above) |
| `PARLEY_VOICE_FOLLOW` | | copy the trained voices of another Parley's voice service, such as `http://192.168.1.20:8782`, within a minute of their saving |
| `PARLEY_TORCH_INDEX_URL` | (picked from the NVIDIA driver) | the PyTorch build in the voice image. `PARLEY_DEVICE=cpu` always takes the CPU build |

## Features

- **Streaming in sentences.** Replies stream from the LLM, are cut at sentence ends, and go out as `reply.chunk` frames.
  - A leading `[happy]`-style tag becomes the chunk's emotion.
  - Markup and `*actions*` are removed, and so are stage directions: any other `[...]` span ("[gestures to the window]"), and parentheses that open a sentence (also the second or third of a chunk), make up all of it, start with she/he/they/her/his/their, or are one "-ing" word ("(smiling)"). Other parentheses are asides and are spoken. A direction is never spoken or shown, and earlier replies go back into the prompt without their directions, in brackets or parentheses, so the model doesn't learn to write more.
- **Voiced replies.** When an audio client is attached, each chunk is synthesised by the voice service the moment its text is final, and the next chunk is synthesised while the current one plays.
  - Chunks go out in order, each with an `/audio/<id>.wav` URL and its duration.
  - A chunk's emotion can pick its own reference clip for a `clone:` voice (Voice, above).
  - If the voice service is down or busy (a voice is training), the reply carries on as text only.
- **What was heard.** Playback reports from the client end the turn and decide what the user heard. Interrupting stores the reply cut back to that.
- **Interruptions.** A new message, an interrupt or a command cancels the reply in progress; it is never merged into it.
- **No reply loops.** A model can fall into saying one line of the character's again and again. A reply that is one of the character's last six lines again, or the start of one, is held back and written once more with a note asking for new words, so it is never heard. A reply that only begins like one goes out as usual. Copies of a line also stay out of the prompt.
- **Speech input.** The client streams its microphone at its own rate; the brain resamples it, finds the speech (Silero VAD), and transcribes it with Whisper.
  - Open mic (the server ends an utterance after 700 ms of silence) or push-to-talk; partial transcripts about every second while you speak.
  - A guard drops what Whisper hears in silence and noise ("Thank you for watching", "you"), and says why.
  - Barge-in: talking over the character interrupts it, but "mhm" and "yeah" don't.
- **Events from the client.**
  - `state` sets keyed prompt context, such as what's happening in the world;
  - `note` adds a narration line;
  - `react` asks the character to respond;
  - `say` makes the character say a line: word for word (`exact`), or written by the model about a given topic;
  - `narrate` has a narrator describe something, in its own voice: word for word, or one or two sentences from the model.

  `react` events are coalesced and paced by the chat's reply profile (quiet, balanced or talkative; `profile.set` changes it). `say` and `narrate` lines wait for the turn in progress, or cut in when urgent.
- **Attitude.** Characters grow to like or dislike who they talk to, and remember it for the chat. After each reply a short extra request asks the model how this character takes what was just said; from *hostile* to *devoted*, it then shows in every reply.
  - Their personality decides: a firm "Sit down and tell me" wins over someone who likes plain talk and puts off someone shy. Insults and lies cost with everyone.
  - Two fields of the character say it outright: **Wins them over** and **Puts them off**. A third sets how they feel when a chat starts.
  - **How emotional they are** sets how far one remark moves them, how openly they show it and how often the voice carries a feeling: *stoic*, *steady*, *emotional* or *volatile*. Unset, the personality decides.
  - The Chat page shows it above the conversation, with what changed it last; the slider in **Details** sets it. `rollback` and `regenerate` take back what they undo. Clients get `attitude` frames.
- **Scenarios.** A scenario is what a new chat starts from: a setting for the prompt, flags, keyword lore merged with the card's, and a reply profile ("A rainy afternoon at the café"). Clients manage them over the WebSocket (`scenario.*`) or REST, and pick one with `session.start`'s `scenario_id`. Edits reach open chats from their next turn.
  - **Not the same as a card's own `scenario` field.** That one is part of the character: it's in every chat with them, their first message builds on it, and the character popup edits it as **Usual situation**. A scenario belongs to no character, and its setting is added after the card's field.
  - The studio's **Scenarios** page (`#scenarios`) lists them, with buttons to start a chat in, edit or delete each one. Its popup edits every field, saves a copy, or makes a new scenario. Deleting one deletes no chat.
  - **Five examples** come with a new server, each showing something a scenario can do: *An interview* (a setting alone), *Old friends*, *A rainy afternoon*, *First day at work* and *The missing box*. A server that ever had a scenario doesn't get them, so deleted ones stay away.
- **Group chats.** Bind more than one character in `session.start`, and they all speak, each in their own voice (docs/PROTOCOL.md, Group chats).
  - Name one to talk to them; otherwise a short extra request asks the model who should answer. When a reply names another character, that one answers it once before you speak again.
  - Each has their own attitude toward you. Events, actions and `attitude.set` can name a character by its binding `role`. The first binding's character greets, and its chat model is the chat's.
  - In the studio, pick a second character under **With** before you start a chat.
- **Contexts and flags.** Keyed prompt text can be shown only while a flag expression holds. Flags expire by time or by message count.
- **Actions.** A client declares what its character can do ("sit_down", "wave"), each with a description and optional rules: `when` (a flag expression), `once`, `cooldown`, flags to set or clear, and a note for the history.
  - After each reply, one short LLM request picks the action the character does now, if any. With llama.cpp a grammar limits the answer to an available action or `none`. It never delays the reply.
  - The server applies the effects, and every client in the chat gets `action`. `action.run` fires one by hand; the studio has a button for each.
  - `action` carries `at_chunk`: the reply chunk whose words best match the action, so the client can start it as that chunk plays.
- **Rolling summary.** When old messages no longer fit the prompt, the LLM folds them into the chat's summary in the background, only while nothing else runs. The prompt shows it above the recent history.
- **A cache-friendly prompt.** The stable parts come first and the volatile tail comes last, so llama.cpp reuses its cache from turn to turn.
- **Characters.** Character Card V1/V2/V3 import from JSON or PNG, and export as a JSON card file that this server and other card tools import (its voice and chat model settings travel along in `extensions.parley`; a card's picture isn't kept). Each character has its own voice settings in `extensions.parley`. A safe-for-work default character, Wren, who runs a small plant shop, is added when there are none.
  - The studio's **Characters** page (`#characters`) lists them all, with buttons to chat with, edit, export or delete each one, and to make or import one. Its popup edits every card field, the voice and the chat model, saves a copy, or makes a new character. **New character** opens with starter text to change: a friendly, safe-for-work character (a photographer, a first visit to her studio), example lines using the default emotion tags, and a System prompt and Post-history instructions that start with `{{original}}`, so the server's own rules stay in. Its voice is the XTTS-v2 speaker Claribel Dervla when the voice list has it. The starter text lives in the page (`services/brain/web/index.html`, `STARTER`); a client making characters through the protocol sends its own.
  - **Delete** asks first, in a popup that says how many chats go with the character.
  - Clients can read, edit, create and copy characters over the WebSocket (`character.get`, `character.update`, `character.create`). Every client sees each change, and open chats use it from their next turn.
- **Models.** Every `.gguf` in `models/` can be picked at runtime, for the whole server (The model, above).
- **One-off speech.** `tts` speaks any line in a character's exact voice, outside the chat: for idle lines, reactions or previews. It gets the same text cleanup as replies.
- **Chat history.** Joining a chat sends its latest messages as display text; older ones page in with `chat.history`.
- **The studio page** for testing everything without a client.

**REST API:**
- `GET/POST /api/characters`: a JSON body, a PNG body or multipart `file`.
- `GET/DELETE /api/characters/{id}`: deleting also deletes that character's chats.
- `GET /api/library`, `POST /api/library/{id}`: the default characters to add from, and adding one.
- `GET /api/characters/{id}/export`: the card as a file (Character Card JSON), as `POST /api/characters` takes it back.
- `PATCH /api/characters/{id}`: `{"parley": {"voice": "clone: narrator.wav", "fx": null}}`. A null removes a key.
- `GET /api/voices`: the voice service's voices and effects.
- `GET /api/chats?character=`, `GET /api/chats/{id}/messages`.
- `GET /api/chats/{id}/prompt`: the prompt the next reply would get, with the chat's summary, reply profile, scenario, flags, contexts and actions.
- `GET/POST /api/scenarios`, `GET/PATCH/DELETE /api/scenarios/{id}`: scenarios, as JSON fields (docs/PROTOCOL.md, Scenarios). Deleting one leaves its chats without one.
- `GET /api/chats/{id}/summary`: the chat's rolling summary (`summary`, and `upto_id`, the last message it covers), read only.
- `GET /api/models`: the models and the current one (as the `models` frame). `POST /api/models/select` with `{"model": "<id>"}` switches it.
- `GET /api/info`: the version, the current model and its status, whether the LLM and voice are reachable, the speech input's state, the `links` of `PARLEY_LINKS`, and `hosted`: each hosted-model provider as `{provider, label, key: true|false|null, key_env, url, allowlist, models, models_env}` (never a key).
- `GET /api/gpu`, `POST /api/gpu/hold` with `{"by": "<who>", "reason": "<shown to users>", "ttl": <seconds>}`, `POST /api/gpu/release`: lend the GPU to another job. A hold unloads the LLM and keeps it unloaded until it is released or its lease (default 600 s, 30–3600) runs out; send the hold again to renew it. While held, replies end at once with `model_unavailable` and the reason, and models can't be switched. ParleyTrainer uses this (Voice training); docs/ARCHITECTURE.md, Lending the GPU, has the details.
- `GET /api/settings`: every setting with its value, its source and who uses it; a key's value is never in it. `POST /api/settings` with `{"set": {"PARLEY_MAX_SENTENCES": "4"}, "unset": ["PARLEY_USER"]}` changes them over `.env` (an empty value is the built-in default) and answers `{"applies": [...]}`, who starts again for it. All or nothing: one bad value and nothing is stored. Only from this machine or with the token (HTTP 403 `local_only`), and not during a GPU hold (409 `gpu_held`).
- `GET /audio/{id}.wav`: a chunk's WAV, with Range support. Files are deleted after `PARLEY_KEEP_HOURS`.
- `/voice/<path>` (GET, HEAD, POST, PUT, DELETE): the voice service, passed on as it is (`/voice/` is the Voice Studio page, `/voice/tts`, `/voice/vc`, `/voice/api/studio/...`; voice service, README section Voice). Bodies go through whole, up to 512 MB, and need a Content-Length. A `token` in the query stays with the brain; Origin, cookies and Authorization are not passed on. `PARLEY_VOICE_URL` empty answers 404 `no_voice`, a voice service that doesn't answer 502 `voice_unreachable`.

**Voices.**
- A character's voice is a voice service name in `extensions.parley.voice`, such as `clone: <file>.wav` or `trained: <name>`, with optional `fx`, `rate`, `pitch`, `volume` and `language`.
- Set it in the studio, or with the PATCH above.
- Characters without one use `PARLEY_DEFAULT_VOICE`, or else XTTS's default speaker.
- The narrator uses `PARLEY_NARRATOR_VOICE`, or else the same default.

**Timing.** `reply.end` carries `timing`: `first_text`, `first_audio`, `first_chunk` and `total`. `tools/e2e_turns.py` runs a scripted conversation and prints them; with `--audio` it acts as an audio client and reports the time to first audio:

    docker run --rm --network host -v "$PWD/tools:/tools:ro" parley-brain \
        python /tools/e2e_turns.py --audio ws://127.0.0.1:8770/ws

Measured on an RTX 4070 Ti SUPER, with the 12B model fully on the GPU and XTTS-v2: first audio in 0.8–1.0 s with XTTS's default speaker, and 0.9–1.6 s with a cloned voice.

## Status

| Phase | State |
|---|---|
| P0: protocol, LLM streaming, turns, events, contexts and flags, storage, studio | done |
| P1: voiced replies, playback-driven turns, heard text, voices per character | done |
| P2: speech input (VAD + Whisper), push-to-talk, barge-in | done |
| P3: actions chosen by a constrained LLM pass, speech-synced actions (`at_chunk`), emotion voice clips, rolling summary, keyword lore | done |
| P4: event templates for richer client events | planned |
| P5: scenarios (setting, flags, lore, reply profile), reply profile per chat, `say` and `narrate` events with a narrator voice, group chats | done |
| Hosted chat models and voices, a chat model per character, feature switches in `.env`, content kept for 4 hours | done |
| On Kubernetes, with an MCP server; the pages open to the local network with `PARLEY_LAN` | done |
| One studio for everything, the Voice Studio included; a memory check before a training; the user guide | done |
| Later: suggestions, vision, durable memory, scenario rules, idle chatter | planned |

## Layout

    ParleyServer.sh         launcher: checks Docker, creates the data folders, builds, fetches the speech model, starts, prints URLs
    docker-compose.yml      brain + llm (llama.cpp) + voice; host network
    docker-compose.devices.yml  their GPU and CPU builds (PARLEY_DEVICE)
    ParleyCluster.sh        the same on k3s: builds the images, hands them to k3s, installs charts/parley
    charts/parley/          the Helm chart: the services, nginx, the management page (Headlamp)
    example.env             the settings template: feature switches, provider keys, this machine's values
    .env                    this machine's copy of it (git-ignored; the launcher makes it on the first run)
    docs/                   PROTOCOL.md (for client authors), ARCHITECTURE.md, MAC.md (Parley on an Apple silicon Mac)
    guide/                  the user guide (VitePress; guide/README.md)
    services/brain/         Dockerfile, requirements.txt, web/index.html (studio), parley/ (the brain)
    services/voice/         Dockerfile, server/ (the voice service and the Voice Studio page), tests/
    services/mcp/           the MCP server for other tools: Dockerfile, server.py, tests/
    tests/                  the brain's unittest suite
    tools/e2e_turns.py      scripted conversation with timings
    tools/voice_character.py  writes a character for a voice (Voice)

## Published images

`.github/workflows/images.yml` builds the images on GitHub, runs each one's tests in it and pushes the ones that pass to GitHub's registry, as `ghcr.io/parareal-systems/parley-brain`, `parley-voice` and `parley-mcp`. A fork's go to its own account's name, in lower case.

| Tag | What it is |
|---|---|
| `latest` | the newest release. There is none yet: use `edge` |
| `1.2.3`, `1.2`, `1` | a release, made by pushing the git tag `v1.2.3`; the shorter ones move on to newer releases. There is no `0`, and `v1.2.3-rc.1` only makes `1.2.3-rc.1` |
| `edge` | the newest commit on `main` that changed a service or its tests |
| `sha-<commit>` | that commit on `main` |

- **`parley-voice` is for NVIDIA cards.** The build without a graphics card has the same tags with `-cpu` at the end (`latest-cpu`, `1.2.3-cpu`, `edge-cpu`).
- **For x86-64 only,** and for drivers with CUDA 13. `./ParleyServer.sh` builds another version for older drivers.
- **On Kubernetes,** `./ParleyCluster.sh --published` takes them (`edge`) instead of building; `--published=1.2.3` takes a release. Without the option it builds from this folder again.
- **`./ParleyServer.sh` builds its own.** To run a published one with `docker compose up -d --no-build`, give it the local name first, for example `docker tag ghcr.io/parareal-systems/parley-brain:edge parley-brain`.
- **No model is in them.** Their licenses are under Voice, above.

## Tests

    docker build -t parley-brain services/brain
    docker run --rm --network none -v "$PWD/tests:/app/tests:ro" parley-brain \
        python -m unittest discover -s tests -v

- **End-to-end tests** start the brain with the fake LLM on a free loopback port and drive it over a WebSocket.
- **Action, summary, forced-line and scenario tests** drive the turn engine directly with the fake LLM, whose answers to the decision pass, the summary request and the `say`/`narrate` instructions are deterministic (`parley/fakellm.py`). They run on the host too.
- **Speech tests** add a fake voice service (small silent WAVs, with configurable delays and failures).
- **The voice service's tests** (`services/voice/tests`) include fake ElevenLabs, OpenAI, Gemini and speech servers on loopback; nothing reaches a real provider.
- **Model tests** add a fake llama.cpp router (list, load, unload, progress events, failures).
- **Speech-input tests** use the fake backend with synthetic audio: endpointing, push-to-talk, the guard, barge-in, the resampler, protocol errors.
- **The real-model tests** run Silero and Whisper and are skipped without a model. Mount one, and optionally a WAV of someone saying something:

      docker run --rm --network none -v "$PWD/tests:/app/tests:ro" -v "$PWD/stt:/stt:ro" \
          -v "$PWD/speech.wav:/speech.wav:ro" -e PARLEY_TEST_SPEECH_WAV=/speech.wav parley-brain \
          python -m unittest discover -s tests -p test_mic_protocol.py -k RealWhisper -v

- **The voice service** has its own tests, which need its image (numpy, Coqui TTS):

      docker compose build voice
      docker run --rm --network none -v "$PWD/services/voice/tests:/tests:ro" --entrypoint python \
          parley-voice -m unittest discover -s /tests

- **The MCP server's tests** run against a real brain with the fake LLM and a stand-in voice service:

      docker build -t parley-mcp services/mcp
      docker run --rm --network none -v "$PWD/services/mcp/tests:/app/tests:ro" \
          -v "$PWD/services/brain:/brain:ro" parley-mcp python -m unittest discover -s tests

- **Checks against a running brain** (in `tools/`; each file's header has the command). They connect like a client, and all but the last start a new chat:
  - `e2e_turns.py` times replies, with `--audio` like an app with a speaker;
  - `mic_ptt.py` synthesises a sentence, sends it back as push-to-talk audio and times the reply;
  - `open_mic.py` streams a WAV as an open mic, with optional noise, and prints what the speech input did. Point it at a throwaway brain;
  - `switch_model.py` times a model switch, which affects everyone on that brain.
- **On the host,** `python3 -m unittest discover -s tests` also runs. The chunker, prompt, store, card, state and endpointing modules need only the standard library; the tests that need aiohttp or numpy are skipped there.

## License

Parley's own code is under the [MIT License](LICENSE). What it uses is not all that free:
- **XTTS-v2 and Breeze 2** allow non-commercial use only (Licenses, under Voice).
- **The recordings in `services/voice/server/samples`** are under CC BY 4.0: pass their credits on with them.
- **Chat models** have licenses of their own.
