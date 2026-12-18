# Parley architecture

Parley is a self-hosted conversational character server. A client connects over a WebSocket and gets four things:
- a character that answers in short, streamed sentences from a local LLM;
- the audio for each sentence;
- a turn engine that handles interruptions, events from the client, and what the user actually heard;
- speech input: the client streams its microphone, and the brain transcribes it with Whisper on the CPU.

The client can be a game, a 3D app, a kiosk or a web page. The wire format is in [PROTOCOL.md](PROTOCOL.md).

```
 client(s) ──WebSocket /ws──►  brain (Python, aiohttp, :8770)  ──OpenAI API──►  llm (llama.cpp, :8771)
  mic PCM ─────(binary)─────►   │  turns · prompt · chunker      ──GET /tts───►  voice (Coqui TTS, :8765)
     ▲                          │  listen: VAD + Whisper (CPU, stt/)
     └──── GET /audio/<id>.wav ─┘  store (SQLite) · studio page
```

## Services

| Service | What it is | Port |
|---|---|---|
| `brain` | This repo's Python service: protocol, turns, prompt, storage, speech input, the studio page (Chat, Characters, Scenarios, Voices, Speech tools, Status, Settings, API), and the voice service passed on at `/voice/` | 8770 |
| `llm` | llama.cpp (`server-cuda`, or `server` with `PARLEY_DEVICE=cpu`) in router mode: every GGUF in `models/`, one loaded at a time, OpenAI-compatible API | 8771 |
| `voice` | `services/voice`: the speech API and Voice Studio, on [Coqui TTS](https://github.com/idiap/coqui-ai-TTS) (XTTS-v2 by default) | 8765 (API and studio), 8766 (https studio, for phones on the LAN) |
| `mcp` | `services/mcp`: an MCP server for other tools, itself a client of the brain (`/ws` and REST) on the official Python SDK. Part of the Kubernetes setup | 8772 |

- **The LLM can live elsewhere.** The brain only needs an OpenAI-compatible streaming endpoint: llama.cpp, Ollama, KoboldCpp, LM Studio or a remote service. Switching models needs a llama.cpp router; any other endpoint serves its one model.
- **Voice is optional.** With no voice server, replies are text only.
- **Voice training is a project of its own,** ParleyTrainer, which shares the voice folder (Training voices, below). Nothing here starts it or knows where it runs.
- **Everything binds to 127.0.0.1 by default.**
- **Feature switches.** `.env` (made from `example.env`) holds on/off switches. docker compose passes them on: the brain's as `PARLEY_*` settings (`config.FEATURES`; `config.features()` is what `welcome.features` and `/api/info` report), the voice service's as `HOSTED_VOICES`. `ParleyServer.sh` reads `.env` as text for its own (`PARLEY_VOICE_SERVICE`, and the voice folder, `PARLEY_VOICE_DIR`, which compose and the chart mount in place of `voice/`). Where each switch acts: `providers.Hosted` lists nothing with `hosted_models` off; `ChatRuntime.own_model()` ignores a card's model with `character_models` off; `Hub.speaks` is false with `tts` off (the voice lists and `/voice/` keep using `voice_url`); `_decide_after` returns at once with `auto_actions` off; `hosted.Hosted.from_env` returns no providers with `HOSTED_VOICES` off.
- **Keeping data.** `PARLEY_KEEP_HOURS` (settings `keep_hours`; the voice service gets it as `KEEP_HOURS`) bounds how long content lives; 0 turns every sweep off. The brain's `Parley.sweep` runs at startup and every 10 minutes (`SWEEP_EVERY`): `sweep_audio` (`AudioStore.cleanup` by file age) and `sweep_chats` (`Store.stale_chats` by `chats.updated`, minus the ids in `hub.runtimes`, i.e. open chats; then `Store.delete_chats`, which cascades and truncates the WAL, and `broadcast_lists`). The voice service's `sweep_forever` thread does the same for `engines.sweep_cache` (`cache/*.wav` by age; `cache/voices/` is speaker data and stays) and `Studio.expire_training`: under the studio lock, a voice whose project files (`Studio.ACTIVITY`) are all older than the keep time, and that is not queued, claimed or importing, gets `_clear_material` (what Delete recordings does: segments, imports, the imported lines' script text, the metadata csvs). Outputs are never touched: `voices/<name>.wav`, `model/`, `trial/`. `config.RETIRED` lets an older `settings.json` with `audio_max_age` load; the startup log notes it.
- **Settings changed in the studio** (`overrides.py`; the Settings page; `GET`/`POST /api/settings`) are a layer over `.env`.
  - **The catalogue** `overrides.SETTINGS` holds each setting's name, kind, limits, label and who reads it. The page, the checks and the files all come from it. Settings left out are in `NOT_HERE` with the reason; tests compare both with `config.Settings`, `example.env` and the compose file.
  - **Files, in `data/overrides/`:** `overrides.json` (all of them, the brain's), `<service>/overrides.env` for voice, llm and mcp, and `setup.env` for the start scripts and the chart. Each service's folder is mounted read-only at `/overrides` and holds only that service's settings under its own variable names, so llama.cpp never sees a key. Writes are atomic (a rename), which is why folders are mounted and not files.
  - **Applying:** every service restarts its own process when its file changes: the brain with `execv` after answering, the Python services with `execve` and the environment they were started with (`services/voice/server/overrides.py`; `services/mcp` has a copy), llama.cpp through `llm.sh`, which stays its parent. The container stays up, so there is no restart back-off and no need for rights over Docker or the cluster. The voice service waits until no line, import or GPU hold is in progress.
  - **A stored change that stopped being valid** is left out at startup with the reason (`Settings.app_problem`, shown on the page), because a brain that doesn't start couldn't be repaired there.
  - **Access** (`server.settings_refusal`): with `PARLEY_TOKEN`, whoever has it; without, a loopback peer under a loopback name with no proxy header, or a Host in `PARLEY_SETTINGS_HOSTS`. The chart puts the cluster addresses there. nginx sets Host from the address and port that were opened, so a device on the network address can't claim another one.
- **GPU or CPU** (`PARLEY_DEVICE`). `docker-compose.devices.yml` holds both versions of `voice` and `llm` (image, PyTorch build, GPU reservation), and docker-compose.yml picks one through `extends`. The chart's `parley.device` does the same for the runtime class and the NVIDIA variables. `llm.sh` gets it as `DEVICE`, so a card that isn't found is never mistaken for a CPU setup. The voice service needs no switch: a CPU PyTorch finds no CUDA. On a Mac it is told `--device mps` (On a Mac, below).
- **Quality levels** (`PARLEY_QUALITY`). The voice service (`machine.py`) and llama.cpp's start script (`charts/parley/files/llm.sh`, used by compose too) each read the GPU and the RAM and pick the same level; `tests/test_quality.py` compares them.
  - **The chat model:** the level sets the context and how much memory to leave for speech; `--fit on --fit-target` then places the layers, at every load, by the memory that is free at that moment.
  - **Speech models** (`Engines._get`): at most `loaded` are kept and `on_card` of them on the GPU. The others are parked in RAM (`.to("cpu")`), least recently used first; with under 6 GB of RAM available they are dropped instead. At `low` nothing is ever parked.
  - **Freed memory goes back to the system** with `malloc_trim` after every load, drop and move. Without it the process kept 8 GB after six voice changes.
- **One address for people.** The studio at :8770 shows the Voice Studio inside it and calls the voice API through `/voice/` (`server.voice_proxy`), under the brain's checks. The voice page uses relative paths for that, and sends a `?token=` from its own address along. The studio opens it with `?embed=1`, so it calls itself Voices and links to itself on its own. Programs still call the voice service directly on :8765.

### On Kubernetes

`charts/parley` runs the services as pods on a single-node k3s, from the same host folders. What differs from docker compose:

- **The chart holds all of the configuration,** and nothing is set up on the machine itself. `./ParleyCluster.sh` builds the images (Helm can't) and passes four things: the text of `.env` (`--set-file env=.env`), the folder, its owner and the image tags. What the studio's Settings page changed about how the pods are made comes the same way (`--set-file overrides=data/overrides/setup.env`). The templates read `.env` (`parley.env` in `_helpers.tpl`; `parley.setup` is the same with those changes on top, and never goes into the Secret), look up the node's address and name for the phone certificate, and make the https certificate once (`tls.yaml`).
- **The way in is nginx,** on one fixed ClusterIP per site (`addresses` in `values.yaml`, `$sites` in `templates/nginx.yaml`), all on port 80. A ClusterIP is reachable from the node itself and from pods, not from the network, and it needs no DNS or `/etc/hosts`. One address per site rather than paths, because the pages use absolute paths; not `*.localhost`, because the port 80 of 127.0.0.1 may belong to the cluster's own ingress controller. The sites answer on https too. Links between them start with `//`, so they keep whichever one you came in on. Traffic that this machine only forwards (a Docker container, another device with a route here) is refused by nginx's network policy.
- **The network address** (`PARLEY_LAN`, off by default; `lan` in `values.yaml`, `parley.lan` in `_helpers.tpl`) is the same nginx on hostPorts, one per page, bound to the node's IPv4 address only, so nothing opens on IPv6 (which has no NAT in front of it). The network policy `lan` lets in the node's /24.
  - The port is part of the name there: `$site` in `files/nginx.conf` is what the services see as Host and what `$foreign` compares with the page's Origin.
  - The links in `/api/info` (`PARLEY_LINKS`) lead to the ClusterIPs, so nginx rewrites them (`sub_filter`) on the way out, in that one answer only.
  - The management page is never served there, since nginx would add its token for anyone.
- **The services listen on 0.0.0.0 inside their pods,** and `templates/networkpolicy.yaml` lists who reaches whom; everything else in the cluster is refused. k3s enforces network policies by itself.
- **The GPU** comes through the runtime class `nvidia`, without a device plugin, so `llm` and `voice` share it as before.
- **Resource requests** (`resources` in `values.yaml`) are there for priority, not as limits: without any, these pods would get the smallest CPU share and be killed first when memory runs out.
- **The studio is the way in** (`home` in `addresses`, the same page as `studio`; there was a separate menu until 2026-12-13). Its Status page lists the other pages from the brain's `PARLEY_LINKS`, which the chart fills in (`parley.links` in `_helpers.tpl`): logs, start and stop, the MCP server, the network address. While the brain is stopped, nginx answers with a page that links to the management page.
- **The management page** is Headlamp, whose pod has no rights. nginx adds the token of the `manage` service account to requests for it, and refuses requests that another site's page sent. Its role covers this namespace only: read, logs, scale, delete a pod (which restarts it). No Secrets, no shell in the pods, and no changes to a Deployment, since whoever can change one can mount the host's disk.
- **The images** go through a registry on 127.0.0.1:5077 (`templates/registry.yaml`), since k3s doesn't see Docker's. Tags are image ids, so a rebuilt image restarts its pod.

### On a Mac

docs/MAC.md has the setup. Docker on a Mac gives its VM no GPU, so llama.cpp and the voice service run on macOS itself and only the brain is a container, in Colima's VM. What differs:

- **The brain reaches them at `host.lima.internal`** (`PARLEY_LLM_URL`, `PARLEY_VOICE_URL`), which Lima maps to the Mac's 127.0.0.1. The voice service's Host check lets in IP addresses only, so that name goes in its `ALLOWED_HOSTS`. Lima passes the VM's own ports on to the Mac's 127.0.0.1.
- **The voice service runs from the repo,** in a Python environment of its own. `VOICES_DIR`, `CACHE_DIR` and `CERTS_DIR` point it at the voice folder, which a container has next to the script.
- **`--device mps`** (`DEVICE`) puts the speech models on the Apple GPU; `auto` never picks it, because only XTTS has been tried there. The memory is one for the processor and the GPU, so every loaded model counts as on the card and none is parked (`Engines.on_card`), and `_free` empties MPS's cache.
- **`machine.py` asks macOS** for the memory (`sysconf` for the total, `vm_stat`'s free, inactive, speculative and purgeable pages for what is available), since there is no `/proc/meminfo`. There is no `nvidia-smi` either, so `auto` quality sees no GPU.
- **Breeze uses audio.cpp's Metal backend** on macOS, whatever device PyTorch uses (`Breeze.backend`, the worker's third argument), and its start check counts the memory macOS can give. Metal's own limit for the GPU (about 10.7 GB of 16) is what stops it beside a 12B model, and nothing checks that beforehand.
- **LaunchDaemons start the three at boot,** as the account that owns the files, with nobody logged in; the brain container comes back by its restart policy.

## Brain modules

| Module | Responsibility |
|---|---|
| `server.py` | aiohttp app: WebSocket sessions, REST, `/audio`, browser guards |
| `turns.py` | Per-chat runtime: turn engine, event scheduler, forced lines (`say`, `narrate`), the chat's reply profile, speech pipeline, playback tracking |
| `prompt.py` | Prompt assembly with a cache-stable layout; the one-turn instructions for `say` and `narrate` |
| `actions.py` | Declared actions: validation, eligibility, the decision pass's request, grammar and answer; the speech timing (`speech_chunk`) |
| `scenarios.py` | Scenarios: field validation and limits, stored data read back, the lore as a `character_book` |
| `attitude.py` | How the character feels about the user: the check, the score, the prompt line |
| `group.py` | Group chats: the request that picks who answers a line that names nobody, its grammar and answer |
| `temperament.py` | How emotional a character is: swing, prompt text, emotion tags |
| `summary.py` | The rolling summary: what to fold in, the request, the background writer |
| `chunker.py` | Sentence chunker: emotion tags, markup removal |
| `llm.py`, `sse.py`, `fakellm.py` | Streaming OpenAI-compatible client and llama.cpp router calls; a fake backend (replies and model switching) for tests |
| `models.py` | The server-wide model: discovery, selection, loading state, the `models` broadcasts, replies waiting for a load, lending the GPU |
| `speech.py`, `voice.py` | WAV headers, audio files, the playback timeline; the voice service client |
| `chatstate.py` | Contexts, flags and flag expressions |
| `store.py`, `cards.py`, `seed.py` | SQLite storage; Character Card V1/V2/V3 import, JSON export and field editing; what a new server starts with (the default character, the example scenarios) |
| `library.py`, `library.json` | The character library: default characters to add from, one for each voice that comes with the server |
| `listen.py` | Speech input: endpointing (`Stream`), the hallucination guard (`judge`), barge-in, a connection's microphone (`Ears`), the fake backend |
| `resample.py`, `whisper.py`, `sttmodel.py` | The streaming polyphase resampler; Silero VAD and faster-whisper; the speech models (pinned, checked, downloaded) |
| `config.py` | Settings: defaults, then `data/settings.json`, then `PARLEY_*` variables, then the studio's changes; the feature switches |
| `overrides.py` | The studio's changes: the catalogue of settings, checking, storing, and what each service gets |

## Data model

- **The database** is `<data>/parley.sqlite` (WAL mode). `store.Store.open` makes it when missing (the schema, then `seed.seed_if_empty` adds Wren), adds newer tables and columns to an older one, and runs `PRAGMA quick_check` on every start. A file SQLite calls damaged or not a database (`store.damaged`; not OperationalError, so a locked or unreadable file is an error) is renamed to `parley.sqlite.broken-<time>` with its `-wal` and `-shm` files while the failed connection is still open (closing it deletes those files by name), and a new database is started; the brain's log says so with a WARNING line.
- **Character:**
  - Character Card V2/V3 fields: name, description, personality, scenario, first_mes, mes_example, system_prompt, post_history_instructions, alternate_greetings, character_book, tags, creator_notes.
  - Parley's own settings go in `extensions.parley`: `voice`, `fx`, `rate`, `pitch`, `volume`, `language` and `max_sentences`.
  - Import from JSON, or from PNG (`chara` / `ccv3` text chunks).
- **Chat:** kept until nobody has used it for `keep_hours` and it is closed (Keeping data, in Services). A character (the main one), its bindings (role → character, plus the client's name for whatever voices the role; every character they name speaks, Group chats in Turns and events), a title, its scenario (or none), its reply profile (`""` = the server's default) and its rolling summary (the text, and the id of the last message it covers).
- **Scenario:** a name, and as JSON a setting, flags, lore entries (`{keys, text}`) and a reply profile. A chat refers to it by id; deleting it sets the chat's `scenario_id` to null. The prompt reads it from the store on every turn, so edits apply from the next one; its flags and profile are copied into a chat only when the chat is created.
  - **The examples** (`seed.SCENARIOS`) are added at startup while the table has never had a row, which SQLite's own `AUTOINCREMENT` count tells (`store.had_scenarios`), so deleting them is final. They come on top of the card's own scenario and greeting, so they say why the user is there and never where that is.
  - **A fact works, an instruction inside a fact doesn't** (Gemma 4 12B, 9 tries each, 2026-12-13): "whoever is new brings the cake. So tomorrow it is {{user}}'s turn." came up in 6 answers about lunch, "{{user}} doesn't know that yet, so {{char}} says it now" in none (a cake was mentioned twice, but never as the user's turn). A setting does take direction: with "it matters more to {{char}} today than any work", 8 of 9 named the missing box as their worry.
- **Message:** `role` (user, char, narration, event, note or system), `sender`, `text`, and `heard_text`, the part the user actually heard. The narrator's lines are `narration` with sender `Narrator`, and get `heard_text` like the character's.
- **Flags:** namespaced names, stored per chat. They can be exclusive within a namespace, and can expire after a time or a number of messages, which covers cooldowns without a script engine.
- **Contexts:** key → {text, `when` (a flag expression), position (`tail` or `system`), ttl}. They are held in memory, per chat.
  - Namespace the keys by source (for example `scene`, `world`, `client.<name>`), so independent sources never overwrite each other.
- **Actions:** what each connection declared, held in memory with that connection. How often and when each action last fired in a chat is stored (`actions_fired`), for `once` and `cooldown`.
- **Schema changes** only add tables (`CREATE TABLE IF NOT EXISTS`) and columns, so an older database gains them at the next start. A new column goes in `store.COLUMNS` as well as in the `CREATE TABLE`; `Store._migrate` adds those a table lacks (`ALTER TABLE ... ADD COLUMN`, so each needs a default). `user_version` says which schema it has: 2 since actions and summaries, 3 since the chat's reply profile.

## Prompt layout

The layout keeps the prompt prefix stable, so llama.cpp's prompt cache can reuse everything above the first change:

1. **Static system block:** the frame, style rules, the emotion-tag vocabulary and output rules.
2. **Character, user persona, scenario and example dialogue.** The scenario section is the card's own `scenario` field, then the chat's scenario setting.
3. **Lore, then the rolling summary** (Rolling summary, below). Both change rarely. Lore is the card's `character_book` entries, then the chat's scenario's, each picked by keywords in the last messages and kept in a stable order.
4. **Recent history,** from the first message after the summary, up to the budget. The narrator's lines are on the user's side, as `(Narrator: …)`. A line of the character's that repeats one of its last 6 is left out, and the first copy stays (Repeats, in Turns and events).
5. **Volatile tail,** right before the reply:
   - the time, floored to 15 minutes;
   - active contexts;
   - coalesced events not yet in history;
   - this turn's own instruction, if any (`continue`, a `say` line's topic, or new words after a repeat);
   - post-history instructions, or for a narration the narrator's instruction in their place.

   One-turn instructions live only in the tail and are never stored, so the next prompt's prefix is unchanged.

**A group chat has one prompt whoever speaks** (`PromptBuilder.build`'s `cast`). The system block holds every card under `prompt.GROUP_FRAME` (each card's own system prompt, and every usual situation but the main character's, left out), and the history labels every character's line with its name ("Ada: …"). Only the tail depends on the speaker: that character's tagging rule and tags, the attitude line for the main character, and their closing instruction ("Reply as Ada…"). So llama.cpp keeps its cache when the speaker changes. Above the tail `{{char}}` is the main character; each card's own fields and lore entries use their own name. The system budget is per card, up to half of what the prompt may take.

**The frame asks for few emotion tags** (`prompt.DEFAULT_FRAME`), because Breeze voices act on them and speak `[laughing]` as a real laugh. Before, Gemma 4 12B tagged every reply and often stuck to one mood. With thinking off (one run per prompt, 87 replies, 2026-12-13), tagged replies went from 100 % to 48 %, and replies with the same mood as the one before from 13 % to 6 %; laughs stayed at about 20 %. The owner preferred the new frame in 3 of 3 blind listening tests. The rule about laughing is left out for a card whose `emotions` don't include it.

Budgets for an 8k context:

| Part | Budget |
|---|---|
| System and card | 1500 tokens |
| Lore | 800 |
| Summary | 500 |
| Tail | 600 |
| Reply | 200 tokens and 3 sentences |
| Margin | a tenth of the context (`prompt.MARGIN`): token counts are estimates, 5–10 % low on short lines |
| History | everything left |

The context is the one of the model in use (`Settings.context_for`): the router lists each model's `--ctx-size` in `status.args`, `llm.list_models` reads it and `ModelManager.context_of` gives it. Models that don't say, such as hosted ones, count as 8192. `PARLEY_CONTEXT_TOKENS` sets a smaller one; it can't go over the model's, because llama.cpp refuses a request over its context.

When old lines no longer fit, they leave in steps of an eighth of the context (`prompt.DROP_STEP`), counted from the oldest line. The prompt's start then stays the same for many turns, and the model keeps its cache between them.

The prompt the next reply would get is visible at `GET /api/chats/{id}/prompt`.

Some chat templates (for example Mistral's) have no system role. With `PARLEY_LLM_SYSTEM_ROLE=merge`, the default, the system text opens the first user turn. Use `native` for templates that support a system message.

## Turns and events

- **One turn at a time per chat.** User input during generation cancels it and starts a new turn; it's never merged into the pending reply. Input during speech interrupts the speech, and the message is cut back to `heard_text`.
- **Missing reports never stall a chat.** If a playback report doesn't arrive, the server waits for the chunk's expected end plus 3 s and carries on.
- **Event routes:**
  - `state` upserts a keyed context;
  - `note` adds a narration line;
  - `react` adds a line and asks for a reply;
  - `say` and `narrate` force a line (below);
  - `drop` is ignored.
- **The scheduler:**
  - `react` events within 1.5 s are coalesced;
  - while the character speaks they're held, and at most one held turn is kept, with older events folded into it;
  - the chat's reply profile sets the minimum gap between event-driven replies: quiet 20 s, balanced 8 s, talkative 3 s (`Settings.gap_for`; `PARLEY_REACT_GAP` overrides it). The profile is a column of the chat; `profile.set` changes it and reschedules an event already waiting.
- **Forced lines** (`ChatRuntime.force`): a `say` or `narrate` event becomes a turn of kind `say` or `narration`.
  - An exact line goes through the same path as the greeting: stored, chunked and voiced, with no LLM request. Otherwise the turn builds its prompt with a one-turn instruction (`prompt.say_instruction`, or `prompt.narrate_instruction` as the closing line) and streams as usual.
  - An urgent line cancels the turn in progress and starts at once. Any other waits in `ChatRuntime.forced` (one at most; a newer one replaces it) and starts when the turn ends, before held `react` events and without their gap. `interrupt` and closing the chat drop it.
  - A narration speaks as `Narrator` (`reply.start` role `narrator`), stores role `narration`, stops after 2 sentences (or at a line that starts with the character's or the user's name), uses `narrator_voice` in the character's language (`ChatRuntime.voice_settings`), and gets no decision pass.
- **Group chats** (more than one character in the bindings; `ChatRuntime.cast`, the main character first):
  - who answers a user's line: the character it names first (whole name, or its first word unless that is a word like "The" or "Captain", `turns.NOT_A_NAME`). A line of 3 words or fewer goes to whoever spoke last (`group.is_short`). Else the pick (`group.py`, `ChatRuntime._pick`): one short request on the turn's path, once the model is ready, with who is there (a line of each description, whoever spoke last first), the last 6 lines, who spoke last and the new line, a grammar of the names, temperature 0 and no DRY. Without a usable answer in 6 s, whoever spoke last answers. `state` goes out as `thinking` with whoever spoke last, and again if the pick names someone else. A `react` turn goes to its events' `role`, else to the pick; `continue` and `regenerate` keep the last reply's character; a `say` event without a `role` is the main character's;
  - follow-ups: after a `reply` or `react` turn, another character its heard text names answers it once (kind `follow_up`, with `prompt.follow_instruction` in the tail). It waits in `ChatRuntime.follow` until the turn ends, after a waiting forced line and held events, which drop it, as does any input. It is dropped while a client's microphone hears an utterance (`Connection.hearing`). A follow-up is never followed up;
  - per character: the voice, the sentence limit, the stop strings (every other character's name at the start of a line), the repeat guard (below), the actions with a `role`, and the attitude (checked after the character's own replies; the main character's under the message meta's `attitude`, the others' under `attitudes` by character id, `attitude.entry`). The main character's: the greeting and the chat model (a character's own model is never loaded for another's turn).
  - a reply that opens with another character's name label (after an emotion tag or not) is that one's line: `_queue_chunks` stops it at its first chunk, before anything is sent, and it is written again once with `prompt.OWN_WORDS_INSTRUCTION` in the tail (`meta.wrong_speaker`). On the second try every character's leading label is cut (`Reply.labels`).
  - Checked 2026-12-17 on Rocinante-X, Wren and a gruff retired harbour pilot, 2 runs of 12 lines (before the last two points and the short-line rule): 16 of 18 lines that had a right answer went to the right character; both misses were "And then?" right after the pilot's story, which the pick gave to Wren, who then told the story as her own. Picks took 0.07 to 0.13 s. 2 follow-ups a run, short and in character. 1 reply of 28 began as the other character's line, and one spoke its own name after an emotion tag. Again after the fixes, the same script: "And then?" went to the pilot in 2 of 2, 16 of 18 went to the right character (both misses "Is there a good walk along the harbour wall?", which the pick gave to Wren, who could answer it too), no reply had another's line or a label, picks took 0.06 to 0.25 s (2.0 s the first after a restart), 1 to 2 follow-ups a run.
- **Repeats** (`prompt.REPEAT_WINDOW`: the character's last 6 lines). A model can copy one short line of the character's from the history until nearly every reply is that line: seen 2026-12-16 on Rocinante-X, about twenty times running, with a card whose way of speaking names a fixed opener. Sampling didn't stop it (5 of 5 samples of that chat's prompt were the line); a note at the end of the prompt asking for other words gave 4 of 5 new lines. Only the server can keep such a line out of the history, so:
  - the prompt leaves out a line of the character's that repeats one of its last 6 (`prompt.line_words`: the words without tags, directions, case or punctuation). The first copy stays, so a new repeat doesn't move the cached prefix;
  - a reply (any kind but a narration) that is one of those lines again, or the start of one, is written again once, with `prompt.REPEAT_INSTRUCTION` in the tail. While the reply so far could still be one, its chunks are voiced but held (`Reply.held`), and the first chunk that differs sends them all. So nothing of a repeat goes out, and a reply that only starts like one goes out as soon as it says something else; the held chunks' audio is usually ready by then. The second try goes out whatever it says, and its message's `meta` has `"repeat": true`;
  - the narrator's lines are never compared, and in a group chat each character's lines only with their own.

  Checked 2026-12-17 on Rocinante-X 12B, with a made-up chat in a loop (a card whose way of speaking names a fixed opener, the opener alone six times running in the history), the usual sampling (DRY 0.8 included):
  - the next reply, 10 samples each: the old prompt gave the opener alone 3 times, the old prompt with the note 0, the new prompt 0, the new prompt with the note 0;
  - 8 whole turns, twice each: without the fix 5 of 16 replies were the opener alone, with it 0 of 16. One first try was a repeat and was written again; that turn's first chunk came about 0.5 s later than usual.

## Actions

The contract is in PROTOCOL.md (Actions). Inside the brain:

- **Declared actions** live on the chat's runtime, per connection (`ChatRuntime.actions`). A connection that leaves takes its actions along (`Hub.detach`). When each one fired is in the store, so `once` and `cooldown` survive a reconnect.
- **Availability** is worked out when needed: the `when` expression against the active flags, `once`, and the cooldown. The runtime sends `actions` only when the list changed: after a declare, `flags.set`, an action firing, a message (flags can expire by message count) and the end of a turn. A timer wakes it when the next cooldown or timed flag runs out.
- **The decision pass** starts the moment a reply's LLM stream ends (`_decide_after`), as a task beside the turn, while the chunks are still being voiced:
  1. It goes only after a reply to `say`, a `react` event, `continue`, `regenerate` or a model-written `say` event line, with at least one action available and the model ready (`ModelManager.ready`: loaded, no GPU hold).
  2. The request stands by itself (`actions.decision_messages`): the available actions as `name: description`, three neutral examples, what the reply answers (the user's lines since the character last spoke, then this turn's events) and the reply. It used to be the reply's whole prompt with the question after it. Measured on a Mistral-based 12B with 19 actions and a 2,800-token chat: 6 of 18 picks right that way, and once an action was in the history it was picked for nearly everything; 18 of 18 by itself, 14 of 18 on lines the wording wasn't tuned on (three of the four misses were `none`), in about 0.2 s. llama.cpp keeps the reply's cache meanwhile (3 tokens read again afterwards).
  3. `llm.complete` sends it without streaming: `temperature` 0, at most 16 tokens, DRY off, and a GBNF `grammar` whose only sentences are `none` and the names.
  4. An endpoint that refuses `grammar` (HTTP 400 or 422) gets the request again without it. From then on it never gets one, and only an exact name in the answer counts.
- **A new turn drops a pending pass.** Starting a turn or cancelling one cancels it (`turn_seq` guards the rest). The answer is checked against availability once more before the action fires.
- **Firing** (`fire_action`, also for `action.run`): flags, the fired count and time, the note as an `event` line, then `action`, `flags` and `actions` to every client in the chat.
- **Speech timing** (`actions.speech_chunk`, a pure function): `at_chunk` is the chunk sharing the most word stems with the action's name, description and note. Words are lower-cased letters, at least 3 long, minus a list of common English words; the stem drops one of `ing`, `ed`, `es`, `s`, then a doubled final consonant or a final `e` ("waving", "waves" and "wave" all become `wav`). A tie goes to the earliest chunk; no shared stem, a one-chunk reply or `action.run` give null. It is a crude match on purpose: cheap, deterministic and good enough to start an animation near the words that mention it.
- **The log** has one line per pass: `[action] chat 7 #42: sit_down (0.18 s)`, or `none`.
- **One LLM slot.** llama.cpp runs one request at a time, so a reply that starts in another chat while a pass runs waits for it (well under a second). The pass of the same chat never delays its own reply, which has already been generated.

## Attitude

How the character feels about the user in this chat (`attitude.py`; `PARLEY_ATTITUDE`, on by default). It makes the same line land differently: after a quarrel a character refuses the favour it would have done gladly before.

- **The check** (`ChatRuntime._judge_after`) is a short request of its own, like the decision pass and after it, once every chunk of a `reply` or `react` is out, usually while it is still being spoken. It gets who the character is (description, personality, `wins_over`, `puts_off`) and what the user said or did since the last check, not the conversation. It takes 0.4 s of the model's time, 0.8 s while a Breeze voice is speaking. With it, first sound came about 0.15 s later (median 1.8 s against 1.6 s, 48 replies each, 2026-12-13), no more than the spread between runs.
- **Two questions, not one.** The model names the *act* (hurtful, unkind, neutral, kind, generous) and how this character takes the *manner* (hates to loves); `attitude.points` turns them into points. Asked directly for a change from -3 to +3, Gemma 4 12B took insults and lies as welcome plain talk when the character was blunt, and judged 28 of 36 exchanges as expected; with two questions it was 30 of the same 36. The final wording was then tried on 12 new lines with 3 characters: 35 of 36, the other off by one small step (2026-12-13). An insult or a lie can never come out as a plus.
- **The score** (-100 to 100) grows slower toward its ends and comes back at full speed. Seven levels name it; from `warm` and `annoyed` outward a line in the prompt's tail says how the character feels, with up to three reasons. Neutral adds nothing to the prompt.
- **Stored with the message it was judged after** (`meta.attitude`), so there is no state to keep in step: `rollback`, `regenerate` and the chat's deletion take it along. A check that a new turn stopped is made up for by the next one (`attitude.unjudged`).
- **In a group chat each character has their own** (Group chats, in Turns and events): checked after their own replies, about what the user said since that character's last check, and kept under `meta.attitudes` by character id (the main character's stays under `meta.attitude`).
- **Events** count only when their text names the user, and are remembered in their own words: asked about the rain, the model made up something kind the user had done.
- **A hosted chat model** does its own checks: one short extra request per reply, to the same provider.

## Temperament

How emotional a character is (`temperament.py`; the card's `extensions.parley.temperament`): `stoic`, `steady`, `emotional` or `volatile`. Without one nothing is added and the personality alone decides. One setting moves three things together, or they would contradict each other:

- **The swing** multiplies each attitude change: 0.4, 0.7, 1.4 and 2.0. One insult costs a stoic character about 13 points and a volatile one 64.
- **The prompt** says it below the personality, and the attitude's line says how it shows (a stoic one stays level even when angry; a volatile one bursts out).
- **The emotion tags**, which a Breeze voice acts on: the frame's tag rule is the temperament's own. Measured on the same ten lines, two runs each (Gemma 4 12B, 2026-12-13): replies with a tag were 3 of 20 for stoic, 8 for steady, 10 without a setting, and 20 for emotional and volatile. Volatile changed its tag within the reply in 19 of 20.
- **The volatile text is blunt on purpose.** A milder one ("overreacts, never lukewarm") still gave sensible, comforting replies. Emotional and volatile also made up tags such as `[pouty]` until the rule said to use only those listed. Read a few replies after changing the wording.

## Rolling summary

When a chat's history no longer fits the prompt, the oldest messages fall out of it (`stats.dropped_messages` in the prompt inspector). The rolling summary keeps what they said.

- **What gets folded in:** the messages between the last one the summary covers and the first one the prompt still holds (`stats.first_kept_id`). Nothing happens until at least `PARLEY_SUMMARY_MIN_MESSAGES` (16) of them have fallen out, so it doesn't run after every message.
- **The request:** the same LLM, one user message: the summary so far and the dropped lines as a transcript (what the user heard of the character's lines, without tags). It asks for one updated summary in the third person and the past tense: facts, decisions, names and places, and how the two stand with each other. It must fit `budget_summary` (500 tokens, about 300 words). A long backlog, such as an old chat, is folded in about 3000 tokens of transcript at a time.
- **The prompt** shows the summary under "Earlier in this conversation", at the end of the system block. The history starts after the last message it covers.
- **Only while idle** (`summary.Summarizer`, one for the whole server):
  - every open chat has no turn, speech, held event or action pass, the model is loaded, and the GPU is not held;
  - any activity (a message, an event, a command, a turn starting or ending, a session opening) cancels a request in flight and restarts a `PARLEY_SUMMARY_IDLE` (8 s) timer;
  - when the timer runs out, the first open chat with enough dropped messages gets one request. A cancelled one runs again after the next quiet spell.
- **The cost:** one LLM request that writes up to `budget_summary` tokens, every 16 or so dropped messages. Changing the summary changes the system block, so the next reply reads the prompt again from there; dropping old messages already does that on every turn once the history is full.
- **Deleted messages:** `rollback` and `regenerate` delete messages through `store.delete_messages`, which also deletes a summary that covers any of them. It is then written again from the start, in chunks.
- **Reading it:** `GET /api/chats/{id}/summary` (`summary`, `upto_id`, `updated`), and `GET /api/chats/{id}/prompt`, which also returns it. `PARLEY_SUMMARY=off` neither writes nor uses one.

## Models

One model is current for the whole server (`models.ModelManager`); the last selection wins and nothing is saved.

- **Discovery.** At startup the brain asks `GET <PARLEY_LLM_URL without /v1>/models`.
  - Entries with a `status` object mean a llama.cpp router. Ids are the file names without `.gguf`. The brain loads `PARLEY_LLM_MODEL` (Gemma 4 12B by default) unless it is already loaded.
  - Anything else serves one fixed model. It is listed as `PARLEY_LLM_MODEL` (or `default`), and selecting another answers `models_unsupported`.
  - Until the LLM answers, replies are simply tried, and get `llm_error` if it is down, rather than wait.
- **Selecting.**
  1. Replies everywhere are interrupted.
  2. Every client gets `models` with `loading`.
  3. `llm.load_model` unloads the other models (`POST /models/unload`) and asks for the new one (`POST /models/load`).
  4. It polls `GET /models` every 0.5 s for the status, and follows `GET /models/sse` for progress.
  5. The load gives up after `PARLEY_MODEL_LOAD_TIMEOUT`.
- **Replies wait.** A turn (not a greeting) waits in `thinking` while the model loads.
  - A status change reaches every client before a waiting turn moves on, so its `reply.start` or `model_unavailable` error always follows the `models` frame that explains it.
  - Progress-only updates are throttled to 4 a second.
- **Every request names the model** (`"model": <current>`); a router sends each request to that model.
- **Keeping in step.** Every 30 s the brain re-reads the router's list. If the current model is no longer loaded (the router restarted, say), it loads it again. During a GPU hold it does the opposite: it unloads anything that shows up.
- **Sizes** come from the GGUF files, which the brain can read at `PARLEY_MODELS_DIR` (compose mounts `./models` read-only at `/models`).

**The router** (`llm` in `docker-compose.yml`, llama.cpp build b13151):
- `--models-dir /models --models-max 1`, plus the flags every model inherits (context, GPU layers, KV cache, flash attention, `--jinja`, `--reasoning off`, `--reasoning-budget 0`).
- **Thinking is off in the prompt, not only cut short.** With `--reasoning-budget 0` alone, llama.cpp still writes `<|think|>` into Gemma 4's prompt and then ends the thinking at once. Gemma 4 12B then wrote its plans into the reply ("The user has provided…") in 5 of 40 replays of one reaction (2026-12-13), and they were spoken. `--reasoning off` gave 0 of 40.
- `GET /models` shows each model's effective arguments in `status.args` before it is loaded.
- An optional `models/presets.ini` adds per-model settings; the command line wins over it. A small `sh` wrapper passes `--models-preset` only when the file exists, because llama-server refuses to start with a missing one.
- `/health` answers 200 as soon as the router is up, model or not. The brain's `models` status is what says whether a model is ready.

**Hosted models** (`providers.py`, `llm.HostedLLM`) are listed after the local ones as `<provider>:<model>`, from per-provider allowlists, and only when the provider has a key. `hub.llm` is `llm.Backends`, which sends each request to HostedLLM or the local client by the id's prefix, so turns, the decision pass and summaries simply pass their model id. Selecting a hosted model sets `current` with status "loaded" and loads or unloads nothing; a local load in progress finishes beside it, and going back to a still-loaded local model needs no load. `ModelManager.ensure_loaded(id)` gets a model ready for one request without interrupting replies: beside a hosted current model it loads a local one without changing `current`. Hosted requests carry no llama.cpp fields or grammar. A 400 or 422 to a request with optional fields (temperature, stop, effort, …) is retried once without them, and the plain form is remembered for that model only when the retry works. Anthropic uses the native Messages API: a top-level system block, cache breakpoints on the system block and on the turn before the final user turn, no sampling parameters, low effort, and server-side fallbacks on the larger models.

**A chat model per character.** A card can name its model (`extensions.parley.model`, `cards.card_model`). `ChatRuntime.turn_model()` picks each reply's model: the card's, else `ModelManager.selected` (what `model.select` picked; `chosen()` falls back to `current`). When the local model has to change (`switches_for`), it first interrupts replies in the other chats (`Hub.interrupt_all(skip=...)`), then `ensure_loaded` switches; `selected` is pinned before the first such switch, so characters without a model go back to it. A chat opening starts the load (`prepare_model`). The reply keeps its model (`Reply.model`, `ChatRuntime.last_model`); the decision pass and the summary use it when it can answer without a load (`ready_for`), else the model in use. A card model that can't be used falls back to `selected`, with one `notice` per chat.

### Lending the GPU

Voice training needs about 10 GB of GPU memory, and on a 16 GB card the LLM's 7 GB leaves too little. A GPU hold lets another job (the trainer) take the memory for a while: the brain unloads its model, keeps it unloaded, and loads it again when the hold ends. The routes are on the brain's HTTP server, behind the same guards as the rest of `/api` (`PARLEY_TOKEN`, `PARLEY_ALLOWED_HOSTS`, no cross-site writes).

| Route | Body | Answer |
|---|---|---|
| `POST /api/gpu/hold` | `{"by": "<short name, at most 40 characters>", "reason": "<text for users>", "ttl": <seconds>}`; `reason` is optional, `ttl` defaults to 600 and is clamped to 30–3600 | `{"held": true, "by", "reason", "until": <epoch seconds>, "unloaded": <model id or null>}`, plus `"warning"` if the unload didn't finish |
| `POST /api/gpu/release` | none needed | `{"held": false, "reloading": <model id or null>}`, at once |
| `GET /api/gpu` | – | `{"held", "by", "reason", "until", "unloaded"}`; all null but `held` when there is no hold |

- **Taking it.**
  1. Replies can no longer start: every client gets `models` with `status: "none"`, `hold: {by, reason}`, and the reason as `error`.
  2. Replies in progress are interrupted, as for a model switch, and a load in progress is abandoned.
  3. `llm.unload_models` sends `POST /models/unload` for every model and polls `GET /models` until they have left, the same wait a model switch does (`UNLOAD_WAIT`, 60 s). The router unloads asynchronously, so the memory is only free by then. The whole wait is bounded at 90 s; the holder's own HTTP timeout is longer.
  4. The answer names the model that was loaded (`unloaded`): that is the one loaded again afterwards.
- **While it lasts:**
  - a reply ends at once with `model_unavailable` and the reason;
  - `model.select` and `POST /api/models/select` answer `model_unavailable` (HTTP 503);
  - nothing loads: every load goes through `ModelManager._begin`, which does nothing during a hold;
  - the 30 s sync unloads any model that shows up, for example one another brain loaded.
- **Renewing.** Calling `hold` again while held is the keep-alive (the trainer sends one every minute). It moves `until` to now + `ttl` and unloads nothing. A new `reason` reaches the clients; leaving `reason` out keeps the old one. There is one hold at a time, whoever renews it.
- **Ending.** `release` ends it and starts loading the model in the background; calling it with no hold changes nothing. A lease that runs out without a renewal ends exactly like a release, so a trainer that crashed can't keep the LLM unloaded.
  - When no model was loaded at the start, the `models` state from before the hold comes back.
- **The hold lives in memory.** A brain restart ends it, and the brain then loads its default model. The holder's next renewal, within a minute, takes the GPU back. A hold that arrives before the LLM has answered once keeps the first model from loading, and unloads whatever the router already has.
- **An endpoint with one fixed model** can't unload: `hold` answers 409 `models_unsupported`.
- **The fake backend** (`PARLEY_LLM=fake`) unloads at once, so all of this can be tried without a GPU.
- **With a hosted model.** When a hosted model is current at hold time, replies go on through the hold: the local models are still unloaded, `current` stays and its status stays "loaded" with `hold` set. After the release, the local model the hold unloaded loads again beside the hosted one, and `current` does not change. Ollama, or a custom endpoint on a loopback URL, counts as using this machine's GPU: a hold pauses it (its item shows "unloaded", selecting it is refused) and restores it after. During a hold, other remote hosted models can still be selected; local ones cannot.
- **The studio page** shows the reason above the page while a hold lasts, and disables the model picker, the message box and the microphone. Its Status page marks what is paused.
- **Before a training** the Voice Studio asks `GET /api/studio/gpu` on the voice service: the GPU's total and free memory (`nvidia-smi`), what its own speech models would free, and what a training needs, which the trainer's heartbeat says.
  - What the chat model would free can only be estimated: a container can't see another one's GPU use, and part of the model may run on the CPU. Inside the studio the page takes the loaded model's file size from the brain's `/api/models` plus 1.5 GB, never more than what others hold.
  - So the popup refuses only when even that estimate is too little. The worker measures again once everything is unloaded, and that decides.

### Training voices

ParleyTrainer (its own project and container) fine-tunes a Voice Studio voice. It and the voice service mount the same two folders at the same paths, `/models` and `/app/voices`, and talk only through files in the second. So it doesn't matter whether either runs in Docker or in the cluster, either can restart without losing track, and the voice service has no route that another program could use to switch speech off.

| File in `voices/` | Written by | What it says |
|---|---|---|
| `.trainer.json` | the trainer, every 5 s | the heartbeat, `{"updated": <epoch seconds>, "job": <slug or null>, "hold": <reason or null>, "needs": {"gpu_gb", "gpu_full_gb", "seconds", "clip_seconds"}}`. It counts for 20 s |
| `<slug>/train.request` | the Voice Studio | a queued job, `{"epochs", "language", "requested"}`. Deleting it takes the job back |
| `<slug>/train.claimed` | the trainer | the same file renamed: this job is running |
| `<slug>/train.cancel` | the Voice Studio | stop the running job |
| `<slug>/train.json`, `train.log` | the trainer | the progress, the result and the log |
| `<slug>/trial/` | the trainer | the finished model, until the Voice Studio saves it as `model/` or discards it |

- **Is there a trainer?** `Studio.trainer()` reads the heartbeat. Without a fresh one that says what a training `needs`, there is none: `POST …/train` answers 409, `limits.train_seconds` is null, takes aren't marked too long, and the pages leave training out. Nor do they take recordings without one: the studio hides what is marked `data-trainer` (Voices in the sidebar, the links to it, the voice change in a recording), from `voice.info.trainer` in the brain's `/api/info`, asked every 15 s; the Voice Studio looks every 10 s and leaves out New voice, Record and Redo (`canTrain`, `takesRecordings`), except for a recording or an import under way. That is the pages only: the API takes recordings either way. A job that was already queued stays visible, with its Cancel, and so does a result nobody has saved yet.
- **What a training needs** (memory, seconds of recordings, the longest clip it uses) is in the heartbeat and nowhere in this repo, so the two can't disagree.
- **The voice service's GPU.** `hold` in the heartbeat asks for it. `GpuHold.watch` looks every 2 seconds, unloads the speech models and answers 503 to new lines until `hold` is gone or the heartbeat is stale. The brain's GPU goes through the HTTP hold above, because the brain may have no voice folder.
- **A change to these files** has to fit both projects. Add fields; don't rename any.
- **Trained voices for another Parley** (`share.py`), for a machine without a trainer, such as a Mac. With `SHARE_KEY` (`PARLEY_VOICE_SHARE_KEY`) the voice service lists its saved voices (`GET /api/studio/shared`: name, `saved` from `model/voice.json`, the files' sizes) and serves their `model/` files (`GET /api/studio/shared/<name>/<file>`), to requests with the key in `X-Share-Key`: 404 without a key set, 403 with a wrong one, `hmac.compare_digest`. A voice service with `FOLLOW_URL` (`PARLEY_VOICE_FOLLOW`) and the same key looks every minute (`Follower.step`) and copies what differs from its own copy into `voices/<name>/.model.incoming/`. `voice.json` comes last and has to say the same `saved` as the list, then `Studio.install_model` puts it in place the way `save_trial` does (`_put_model`: unload, swap, under the studio lock, not while that voice imports). `model/.shared.json` notes the source's entry, so an unchanged voice costs one request a minute; a voice copied some other way with the same files is recognised and not fetched again. Then the voice's compiled recording, which `clone:` and `breeze:` speak from: the list gives its size and modification time (`recording`), `GET /api/studio/shared/<name>.wav` serves it, and the follower writes it to `.<name>.wav.incoming` and renames it into place. `voices/<name>/.recording.json` notes the source's entry, so it comes again only when the voice is compiled again there. A recording here that the follower didn't put there (no note and another size, or changed since its copy) stays, and the log says so once.
  - **It pulls** (owner, 2026-12-17), so nothing opens on the follower, and it catches up after being off. It never deletes (owner, same day): a voice deleted at the source stays.
  - **Not through `/voice/`:** the brain's proxy passes only four headers on, so the key has to go to the voice service's own address. The routes are on neither the API page nor in `apExamples` for the same reason.
  - **Its opener refuses redirects,** as `hosted.py`'s does, so the key can't follow one. Errors are status codes, never the other side's text.

## Characters

- **Editing.** `character.update` applies a partial edit of the card's fields and of `extensions.parley` (the voice) through `cards.edit_card`, which validates it.
  - Every client gets the new `character`.
  - Open chats swap in the new card, so the next prompt is built from it.
  - A reply being voiced picks up the new voice settings for the chunks it has not yet sent to the voice service.
- **Creating.** `character.create` makes a blank card, or a copy of another with " (copy)" added to its name.
- **The library.** `library.json` has a character for each of XTTS-v2's 58 built-in voices and for each recording that comes with the voice service (below), as `character.create` fields. An empty server gets only the sample character, and the rest are added one at a time (`POST /api/library/{id}`), so nobody starts with over 60.
  - **The sample character's voice** is one of those recordings, `clone: Wren.wav`, unless `PARLEY_DEFAULT_VOICE` is set (`seed.py`).
  - Each is named after its voice (owner, 2026-12-13), so the list says which voice is whose. The four recordings with a label for a name have a first name in the description.
  - The local chat model wrote them with `tools/voice_character.py` (README, Voice), from how each voice sounds: every built-in one was measured on the same passage (pitch, melody, pace, pauses, resonance). Somebody read each of them and corrected the slips. The two boys were written by hand, because the script makes adults only. Two built-in voices with men's names sound like boys or women, so don't cast by name.
  - XTTS-v2 ignores emotion tags. The tags in the cards are for clients that show a face, and for anyone who gives a character another voice.

## The recordings that come with it

`services/voice/server/samples` holds five short recordings to copy voices from, so a fresh installation has `clone:` and `breeze:` voices without recording anything. `audio.clips` lists them after the user's own folder, whose files win when two have the same name.

- **Every one needs a licence that allows passing it on** (public domain, CC0, CC BY) and an entry in `credits.json`; `test_samples.py` checks that, and the length. They come from a corpus made for speech synthesis, whose speakers are only numbers.
- **What makes a good one:** 13 to 14.4 s (Breeze hears 14.5 s at most), one person in one steady mood, whole sentences, no noise. A recording put together from lines in different moods made a voice that sounded like somebody else with every emotion (speaker likeness across emotions 0.65 on average and 0.41 at worst; these have 0.67 to 0.75, worst 0.55 to 0.65).
- **Checked and turned down (2026-12-13):** Mozilla Common Voice. Its clips are CC0, but its terms ask people not to repost any part of it, downloading needs an account with terms that forbid redistribution, and contributors were told about speech recognition, not about copying a voice.

## Speech output

1. The LLM streams the reply.
2. The chunker splits it at `.!?…` and line breaks.
   - A chunk has at least 4 words and at most about 200 characters.
   - A leading `[happy]`-style tag becomes the chunk's emotion.
   - Markup and `*actions*` are removed.
   - Stage directions are removed (`chunker.strip_directions`): any other `[...]` span, and parentheses that open a sentence (also the second or third of a chunk), are all of it, start with she/he/they/her/his/their, or are one "-ing" word. A sentence never ends inside a bracket or parenthesis, so a direction with a full stop inside is dropped whole. Other parentheses are asides and stay.
   - The prompt's history gets earlier replies with their directions removed, in brackets or parentheses, and their emotion tags kept (`chunker.history_text`), so the model doesn't copy its own directions. It does copy them: with the ones in parentheses left in, 9 of 12 replies of a long chat wrote one, and none of 12 with them removed (a Mistral-based 12B, 2026-12-14).
3. Each chunk goes to the voice service's `/tts` as soon as its text is final, with the character's voice and settings. At most 2 requests are in flight; the voice service rewrites the text for speaking (its own rewrite drops the same directions, for clients that send raw text) and caches lines.
4. The WAV is stored as `data/audio/<random id>.wav` and announced in `reply.chunk` with its duration. Chunks go out in order.
5. The client plays the chunks and reports playback. The reports decide when the turn ends and what was heard.

**Hosted voices.** The voice service decides by the voice's prefix whether a local model or a hosted provider (`openai:`, `elevenlabs:`, `gemini:`, a configured speech server) speaks a line. The brain sends the same `/tts` and gets the same WAV either way. Hosted voices work during a GPU hold; with a hosted LLM, replies during training can still be voiced.

**Breeze voices** (`PARLEY_BREEZE`, off by default). `breeze: <name>` is the clip `<name>.wav` spoken by Breeze 2, which follows directions. Every `/tts` request for a chunk with an emotion carries it as `emotion`; only Breeze uses it (`breeze.direction` turns the word into an instruction).
- **Its own process.** `services/voice/server/breeze_worker.py` runs audio.cpp's C library through ctypes, with the CUDA libraries PyTorch brings along. Ending the process is how its 4.3 GB come back: when the pool makes room, on a GPU hold, or when the service stops. A crash costs one line.
- **In the pool** (`engines.py`) it is a model like the others, but it never waits in RAM (`parks = False`): it is ended and started again, 4 to 11 s (the 5 GB file from the disk cache, or from an SSD).
- **The model file** comes from Hugging Face at a fixed revision with a checked SHA-256, in the background at startup. Until then a Breeze line gets 503 with the progress.
- **References.** Breeze needs the words of the clip it copies. `Breeze.reference` keeps an excerpt of up to 14 s and Whisper's transcript in `cache/voices/breeze/`, keyed by the clip's name, time and size. The sweep makes missing ones and removes those whose clip is gone.

**Emotion clips.** A `clone:` voice can have one reference clip per emotion. When a chunk has an emotion and the voice is `clone: <name>.wav`, and the voice service lists `clone: <name>.<emotion>.wav` (case doesn't matter), that chunk is voiced with it; the other settings stay the same (`speech.emotion_voice`). The voice list is fetched at most every 30 s (`CoquiVoice.cached_voices`, 3 s at most per try), and only for `clone:` voices and chunks with an emotion. One-off speech (`tts`) takes the emotion of its first tag.

**Measured:** RTX 4070 Ti SUPER, 12B Q4_K_M fully on the GPU, XTTS-v2. The LLM finishes the first sentence in about 0.3–0.5 s, and first audio is ready at about 0.8–1.6 s, mostly XTTS synthesis.

**Known limit:** the voice service can't abort a line it has started. After an interrupt, the next reply's first chunk may wait about one synthesis (≈1 s).

**One-off speech** (`tts`) runs a single line through the same cleanup (`chunker.speakable`: emotion tags, markup, actions, speaker labels) and the same voice settings as a reply chunk (`Hub.speak`). It shares the in-flight limit, and nothing is stored in a chat. The connection runs it beside its receive loop, so playback reports are never held up behind a synthesis.

**Chat history.** Joining a chat sends its last 50 messages (`history`), as display text: the character's and the narrator's lines have their tags, markup and speaker labels removed, and a cut-off line carries the part that was heard. `chat.history` pages further back by message id.

## Speech input

The contract is in PROTOCOL.md (Microphone). Inside the brain:

```
binary frames (s16le, the device's rate)
  -> Resampler (16 kHz)                     resample.py: polyphase, Kaiser-windowed sinc, state kept between frames
  -> Stream: VAD windows, endpointing       listen.py: pre-roll, silence end, ptt, 30 s cut; audio time, no clock
       -> stt.state on speech start and end
       -> partial decode about every 1 s    skipped while one is running
       -> final decode at the end           in order; then judge() and the barge-in rules
  -> an accepted final -> ChatRuntime.say   exactly like typed input
```

- **One `Ears` per connection** (`listen.py`) holds the stream, its decode tasks and the push-to-talk timer, and sends the `stt.*` frames to that connection only. The chat gets the accepted text through `ChatRuntime.say`.
- **Frames are processed in the receive loop:** resampling and the VAD cost about 0.45 ms per 100 ms frame at 48 kHz (0.32 ms resampling, 0.05 ms per Silero window), so they keep the frame order without a thread. Decodes run in threads (`asyncio.to_thread`).
- **The VAD** is Silero v6, the ONNX file faster-whisper bundles, run one 512-sample window (32 ms) at a time with its LSTM state kept per stream. A test checks it against faster-whisper's own batched run. Speech starts at probability 0.5 and goes on down to 0.35 (Silero's hysteresis).
- **Whisper** runs through faster-whisper (CTranslate2) on the CPU in int8, with `PARLEY_STT_THREADS` threads (8). The GPU stays free for the LLM and the client's own rendering.
  - Two CTranslate2 workers, so a final never queues behind a partial. At most one partial runs at a time, server-wide.
  - Decoding is greedy for partials and beam 5 for finals, with no temperature fallback, no conditioning on earlier text and no built-in skipping: `judge` decides, and says why.
  - The model loads in the background at startup: 5.6 s here for small.en, imports and a warm-up decode included. A final that arrives earlier waits for it; `mic.start` waits only for the VAD, about a second.
  - The brain with small.en loaded uses about 0.8 GB of RAM.
- **The guard** (`judge`, then the barge-in check) gives every dropped utterance a reason: `too_short` (less than 0.3 s of VAD speech, not decoded at all), `empty`, `no_speech` (no-speech probability 0.6 or more), `low_confidence` (average log probability below -1.0), `phantom` (Whisper's known silence hallucinations, case and punctuation ignored) and `backchannel`. Plain "thank you" is deliberately not a phantom: it is a real thing to say to a character.
- **Models** live in `stt/<name>/`, not in `models/`, which the llama.cpp router scans. `sttmodel.py` pins each downloadable model to a repository revision with every file's size and SHA-256. `ParleyServer.sh` downloads the default once; the brain itself never goes online (`HF_HUB_OFFLINE=1`, `local_files_only`).

### Choosing the model (measured 2026-12-10)

i7-14700K (28 threads), int8, 8 threads, with the client app running on the same machine. Each row averages 3 clips (spoken by XTTS-v2, three voices); each clip's time is the median of 3 decodes. Two runs, because the machine's load changed between them:

| Model | 2 s | 5 s | 10 s | Words wrong (of 169) | RAM |
|---|---|---|---|---|---|
| large-v3-turbo, beam 1 | 4.0 / 2.2 s | 4.7 / 1.8 s | 4.2 / 1.8 s | 0 | 1.7 GB |
| large-v3-turbo, beam 5 | 3.5 / 1.9 s | 3.5 / 2.0 s | 4.1 / 1.6 s | 0 | |
| distil-large-v3, beam 1 | 3.6 s | 4.1 s | 4.0 s | 3 ("I'm" for "I am" counts as 2) | 1.6 GB |
| **small.en, beam 1** | 0.90 / 0.62 s | 1.02 / 0.66 s | 1.13 / 0.79 s | 2 ("markets stalled") | 0.6 GB |
| **small.en, beam 5** | 0.92 / 0.53 s | 1.07 / 0.64 s | 1.15 / 0.81 s | 2 | |

- **The time hardly depends on the utterance's length.** Whisper always encodes a 30 s window (faster-whisper pads every segment to 3000 frames), and the encoder is most of the work: 32 layers in large-v3, turbo and distil-large-v3, 12 in small.
- **16 threads don't rescue turbo:** 2.4 s for every length in the second run, slower than 8 threads (the client app competes for the cores). small.en at 4 threads: 0.60–0.66 s.
- **The target** was 5 s of speech in 1.2 s or less. Only small.en meets it, in both runs, so it is the default (`PARLEY_STT_MODEL=small.en`, English only). large-v3-turbo and distil-large-v3 are one setting away (`./ParleyServer.sh` downloads either), for a faster CPU or more patience.
- **On silence and noise,** small.en says "you" with a no-speech probability of 0.86–0.97, so the `no_speech` check catches it. large-v3-turbo says "Thank you." or "you" with a no-speech probability of about 1e-10, so with turbo only the VAD and the phantom list stand in the way. distil-large-v3 says "Thank you." at 0.08–0.13.
- **End to end** (the brain with small.en and beam 5, the clips streamed in real time as 48 kHz, 100 ms frames):
  - push-to-talk: `stt.final` 0.6–1.0 s after the last audio;
  - open mic: 0.6–1.3 s after the clip's audio ended. That includes the 700 ms silence wait, part of which the clips' own trailing silence already covers.
  - Every transcript was exact.

## Planned

- **P2 follow-ups:**
  - Whisper's fixed 30 s window is most of the decode time. Encoding only the audio there is (as whisper.cpp's `audio_ctx` does) would make large-v3-turbo fast enough here, at some risk to accuracy; it needs CTranslate2 calls below faster-whisper's `transcribe`.
  - No echo cancellation on the server: clients send silence while the character speaks, or rely on their own.
- **P3 follow-ups** (actions with `at_chunk`, the rolling summary and emotion clips are done, above; lore from `character_book` is picked by keywords in the last messages, `prompt.select_lore`):
  - actions with `args` filled in by the model;
  - the decision pass's grammar against llama.cpp itself (checked so far only against a stand-in that refuses grammars).
- **P4, richer events:** templates that turn a client's raw events into good prompt lines.
- **P5:** reply suggestions, vision (images to a vision LLM), durable facts in SQLite, scenario rules (scenarios themselves, per-chat reply profiles, the `say`/`narrate` routes and group chats are done, above), and idle chatter.
