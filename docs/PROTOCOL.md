# Parley protocol v2

The protocol between the Parley server (the "brain") and its clients: a game, a 3D app, a desktop or
web app, a test script. The studio page at `/` is itself a client.

- **Transport:** an RFC 6455 WebSocket at `ws://<host>:8770/ws`.
- **Frames:** JSON text frames shaped `{"type": "...", ...}`. Binary frames carry microphone audio only (Microphone).
- **Values:** real JSON types (numbers are numbers, booleans are booleans), with `.` as the decimal mark.
- **Audio:** fetched over plain HTTP: `GET /audio/<id>.wav`.
- **Token:** if the server sets `PARLEY_TOKEN`, add `Authorization: Bearer <token>`, or `?token=<token>`, to `/ws`, `/api/*` and `/audio/*`.
- **Errors:** a bad or unknown frame gets an `error` reply, and the connection stays up.

## Connection

1. The client opens `/ws` and sends `hello`. That must be its first frame; anything else gets `error` `hello_required`.
2. The server answers `welcome`, then `lists`, then `models`.
3. The client sends `{"type": "ping", "t": <any>}` about every 10 s, and the server answers `{"type": "pong", "t": <same>}`. The server drops a client after 30 s with no frames.
4. The client may send `hello` again at any time, for example to switch audio on or off. The server answers `welcome`, `lists` and `models` again.

Clients should ignore message types and fields they don't know: new ones are added without a protocol bump.

The server refuses browser pages from other sites: an `Origin` header that isn't the server itself can't open the WebSocket or write through the API. Native clients send no `Origin` and are not affected. `PARLEY_ALLOWED_ORIGINS` names sites whose pages are let in: they get the CORS headers they need, with `Authorization`, `Content-Type` and `Range` allowed, and can open the WebSocket, with the token as `?token=` if there is one. `/api/settings`, `/api/gpu/hold`, `/api/gpu/release` and `/voice/api/` stay closed to them. An https page can call plain http only at an IP address, `localhost` or a `.local` name, and only in browsers that ask for local network access (Chrome, Edge). Requests addressed to a host name other than an IP address or `localhost` are refused too, which guards against DNS rebinding.

## Client → server

| type | fields | notes |
|---|---|---|
| `hello` | `client`, `version`, `protocol: 2`, `capabilities: {audio, mic}` | first frame. `audio: "wav-http"` makes this an **audio client** (below) |
| `ping` | `t` (optional, echoed) | keep-alive |
| `session.start` | `chat_id`: an id or `"new"`; `bindings: [{role, character_id, target}]` (at most 8); `scenario_id`? | resume a chat, or create one. `role` defaults to `"main"`. Every character the bindings name speaks, the first one's being the chat's main character (Group chats); a `character_id` that doesn't exist answers `not_found`. `target` is the client's own name for whatever voices the role (a model, an avatar, an object); the server stores it and never reads it. With `"new"` and no `character_id`, the first character is used. `scenario_id` is read only with `"new"`: the chat starts in that scenario (Scenarios); an unknown id answers `not_found`. So does a `chat_id` that no longer exists (deleted, or expired: see `lists`) |
| `session.stop` | – | |
| `chat.history` | `chat_id`?, `before_id`?, `limit`? (default 50, at most 200) | answered with `history` (Chat history). Without `chat_id`: the session's chat. Needs no session when `chat_id` is given |
| `say` | `text`, `reply` (bool, default true) | a user message. A reply in progress is cancelled first (see Turns) |
| `command` | `name`: `regenerate`, `rollback`, `continue` or `new_chat` | |
| `event` | `route`, `text`, `key`?, `priority`? (`low`/`normal`/`urgent`), `source`?, `ttl`? (seconds), `exact`? (bool, default false), `role`? | things that happened, reported by the client; routes below. `exact` is for `say` and `narrate`; `role` (a binding role of the chat) for `say` and `react`, in a group chat: who says the line, or who answers (Group chats). An unknown role answers `bad_request` |
| `profile.set` | `profile`: `quiet`, `balanced` or `talkative` | the chat's reply profile (Turns). Stored with the chat; every client in it gets `profile`. Anything else answers `bad_request` |
| `context.set` | `key`, `text`, `when`? (flag expression), `position`? (`tail` or `system`), `ttl`? | keyed prompt text, replaced by key |
| `context.clear` | `key` or `prefix` | |
| `flags.set` | `set: [name or {name, ttl?, ttl_msgs?, exclusive?}]`, `clear: [name or "ns.*"]` | answered with `flags` |
| `playback` | `message_id`, `chunk` (index), `state`: `started`/`finished`/`skipped`, `t`? | audio clients only. Ends the turn and decides what was heard |
| `interrupt` | – | stop the current reply now |
| `mic.start` | `rate` (8000–96000, the device's native rate), `channels: 1`, `format: "s16le"`, `mode`? (`open` or `ptt`, default `open`), `barge_in`? (default false), `language`? (`en`, `zh-cn`, `auto`, …) | opens the microphone stream; a second one restarts it (Microphone). Answered with `stt.state` |
| *binary frame* | raw 16-bit little-endian mono PCM at `rate`, any length, at most 256 KB | microphone audio. Ignored while no stream is open |
| `mic.stop` | – | ends the stream; speech in progress is transcribed (Microphone) |
| `mic` | `mode`, `ptt` | superseded by `mic.start`'s `mode`: checked, then ignored |
| `model.select` | `model`: an id from `models` | switch the server-wide model (Models). Needs no session |
| `character.get` | `id` | answered with `character` (Characters). Needs no session |
| `attitude.set` | `score`: -100 to 100, `role`? | sets how the character feels about the user (Attitude); in a group chat `role` says which character (default: the main one). Every client in the chat gets `attitude` |
| `character.update` | `id`, `fields: {...}` | a partial update; every client gets `character` (Characters). Needs no session |
| `character.create` | `fields`? `{...}`, `copy_from`? (a character id) | a new character, blank or copied; every client gets `character` and `lists`. Needs no session |
| `character.delete` | `id` | deletes the character and its chats; every client gets `character.deleted` and `lists` (Characters). Needs no session |
| `scenario.get` | `id` | answered with `scenario` (Scenarios). Needs no session |
| `scenario.update` | `id`, `fields: {...}` | a partial update; every client gets `scenario` and `lists` (Scenarios). Needs no session |
| `scenario.create` | `fields`? `{...}`, `copy_from`? (a scenario id) | a new scenario, blank or copied; every client gets `scenario` and `lists`. Needs no session |
| `scenario.delete` | `id` | its chats go on without it; every client gets `scenario.deleted` and `lists` (Scenarios). Needs no session |
| `voices.list` | – | answered with `voices`. Needs no session |
| `tts` | `text` (at most 500 characters), `character_id`?, `ref`? (a string of at most 100 characters, or a number) | speak one line outside the chat (One-off speech); answered with `tts.audio`. Needs no session |
| `actions.declare` | `actions: [{name, description, when?, once?, cooldown?, flags?, note?, role?}]` (at most 32) | replaces this connection's actions in the session's chat; answered with `actions` (Actions) |
| `action.run` | `name` | fires a declared action now, as if the model had picked it (Actions) |
| `suggest` | – | reserved; answers `error` `not_implemented` |

**Event routes**

| route | effect |
|---|---|
| `state` | Upserts a prompt context under `key` (default `event.<source>`). An empty text removes it. |
| `note` | Appends a narration line to the history; no reply. |
| `react` | Appends the line and asks the character to reply, through the scheduler (Turns). |
| `drop` | Ignored. |
| `say` | The character says a line now (Turns, Forced lines). With `exact: true` it speaks `text` word for word (`{{char}}`/`{{user}}` filled in). Otherwise the model writes the line in the character's words, told for this one turn to talk about `text`. A turn of kind `say`. |
| `narrate` | The narrator describes something, in the narrator's voice (Turns, Forced lines). With `exact: true` it speaks `text` word for word. Otherwise the model writes one or two sentences, third person, present tense. A turn of kind `narration`. |

**Flags** are namespaced names such as `pose.sitting` or `mood.calm`:
- `exclusive` clears the other flags in that namespace;
- `ttl` (seconds) and `ttl_msgs` (further messages) make a flag expire.

**Flag expressions**, used by the `when` of `context.set` and of actions:
- `name`, or `ns.*` for any flag in a namespace;
- `!x`, `a & b` (or `a , b`), `a | b`, and parentheses;
- an empty expression is true.

## Server → client

| type | fields |
|---|---|
| `welcome` | `server`, `version`, `protocol`, `user` (the user's name in prompts), `features` (below) |
| `lists` | `characters: [{id, name, tags}]`, `scenarios: [{id, name}]`, `chats: [{id, character_id, title, updated, messages}]`. Sent again whenever they change. A chat that nobody has used for the server's keep time (4 hours by default) and that no client has open is deleted, and `lists` is sent without it; a client holding its id should go back to a new chat. |
| `models` | `current` (an id or null), `status`: `loaded` / `loading` / `failed` / `none`, `progress` (0..1 or null), `error` (or null), `default` (an id or null), `items: [{id, size_gb, status}]`, `hold` (null, or `{by, reason}` while the GPU is lent out) (Models). After `lists` on every `hello`, and to every client on every change |
| `session.started` | `chat_id`, `resumed`, `character: {id, name}`, `bindings: [{role, character_id, target, name}]`, `flags`, `actions` (as in the `actions` frame), `state`, `profile` (the chat's reply profile in effect), `scenario` (`{id, name}` or null), `attitude` (the main character's `{score, level, change, why}`, or null; Attitude), `attitudes` (every character's, each with its `role` and `name`, or null). Always followed by `history` |
| `history` | `chat_id`, `messages: [{id, role, sender, text, heard_text, created}]`, `more` (Chat history) |
| `session.ended` | `chat_id`, `reason`? |
| `state` | `state`: `idle` / `thinking` / `speaking`; `speaker` (`"Narrator"` during a narration). The same state comes again only with another speaker: in a group chat, `thinking` names whoever spoke last until the server has picked who answers (Group chats) |
| `reply.start` | `message_id`, `speaker`, `role` (the speaking character's binding role, or `narrator`), `kind`: `greeting` / `reply` / `react` / `continue` / `say` / `narration` / `follow_up` (a second character answers the first; Group chats). A narration has `speaker: "Narrator"`, `role: "narrator"` |
| `reply.chunk` | `message_id`, `index`, `text`, `emotion` (or null), `audio` (`"/audio/<id>.wav"` or null), `duration` (seconds or null), `range: [start, end]` (characters in the full reply) |
| `reply.end` | `message_id`, `speaker`, `text`, `chunks`, `timing: {first_text, first_audio, first_chunk, total}` (seconds from turn start) |
| `reply.cancel` | `message_id`, `heard_text` |
| `flags` | `flags`: the active names |
| `actions` | `actions: [{name, available}]`: the chat's declared actions and whether each can fire now (Actions) |
| `action` | `name`, `message_id` (the reply it follows, or null after `action.run`), `args` (`{}` for now), `at_chunk` (the reply chunk it goes with, or null), `role` (the binding role of the character who does it) (Actions) |
| `profile` | `profile`: the chat's reply profile, after `profile.set` (Turns) |
| `attitude` | `chat_id`, `score`, `level`, `change`, `why`, `role` and `name` (whose it is) (Attitude) |
| `scenario` | `scenario: {id, name, setting, flags, lore: [{keys, text}], profile}` (Scenarios) |
| `scenario.deleted` | `id`, `name` (Scenarios) |
| `character` | `character: {id, name, description, personality, scenario, first_mes, mes_example, system_prompt, post_history_instructions, creator_notes, tags, voice: {voice, fx, rate, pitch, volume, language}}` (Characters) |
| `character.deleted` | `id`, `name` (Characters) |
| `voices` | `voices` (the voice service's voice names), `effects: [{id, label}]`, `default` (the server's default voice, or null), `error`? (when the voice service is unavailable: the lists are empty) |
| `tts.audio` | `ref` (as sent, or null), `audio` (`"/audio/<id>.wav"`), `duration` (seconds), `text` (what was spoken) |
| `stt.state` | `listening`, `speaking` (Microphone) |
| `stt.partial` | `text`: the utterance so far, best effort (Microphone) |
| `stt.final` | `text`, `duration` (seconds of speech), `accepted`, `reason` (null, or why it was dropped) (Microphone) |
| `notice` | `level` (`info`/`warning`), `text`, and sometimes `code`, `message_id`, `command`, `removed` |
| `error` | `code`, `text`, `ref`? (the type of the message that failed, or a `tts` request's own `ref`) |
| `pong` | `t` |

**Error codes:**
- `bad_json`, `bad_message`, `unknown_type`, `too_large` (also an audio frame over 256 KB, with `ref` `mic.audio`), `bad_request`, `bad_route`, `hello_required`, `unsupported_protocol`;
- `no_session`, `no_characters`, `not_found`;
- `unknown_command`, `nothing_to_regenerate`, `nothing_to_roll_back`, `action_unavailable` (Actions);
- `no_mic_stream`, `stt_unavailable` (Microphone), `not_implemented`, `empty_reply`, `llm_error`, `internal`;
- `models_unsupported`, `model_unavailable` (Models);
- `voice_unavailable` (One-off speech), `busy` (too many `tts` / `voices.list` requests running on one connection: at most 8);
- `feature_off`: the server has that feature switched off (`text` names the setting).

**Features.** `welcome.features` says which of the server's switchable features are on, for example `{"hosted_models": false, "character_models": true, "tts": true, "stt": true, "summary": true, "auto_actions": true, "attitude": true}`. The server's owner sets them; a client can't change them. A name a client doesn't know can be ignored, and a server that sends no `features` has every feature it knows.
- `hosted_models`: hosted ids appear in `models.items`. Off: none do, and selecting one answers `not_found`.
- `character_models`: a character's own `model` is used. Off: a card's model is kept and still shown in `character` frames, but replies use `selected`; setting a non-null `model` answers `feature_off` (null is accepted).
- `tts`: replies are spoken to audio clients. Off: chunks carry no audio, and `tts` answers `voice_unavailable`. `voices.list` still works.
- `stt`: speech input is configured (off: `mic.start` answers `stt_unavailable`; on, it can still answer that while the model is missing or loading).
- `summary`: the rolling summary.
- `auto_actions`: the decision pass may pick a declared action after a reply. Off: only `action.run` fires actions.
- `attitude`: characters grow to like or dislike the user (Attitude). Off: no `attitude` frames, `session.started.attitude` is null, and `attitude.set` answers `feature_off`.

## Turns

- **One turn at a time per chat.** It lasts from the first token to the end of the speech.
- **`say`, `interrupt` or a command during a reply cancels it.** This applies while the reply is generating or speaking. The cancelled message is stored cut back to what the user heard, and the server sends `reply.cancel`. New input is never merged into a reply in progress.
- **`react` events:**
  - events within 1.5 s become one turn;
  - while a turn runs they wait, and later ones are folded into the same held turn;
  - the chat's reply profile sets the minimum gap between event-driven replies (quiet 20 s, balanced 8 s, talkative 3 s).
- **The reply profile belongs to the chat.** A new chat takes its scenario's profile, or else the server's default (`PARLEY_REPLY_PROFILE`, `balanced`). `profile.set {profile}` changes it and stores it with the chat; every client in the chat gets `{"type": "profile", "profile": "talkative"}`, and an event already waiting for its gap takes the new one. `session.started` carries the profile in effect. A server with `PARLEY_REACT_GAP` set uses that gap for every chat, whatever the profile. There is no value meaning "back to the default": a client that changes the profile for a while (for example during a busy scene) and then wants the chat's own back keeps `session.started`'s `profile` and sends it again.
- **A new chat starts with the character's greeting,** as a turn of kind `greeting`. A `say` can cut it off.
- **A reply waits for the model.** While a model loads, a reply (not a greeting) waits in state `thinking`, at most the load timeout (300 s by default). If the load fails, or there is no model, the turn ends with `error` `model_unavailable` and state `idle`. While the GPU is lent out (Models), it ends that way at once, and `text` gives the reason.

**Forced lines.** The event routes `say` and `narrate` make the character, or a narrator, speak a line the client asks for:

```
→ {"type":"event","route":"narrate","text":"Rain starts to drum on the glass roof.","exact":true}
← {"type":"reply.start","message_id":51,"speaker":"Narrator","role":"narrator","kind":"narration"}
← {"type":"reply.chunk","message_id":51,"index":0,"text":"Rain starts to drum on the glass roof.",…}
← {"type":"reply.end","message_id":51,"speaker":"Narrator",…}
→ {"type":"event","route":"say","text":"the seedlings by the window"}
← {"type":"reply.start","message_id":52,"speaker":"Wren","role":"main","kind":"say"}   … chunks, reply.end
```

- **`text` is required** for `say` and `narrate` (as for `note` and `react`): an empty one answers `bad_request` "A 'narrate' event needs a text." To have the narrator describe the current moment, send a topic such as `"what is happening in the scene right now"`.
- **Each line is a turn of its own,** of kind `say` or `narration`, with the usual `reply.*` frames, audio, playback reports and `interrupt`. It ignores the gap between event replies.
- **`exact: true`:** the text is spoken as sent, with `{{char}}`/`{{user}}` filled in. There is no model request and no `thinking`.
- **Otherwise the model writes the line.** For `say`, the prompt's tail tells it, for this one turn, that the character talks about `text` in their own words. For `narrate`, the narrator's instruction replaces the usual closing one: one or two sentences, third person, present tense, no dialogue. The instruction is used for that turn only; it is never stored in the history.
- **When it starts:**
  - `priority: "urgent"` cuts in: a turn in progress is cancelled as by `say` (stored cut back to what was heard, `reply.cancel`), and the line starts at once;
  - otherwise (`normal` and `low` alike) it waits until the turn in progress ends, speech included, then starts. One line waits at most: a newer one replaces it, and an urgent one drops it;
  - `interrupt` drops a waiting line. A user `say` does not: the line follows the reply to it. `react` events held meanwhile are answered after the line.
- **The narrator:**
  - a narration is stored with role `narration` and sender `Narrator`, and is at most two sentences;
  - it is spoken in the narrator's voice: the server's `PARLEY_NARRATOR_VOICE`, else `PARLEY_DEFAULT_VOICE`, else the voice service's default, in the character's language;
  - later prompts show it on the user's side as `(Narrator: …)`, never as the character's words.
- **Actions:** a `say` line the model wrote gets the action decision, as a reply does (Actions). An exact line and a narration get none.

## Actions

A client can tell the server what its character can do: sit down, wave, pour a drink. After each reply, the server asks the model in one short extra request whether the character does one of them now. If it does, the server runs the action's effects, and every client in the chat gets `action`. The client that animates the character plays it.

```
→ {"type":"actions.declare","actions":[
    {"name":"sit_down","description":"Sit down on the nearest chair.","when":"!pose.sitting",
     "flags":{"set":[{"name":"pose.sitting","exclusive":true}]},"note":"{{char}} sits down."},
    {"name":"wave","description":"Wave at {{user}}.","once":true},
    {"name":"pour_drink","description":"Pour {{user}} a cup of tea.","cooldown":60}]}
← {"type":"actions","actions":[{"name":"sit_down","available":true},{"name":"wave","available":true},{"name":"pour_drink","available":true}]}
→ {"type":"say","text":"You look tired. Please, sit down."}
← {"type":"reply.start","message_id":42,…}   … reply.chunk …
← {"type":"action","name":"sit_down","message_id":42,"args":{},"at_chunk":1}
← {"type":"flags","flags":["pose.sitting"]}
← {"type":"actions","actions":[{"name":"sit_down","available":false},{"name":"wave","available":true},{"name":"pour_drink","available":true}]}
```

**Declaring.** `actions.declare {actions}` needs a session.
- It replaces this connection's actions in the session's chat. An empty list clears them.
- **Actions belong to the connection.** They are gone when it disconnects, ends the session or starts another one. Two clients in one chat each declare their own. The chat's actions are all of them; when both declare the same name, the later declaration counts.
- **Fields:**
  - `name`: 1–40 characters of `a-z`, `0-9`, `_`, `.` and `-`; unique; `none` is reserved.
  - `description`: what the action is and when it fits, at most 200 characters. The model reads it, with `{{char}}` and `{{user}}` filled in.
  - `when` (optional): a flag expression. The action is available only while it holds.
  - `once` (optional, default false): after it fires once in this chat, it is never available again there, even after a reconnect.
  - `cooldown` (optional, seconds): after it fires, it is not available for this long.
  - `flags` (optional): `{set, clear}`, as `flags.set` takes them, applied when it fires.
  - `note` (optional, at most 500 characters): a line added to the chat history when it fires, with `{{char}}`/`{{user}}` filled in ("Wren sits down."), so the model knows it happened. It is stored with role `event` and sender `action`. No reply follows.
  - `role` (optional): in a group chat, the binding role of the only character who can do it. Only that character's replies get it in their decision; without it, every character's do. A role the chat doesn't have answers `bad_request`.
- **A bad list** answers `bad_request`, naming the action, and changes nothing.

**`actions {actions: [{name, available}]}`** lists the chat's actions and whether each can fire now. It answers every `actions.declare`. Every client in the chat gets it again whenever availability changes: flags change, a cooldown ends, a `once` action is used, or a client with actions leaves. `session.started`'s `actions` holds the same list.

**The decision.** After each reply to `say`, a `react` event, `continue` or `regenerate`, after a follow-up (Group chats), and after a `say` event's line the model wrote (Turns, Forced lines), if at least one action is available:
- the server sends the model one extra request once the reply's text is complete: the available actions as `name: description`, what the reply answers (the user's lines, or the events) and the reply. Earlier history isn't part of it, so a description should say when to use the action. The answer is one name or `none`; with llama.cpp a grammar allows nothing else;
- it runs beside the reply and never delays its text or audio. `action` usually arrives while the first chunks play, and it may come before `reply.end`;
- the greeting gets no decision, nor does a narration or an exact line, nor a reply cancelled before its text was complete. A new turn (`say`, an event's reply, a command, `interrupt`) drops a decision still pending;
- there is no decision while no model is ready (loading, or the GPU is lent out).

**When an action fires,** the server applies its flags, starts its cooldown (or uses up `once`) and adds its note. Then every client in the chat gets, in order:
1. `{"type": "action", "name", "message_id", "args": {}, "at_chunk", "role"}`. `message_id` is the reply that led to it, or null after `action.run`. `args` is empty for now. `at_chunk` is below. `role` is the binding role of the character who does it: the action's own `role`, else the reply's speaker, else (after `action.run`) the main character;
2. `flags`, if the action has flags;
3. `actions`, if availability changed.

**Speech timing: `at_chunk`.** The index of the reply chunk the action goes with, so a client can start the animation as that chunk starts playing instead of at once. The server picks the chunk whose words best match the action's name, description and note:
- words are compared lower-case, letters only, at least 3 letters, without common words such as "the" or "with", and with a crude stem ("pours", "poured" and "pouring" all count as "pour");
- the chunk sharing the most words wins; on a tie, the earliest;
- it is null when no chunk shares a word, when the reply has a single chunk, and after `action.run`. Null means "now".

With `pour_drink` declared as above (`"Pour {{user}} a cup of tea."`):

```
← {"type":"reply.chunk","message_id":57,"index":0,"text":"You look tired after that long walk.",…}
← {"type":"reply.chunk","message_id":57,"index":1,"text":"Let me make you some tea.",…}
← {"type":"action","name":"pour_drink","message_id":57,"args":{},"at_chunk":1,"role":"main"}
```

The second chunk mentions tea, so a client starts pouring as it plays chunk 1. The action may arrive before that chunk does; a client that has already played it starts the animation at once.

**`action.run {name}`** fires a declared action now, as if the model had picked it: for buttons and tests. A name that isn't declared answers `not_found`; one that isn't available now answers `action_unavailable`.

## Group chats

A chat whose bindings name more than one character is a group chat: every one of them speaks, each as their own binding.

```
→ {"type":"session.start","chat_id":"new","bindings":[
     {"role":"main","character_id":1,"target":"avatar-1"},
     {"role":"side","character_id":2,"target":"avatar-2"}]}
← {"type":"session.started",…,"bindings":[{"role":"main","character_id":1,"target":"avatar-1","name":"Wren"},
                                          {"role":"side","character_id":2,"target":"avatar-2","name":"Ada"}],…}
← {"type":"reply.start","message_id":60,"speaker":"Wren","role":"main","kind":"greeting"}   … the main character greets
→ {"type":"say","text":"Hi Wren, is Ada coming over?"}
← {"type":"reply.start","message_id":62,"speaker":"Wren","role":"main","kind":"reply"}      … chunks, reply.end
← {"type":"reply.start","message_id":63,"speaker":"Ada","role":"side","kind":"follow_up"}  … chunks, reply.end
```

- **The main character** is the first binding's. It greets, its own chat model is used for every reply (Models), `session.started.attitude` and `attitude.set` without a `role` are its, and a `say` event without a `role` is its line.
- **Who answers the user:** the character the user's line names first, by their whole name or its first word ("Ada" for "Ada Lane", but never a word such as "The" or "Captain"). A line of three words or fewer ("And then?") goes to whoever spoke last. Any other line that names nobody goes to the one the model picks, in one short extra request before the reply: who is there, the last few lines and the new one. It may take up to 6 s; without a usable answer, whoever spoke last answers. Meanwhile `state` says `thinking` with whoever spoke last, and again with the one picked if that is someone else. A `react` event's reply goes to the character of its `role`, else of the newest held event's `role`, else to the one the model picks. `continue` and `regenerate` keep the character of the last reply.
- **Follow-ups:** when a reply to the user or to events names another character, that character answers it next, in a turn of kind `follow_up`, once its speech has ended. A follow-up is never followed up, so there is at most one per user line. It doesn't happen while the user is talking (a client's microphone is in the middle of an utterance), and any input, a forced line or held events drop it.
- **Each character speaks in their own voice** (`extensions.parley`), and a reply stops at their sentence limit. `reply.start`, `reply.end` and `state` name the speaker; history messages carry it as `sender`.
- **Stored messages** are role `char`, with the character's name as `sender`.
- **A character never speaks another's lines.** A reply that opens with another character's name ("Wren: …" in Ada's turn) is written again once, before anything of it is sent; if the second one does it too, the name is cut. A name label is never spoken, also after an emotion tag.
- **Each character has their own attitude** toward the user, checked after their own replies and shown in their own turns. Every `attitude` frame says whose it is (`role`, `name`); after `rollback` and `regenerate` every character's comes again.
- **One prompt for the whole group:** every card, then the history with each character's lines labelled by name. Only the end says whose turn it is, so the model's prompt cache holds across speakers. A card's own system prompt, and the usual situation of every card but the main one, are left out.
- **A character deleted** while in someone else's group chat leaves it; the chat goes on. The chat belongs to its main character: deleting that one deletes it, and `lists`' `chats` give it under that character's id.

## Attitude

How the character feels about the user, in one chat. After a reply to something the user said or did, the server asks the model how the character, with this personality, takes it. The same firm order can win one character over and put another off. In a group chat every character has their own, checked after their own replies (Group chats).

```json
{"type": "attitude", "chat_id": 7, "score": 14, "level": "warm", "change": 14, "why": "Sam thanked Wren", "role": "main", "name": "Wren"}
```

- **`score`** runs from -100 to 100. **`level`** is its name: `hostile`, `cold`, `annoyed`, `neutral`, `warm`, `fond` or `devoted`. Use either to pick an animation or a face.
- **`change` and `why`:** the last step and what it was for, in the model's words (an event's own words for an event). They are 0 and "" at the start and after `attitude.set`.
- **When it comes:** after the reply's `reply.end`, usually while it is still being spoken, and only when something changed. `session.started` carries the same four fields as `attitude` (null while the feature is off), and in `attitudes` every character's with its `role` and `name`. It also comes after `regenerate` and `rollback`, which take the effect of what they delete back: one frame for each character.
- **What counts:** the user's lines, and `react` events whose text names the user (`{{user}}`, the user's name, "user" or "player").
- **It shows in the next replies:** the prompt says how the character feels and why, and the character acts on it without announcing it.
- **`attitude.set {score, role?}`** sets it, for a client's own events or to try one out: the main character's, or the one of `role` in a group chat. A chat without a message yet, or a role the chat doesn't have, answers `bad_request`.
- **`change` follows the character's `temperament`** (Characters): the same insult moves a `volatile` one five times as far as a `stoic` one.
- **Per character** (Characters, `attitude`): `wins_over` and `puts_off` (what they like and can't stand, up to 300 characters each) and `attitude_start` (the score a new chat starts at).

## Audio clients

A client is an audio client when its `hello` carries `capabilities.audio: "wav-http"`. While at least one audio client is attached to a chat, that chat's replies are voiced.

- **Chunk order.** The server sends `reply.chunk` frames in index order, each only once its audio is ready. The next chunk is synthesised while the current one plays.
- **Fetching audio.** `audio` is a path on the server: fetch `http://<host>:<port><audio>`. Prefetching the next chunk while one plays is a good idea.
  - Each file is a 16-bit PCM mono WAV, 24 kHz with the default voices.
  - A LIST/INFO chunk may follow the data chunk, so walk the RIFF chunks rather than assume a 44-byte header.
  - Files are kept for a few hours (the server's `PARLEY_KEEP_HOURS`, 4 by default), so fetch them as they come.
- **Playback reports.** Report each voiced chunk as `started` when it begins and `finished` when it ends, or `skipped` if the client didn't play it.
  - Send no report for a chunk whose `audio` is null.
  - The server times reports by their arrival and ignores `t`.
- **End of the turn.** The state stays `speaking` until the last voiced chunk is reported `finished` or `skipped`.
  - If no report comes, the server waits until 3 s past that chunk's expected end. Each chunk is expected to start when it was sent or when the one before it ended, whichever is later.
  - If the last audio client leaves, speaking ends at once.
  - `state` is the authority on when the turn is over; `reply.end` only means generation finished.
- **Heard text.** A chunk counts as heard once it's reported `started` or `finished`.
  - A chunk reported only `skipped` is unheard.
  - An unreported chunk without audio counts as heard when shown. An unreported voiced chunk counts once 3 s past its expected end.
  - Reports that arrive after the turn still correct the stored text.
- **`reply.cancel` can arrive after `reply.end`,** when the reply is interrupted while still being spoken. On it, stop that message's audio at once and drop its queued chunks.
- **If the voice server fails,** the chunk goes out with `audio: null`, and clients get one `notice` with `code: "voice_unavailable"` for that turn. The rest of the reply is text only.

## Models

The server has one model selection, the same for every client, and one model in use (`current`). They differ only while a character's own chat model is in use (Characters, `model`). `models` describes both:

```json
{"type": "models", "current": "gemma-4-12B-it-Q4_K_M", "status": "loading", "progress": 0.4, "error": null,
 "default": "gemma-4-12B-it-Q4_K_M", "selected": "gemma-4-12B-it-Q4_K_M",
 "items": [{"id": "gemma-4-12B-it-Q4_K_M", "size_gb": 7.38, "status": "loading"},
           {"id": "another-model-Q4_K_M", "size_gb": 7.1, "status": "unloaded"}],
 "hold": null}
```

- **`status`:** `loaded` (replies go to `current`), `loading` (`current` is loading; `progress` 0..1 when the backend reports it, else null), `failed` (loading `current` failed; `error` says why) or `none` (no model; `error` says why).
- **`items`:** every model the server can switch to. Each `status` is `loaded`, `loading`, `unloaded` or `failed`. `size_gb` is the file size, or null when the server can't see the file.
- **`default`:** the model loaded at startup when the LLM has none loaded; a model already loaded is kept. The selection is not saved.
- **`selected`:** the server-wide selection: what `model.select` picked, else the model in use at startup. Characters without a model of their own reply with it. A character's own local model can be `current` for its turns; the next reply of a character without one loads `selected` again.
- **Hosted items** carry `"hosted": true` and `"provider"` (openai, anthropic, gemini, moonshot, openrouter, ollama, custom), `size_gb: null`, and status `loaded`, or `unloaded` while a GPU hold pauses an endpoint on this machine. With no provider configured, items are as before. `hold != null` no longer always means replies are paused: when `status` is `loaded` during a hold, a hosted model is answering.
- **`hold`:** null, or `{"by": "trainer", "reason": "Training the voice 'Wren'"}` while the GPU is lent out. See "Lending the GPU" below.
- **When it is sent:** after `lists` on every `hello`, and to every client whenever anything in it changes. Progress updates come at most 4 times a second.

`model.select {model}`:
- An unknown id answers `error` `not_found`. A backend that serves one fixed model answers `models_unsupported` for any other id. Hosted ids (`<provider>:<model>`) are accepted when the provider has a key and the model is in its allowlist; otherwise `not_found` says which. One on this machine's GPU during a hold answers `model_unavailable`.
- The model already loaded (or loading) loads nothing; it becomes `selected`, and the client gets `models` again.
- A hosted model loads and unloads nothing: it becomes `current` with status `loaded`, and the local model stays in memory.
- Otherwise:
  1. every reply in progress, in every chat, is interrupted exactly as by `interrupt` (`reply.cancel`, then state `idle`);
  2. every client gets `models` with `status: "loading"` and the new `current`;
  3. the server unloads the old model and loads the new one;
  4. every client gets `models` with `loaded`, or `failed` and an `error` (also after the load timeout).
- The last selection wins: selecting again while a model loads abandons that load.
- REST does the same: `GET /api/models` (the frame without `type`), and `POST /api/models/select` with `{"model": "<id>"}` (errors as `{"error", "code"}` with HTTP 400, 404, 409 or 503).

**Lending the GPU.** Another job on the same graphics card, such as voice training, can ask the server to unload its model for a while (a GPU hold, through REST; see [ARCHITECTURE.md](ARCHITECTURE.md), Lending the GPU). While the hold lasts:
- every client gets `models` with `status: "none"`, `current: null`, `hold: {by, reason}`, and an `error` that gives the reason, so a client that ignores `hold` still has something to show;
- in-progress replies were interrupted when it began, as for a model switch;
- a reply ends at once with `error` `model_unavailable`, and its `text` gives the reason;
- `model.select` answers `error` `model_unavailable` (REST: HTTP 503);
- when the hold ends, the model it unloaded loads again: `models` with `loading`, then `loaded`, and `hold: null`.

## Characters

`character.get {id}` answers `character` with the editable fields of a card:

```json
{"type": "character", "character": {"id": 1, "name": "Wren", "description": "…", "personality": "…", "scenario": "…",
 "first_mes": "…", "mes_example": "…", "system_prompt": "", "post_history_instructions": "", "creator_notes": "…",
 "tags": ["sfw"], "voice": {"voice": null, "fx": null, "rate": null, "pitch": null, "volume": null, "language": "en"},
 "attitude": {"wins_over": null, "puts_off": null, "attitude_start": null}, "temperament": null}}
```

- **`model`** is the character's own chat model (the card's `extensions.parley.model`), or null for the server's selection. Its replies, action decisions and summaries use it. A local one is loaded when a chat with the character opens and before each of its replies if another model is in use; that switch interrupts replies in progress in other chats first, as `model.select` does. A hosted one loads nothing. If it can't be used (gone from the list, a provider without its key), the chat gets one `notice` (`code: "model_unavailable"`, level warning) and its replies use `selected`.
- **`voice`** comes from the card's `extensions.parley`; a setting that isn't set is null. `voice` is a voice name (from `voices`), `fx` one or more voice effects joined by `+`, `rate` -10..10, `pitch` -12..12 semitones, `volume` 0..100, `language` a language code.
- **`character.update {id, fields}`** is a partial update with the same names. `voice` is itself partial: only the keys sent change, and null removes one. So is `attitude` (Attitude). `temperament` says how emotional the character is: `stoic`, `steady`, `emotional` or `volatile`, or null for what the personality says. `model` is a model id from `models.items`, or null for the server's selection; an id the server doesn't list answers `bad_request`.
  - Text fields are strings of at most 32000 characters (null clears one). `name` must not be empty (at most 100 characters). `tags` is a list of at most 50 strings.
  - Anything else answers `bad_request`, and an unknown `id` answers `not_found`.
  - Every client gets the full `character`, and `lists` too when the name or tags changed.
  - Chats with that character use the new card from their next turn. A voice change applies from the next chunk voiced, even in the middle of a reply.
- **`character.create {fields?, copy_from?}`** makes a new character: blank (named "New character" unless `fields` names it), or a copy of `copy_from` with " (copy)" added to its name. `fields` is applied on top. Every client gets `character` and `lists`.
- **`character.delete {id}`** deletes the character **and all its chats**, for good. Chats with it that are open end first (`session.ended` with a reason); then every client gets `character.deleted {id, name}` and `lists`. An unknown `id` answers `not_found`. REST does the same: `DELETE /api/characters/{id}`.
- **Card files go over REST:** `GET /api/characters/{id}/export` gives a character as a Character Card file (JSON: `spec`, `spec_version`, `data`), and `POST /api/characters` makes a new character from one (JSON, or a PNG card). The answer to the import is the new character; every client gets `lists`.
- **The character library** is a set of default characters that come with the server. An empty server starts with the first one alone. `GET /api/library` lists them: `{"characters": [{"id", "name", "voice", "temperament", "description", "first_mes", "added"}]}`, with `added` true when the server has a character of that name. `POST /api/library/{id}` makes a character from one and answers 201 with it, as the import does; every client gets `lists`. An unknown id answers 404.
- `voices.list` answers `voices`: the voice service's voices and effects, for a voice picker. If it is down or speech is off, the lists are empty and `error` says why.

## Scenarios

A scenario is what a new chat can start from: a setting, flags, keyword lore and a reply profile. It belongs to no character. A new server starts with a few examples, so don't take the list to be empty at first. `scenario.get {id}` answers:

```json
{"type": "scenario", "scenario": {"id": 2, "name": "Rainy afternoon at the café",
 "setting": "Rain drums on the café windows. {{user}} has just come in, soaked.",
 "flags": ["weather.rain"], "lore": [{"keys": ["umbrella"], "text": "The café lends umbrellas from a stand by the door."}],
 "profile": "talkative"}}
```

- **Fields:**
  - `name`: 1–100 characters.
  - `setting`: prompt text, at most 8000 characters. It goes into the prompt's scenario section after the card's own scenario field, with `{{char}}`/`{{user}}` filled in.
  - `flags`: at most 64 flag names. A new chat in the scenario starts with them set (plain flags: no ttl, not exclusive).
  - `lore`: at most 100 entries `{keys, text}`. `keys` is 1–20 words or phrases of at most 100 characters each; `text` is at most 2000 characters. An entry joins the prompt while one of its keys appears in the recent messages, like a card's `character_book` entry. The card's entries come first, then the scenario's, each in its own order.
  - `profile`: `""` (the server's default), `quiet`, `balanced` or `talkative`. A new chat starts with it (Turns).
- **Starting a chat in one:** `session.start {chat_id: "new", scenario_id}`. `session.started` carries `scenario: {id, name}`, or null. The chat keeps its scenario when resumed. `new_chat` starts the next chat in the same scenario, with its flags and profile again.
- **`scenario.create {fields?, copy_from?}`** makes a new scenario: blank (named "New scenario" unless `fields` names it), or a copy of `copy_from` with " (copy)" added to its name. `fields` is applied on top. Every client gets `scenario` and `lists`.
- **`scenario.update {id, fields}`** is a partial update with the same names; null clears `setting`, `flags`, `lore` or `profile`. Every client gets `scenario` and `lists`. Open chats in the scenario use its setting and lore from their next turn. Flags and profile only seed a new chat, so chats already running keep theirs.
- **`scenario.delete {id}`** deletes it. Its chats, open or not, go on without one, keeping their flags and profile. Every client gets `scenario.deleted {id, name}` and `lists`.
- **Errors:** bad fields answer `bad_request`, naming the problem; an unknown `id` (or `copy_from`) answers `not_found`.
- **REST** does the same, and every client gets the same frames:
  - `GET /api/scenarios` → `{"scenarios": [{id, name, created}]}`, sorted by name;
  - `GET /api/scenarios/{id}` → the scenario, as the frame carries it;
  - `POST /api/scenarios` with a JSON object of fields → 201 and the scenario;
  - `PATCH /api/scenarios/{id}` with the fields to change → the scenario;
  - `DELETE /api/scenarios/{id}` → `{"deleted": <id>}`;
  - errors are `{"error", "code"}` with HTTP 400 or 404.

## One-off speech

`tts {text, character_id?, ref?}` speaks one line outside the chat, for example an idle remark, in a character's exact voice. Nothing is stored in any chat.

- **Whose voice:** the character `character_id`; without one, the session's main character; with no session either, the server's default voice.
- **The same pipeline as reply chunks:** the same voice settings, and the same text cleanup: `{{char}}`/`{{user}}` are filled in, emotion tags, markup, `*actions*`, stage directions (`[...]` and the parentheses ARCHITECTURE.md's Speech output lists) and leading speaker labels (`Name:`) are removed. A line with nothing left to speak answers `bad_request`.
- **Limits:** `text` is at most 500 characters. Requests share the server's limit on voice requests in flight with the replies, and run beside the connection's other messages (they don't hold up playback reports).
- **The answer:** `{"type": "tts.audio", "ref": "bark-3", "audio": "/audio/<id>.wav", "duration": 1.8, "text": "Oh, there you are!"}`. Fetch the audio like a chunk's. `ref` is the request's own, so answers can be matched to requests.
- **Errors** carry the request's `ref` (or `"tts"` without one): `voice_unavailable` when the voice service fails or speech is off, `not_found` for an unknown `character_id`.

## Chat history

After every `session.started`, new or resumed, the server sends that chat's latest messages:

```json
{"type": "history", "chat_id": 7, "more": false, "messages": [
  {"id": 31, "role": "char", "sender": "Wren", "text": "Oh, hi there! Come in out of the rain.", "heard_text": null, "created": 1796956460.1},
  {"id": 32, "role": "user", "sender": "User", "text": "Hi! What are you up to?", "heard_text": null, "created": 1796956466.4}]}
```

- **At most 50 messages,** oldest first. `more` says whether older ones exist.
- **`role`:** `user`, `char`, `note`, `narration`, `event` or `system`. `created` is Unix time in seconds.
- **`text`:** for the character's messages and the narrator's (`narration`, sender `Narrator`), display text: emotion tags, markup and speaker labels removed. Other messages are as they were sent, with `{{char}}` and `{{user}}` filled in.
- **`heard_text`:** for a character's or the narrator's message that was cut off, the part the user heard, as display text. It is null when the whole message was heard, and for other roles.
- **Older pages:** `chat.history {chat_id?, before_id?, limit?}` answers `history` with up to `limit` messages (default 50, at most 200) older than `before_id`. Without `chat_id`, it means the session's chat (`no_session` if there is none). An unknown chat answers `not_found`.

## Microphone

Speech input: the client streams its microphone, the server finds the speech in it (voice-activity detection, VAD), transcribes each utterance with Whisper, and treats an accepted one exactly like `say`.

```
→ {"type":"mic.start","rate":48000,"channels":1,"format":"s16le","mode":"open","barge_in":true,"language":"en"}
← {"type":"stt.state","listening":true,"speaking":false}
→ binary frames: 16-bit little-endian mono PCM at 48000 Hz, one every 40-100 ms
← {"type":"stt.state","listening":true,"speaking":true}
← {"type":"stt.partial","text":"Could you water the"}
← {"type":"stt.state","listening":true,"speaking":false}
← {"type":"stt.final","text":"Could you water the ferns, please?","duration":1.63,"accepted":true,"reason":null}
← {"type":"state","state":"thinking","speaker":"Wren"}          the reply, as after `say`
← {"type":"reply.start",…}
→ {"type":"mic.stop"}
← {"type":"stt.state","listening":false,"speaking":false}
```

### The stream

- **`mic.start {rate, channels, format, mode?, barge_in?, language?}`** opens the stream. It needs a session (`no_session`).
  - `rate` is required: the device's native rate, 8000–96000 Hz. The server resamples to 16 kHz itself.
  - `channels` must be 1 and `format` `"s16le"` (those are the defaults). A bad rate, channel count or format answers `bad_request`, and so does a `mode`, `barge_in` or `language` of the wrong kind.
  - `mode`: `open` (the default; the server decides where utterances end) or `ptt` (push-to-talk; the client does).
  - `barge_in`: see Barge-in below. Default false.
  - `language`: the language the user speaks, as a code such as `en` or `zh-cn`. Without it (or with `auto`): the server's `PARLEY_STT_LANGUAGE`, else the character's voice language, else Whisper detects it. A code the model doesn't know is detected instead, and an English-only model (the default) always hears English.
  - The answer is `stt.state {listening: true, speaking: false}`.
  - `stt_unavailable` means this server has no speech input right now: no model, `PARLEY_STT=off`, or the model failed to load. `text` says which.
  - A second `mic.start` restarts the stream with its settings. Speech in progress is dropped without a transcript.
- **Binary frames** carry raw 16-bit little-endian mono PCM at `rate`.
  - Any length works; one every 40–100 ms is right. A frame may end mid-sample, and the server joins the halves.
  - A frame over 256 KB answers `error` `too_large` with `ref` `mic.audio` and is dropped.
  - Binary frames while no stream is open are ignored.
- **`mic.stop {}`** ends the stream. It is answered at once with `stt.state {listening: false, speaking: false}`; the last `stt.final` follows when its transcription is done.
  - open: listening stops, and speech in progress is transcribed (if it passes the guard).
  - ptt: the utterance ends at once and is transcribed, with no wait for silence.
  - Without a stream it answers `no_mic_stream`.
- **The stream ends with the session** (`session.stop`, or the character being deleted): the client gets `stt.state {listening: false, …}`, and a transcription still running is dropped. Switching chats with `session.start` or `new_chat` keeps the stream; later utterances go to the new chat.

### Utterances

- **open:** an utterance starts at the first speech, with about 300 ms of the audio before it, and ends after about 700 ms of silence (`PARLEY_STT_SILENCE_MS`).
- **ptt:** an utterance starts the same way, but silence doesn't end it. `mic.stop` does, or the audio stopping for 2 s (the stream then stays open). Every ptt `mic.stop` gives exactly one `stt.final` for that press, even when nothing was said (`reason: "no_speech"`).
- **Either mode** cuts an utterance at 30 s, transcribes it and carries on.
- **Audio time:** endpointing counts samples, not wall-clock time, so audio sent faster than real time is cut the same way. Only the ptt timeout uses the clock.

### What the server sends

- **`stt.state {listening, speaking}`** on `mic.start`, when the VAD hears speech start and stop, and on `mic.stop` (or when the stream ends with the session).
- **`stt.partial {text}`**: the utterance so far, re-transcribed about every second while the speech goes on. It is best effort and for display only:
  - a round is skipped while the previous one is still running;
  - partials never hold up a final and never arrive after their utterance's final.
- **`stt.final {text, duration, accepted, reason}`**: one per utterance, in order.
  - `duration`: the seconds of speech the VAD heard (pauses not counted).
  - `text`: the transcript; `""` when the utterance was rejected before transcription (`too_short`, or `no_speech` with no speech at all).
  - `accepted: true` comes with `reason: null`, and the text becomes the user's message (below).
  - `accepted: false` says why in `reason`:

| reason | the utterance was dropped because |
|---|---|
| `too_short` | it held less than 0.3 s of speech (`PARLEY_STT_MIN_SPEECH`) |
| `no_speech` | the VAD heard no speech at all (a ptt press with nothing said), or Whisper's no-speech probability was 0.6 or more (`PARLEY_STT_NO_SPEECH`) |
| `low_confidence` | Whisper's average log probability was below -1.0 (`PARLEY_STT_LOGPROB`) |
| `phantom` | it is one of Whisper's well-known hallucinations on silence or noise: "Thank you for watching", "Thanks for watching", "Subtitles by …", "Please subscribe", "you", "[Music]" and the like. Case and punctuation don't matter |
| `empty` | the transcript was empty or only punctuation |
| `backchannel` | a backchannel ("mhm", "yeah") while the character was talking, with `barge_in` on (Barge-in) |

### Accepted speech

An accepted `stt.final` is treated exactly like `say {text}`:
- it is stored as the user's message (its `meta` says `"input": "speech"`), and a reply follows;
- the same rules as typed input apply: a reply in progress is cancelled first and cut back to what the user heard (Turns).

The client must not also send `say` for it.

### Barge-in

`barge_in: true` matters while a reply is in progress or still playing, from its start until `state` goes back to `idle`:
- **Accepted speech interrupts the reply** exactly like `interrupt`: `reply.cancel` with the `heard_text`, the reply stored cut back to it. Then the speech becomes the user's message.
- **Backchannels don't interrupt.** An utterance of at most four words, all of them listener noises ("mhm", "mm-hmm", "uh-huh", "hmm", "yeah", "yes", "ok", "okay", "right", "sure", "oh", "ah" and a few more), gets `stt.final` with `accepted: false, reason: "backchannel"`, and the reply goes on. It counts if a reply was running when the utterance started, when it ended, or when its transcript came back.

With `barge_in` false, every accepted utterance acts like `say`, backchannels included.

The server does no echo cancellation. A client that plays the character through speakers should send silence (zeros) while it plays, unless barge-in is on and its own echo cancellation keeps the character's voice out of the microphone.

### Testing without a model

A server started with `PARLEY_STT=fake` needs no model:
- its VAD is an energy threshold (RMS above -40 dBFS on 30 ms windows);
- every transcript is `"test speech of N.N seconds"`, where N.N is the utterance's speech duration (`duration`, one decimal). Partials are the same, so far.

The guard, the endpointing and barge-in work as with Whisper.

## A minimal session

```
→ {"type":"hello","client":"my-app","version":"1.0","protocol":2,"capabilities":{"audio":"wav-http"}}
← {"type":"welcome","server":"parley-brain","version":"…","protocol":2,"user":"User","features":{"hosted_models":false,"character_models":true,"tts":true,"stt":true,"summary":true,"auto_actions":true}}
← {"type":"lists","characters":[{"id":1,"name":"Wren","tags":[]}],"scenarios":[],"chats":[]}
← {"type":"models","current":"gemma-4-12B-it-Q4_K_M","status":"loaded","progress":null,"error":null,…}
→ {"type":"session.start","chat_id":"new","bindings":[{"role":"main","character_id":1,"target":"avatar-1"}]}
← {"type":"session.started","chat_id":7,"resumed":false,…}
← {"type":"history","chat_id":7,"messages":[],"more":false}
← {"type":"reply.start","message_id":31,"speaker":"Wren","role":"main","kind":"greeting"}
← {"type":"state","state":"speaking","speaker":"Wren"}
← {"type":"reply.chunk","message_id":31,"index":0,"text":"Oh, hi there!","emotion":"happy","audio":"/audio/9f…e1.wav","duration":1.4,"range":[0,13]}
→ {"type":"playback","message_id":31,"chunk":0,"state":"started"}
→ {"type":"playback","message_id":31,"chunk":0,"state":"finished"}
← {"type":"reply.end","message_id":31,…}
← {"type":"state","state":"idle","speaker":"Wren"}
→ {"type":"say","text":"Hi! What are you up to?"}
```

`tools/e2e_turns.py` is a complete client in about 200 lines of Python.
