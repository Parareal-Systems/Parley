# When something is wrong

## Look at the four lights

They are at the bottom of the menu on the left. Green means it's working.

<img class="lights" src="/img/status-lights.webp" alt="Four green lights: Server, Model, Voice and Speech input">

| Light | What it's for | If it isn't green |
|---|---|---|
| **Server** | Parley itself | Check that the computer Parley runs on is on, then reload the page. |
| **Model** | Writing replies | *Loading* or *paused*: wait, it comes back by itself. |
| **Voice** | Speaking | You still get replies, but only as text. |
| **Speech input** | Understanding the microphone | Type instead. |

The **Status** page says more about each one. If a light stays red, tell the person who set up Parley what it says there.

## Common questions

### The character doesn't answer

Look at the **Model** light. If it says *loading*, wait a minute. If it says *paused*, a voice is being trained, and a message at the top of the page says so.

### I don't hear anything

1. Check that **Speak replies** is ticked.
2. Check the sound on your device.
3. Look at the **Voice** light.

### The first line takes long to be spoken

Voices that start with `breeze:` take turns with the other voices on the graphics card. The first line after a change can wait up to about 15 seconds; the ones after it are quick.

### Hold to talk doesn't work

- **The button is grey:** start a chat first, then look at the **Speech input** light.
- **A message says the browser can't use the microphone here:** the microphone only works at [some addresses](/talking#speak-instead-of-typing).
- **Nothing is written down:** check that your browser may use the microphone, and hold the button until you have finished speaking.

### My chat is gone

Parley deletes a chat a few hours after you last used it. See [What is kept](/keeping).

### The character says odd things

- Press **Regenerate** for another try, or **Roll back** to take back your last message.
- If it keeps happening, start a new chat, or add a few **Example messages** to the [character](/characters).

### I can't start a training

If the menu has no **Voices**, or the **Build & try** tab no **Train it**, training isn't running on this Parley. The person who set it up can start it.

Otherwise the tab says why. Usually there aren't enough recordings yet, or the computer's memory is in use by something else, such as a game.
