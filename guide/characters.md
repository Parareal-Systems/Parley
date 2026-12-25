# Characters

The **Characters** page lists everyone you can talk to. **Chat** on a card takes you to the Chat page with that character picked.

![The Characters page with one character, Wren](/img/characters.webp)

With many characters, type a name or a tag under **Find by name or tag**.

## Add a ready-made character

Parley comes with a library of characters. Each is written for a voice that comes with it, and has the same name as that voice.

1. Press **Add from library**.
2. Press **Listen** to hear someone say hello. To find a certain kind of person, type a word such as *pigeon* or *desert* at the top.
3. Press **Add** for everyone you like, then **Done**.

![The character library](/img/library.webp)

They are yours from then on: you can edit or delete them like any other, and add them again from the library.

## Make a character

1. Press **New character**. The form opens with an example already filled in.
2. Give the character a **Name**.
3. Change the texts to fit your character.
4. Pick a **Voice**.
5. Press **Save**.

<img class="small" src="/img/character-edit.webp" alt="The form for editing a character">

You only need a few of the fields:

| Field | What to write |
|---|---|
| **Description** | Who they are: looks, background, how they talk |
| **Personality** | A few words, such as *friendly, curious, a little teasing* |
| **Usual situation** | Where they normally are and what is going on. It counts in every chat with them, and the first message builds on it |
| **How emotional they are** | From *stoic* (calm and calculating) to *volatile* (big, sudden mood swings). Leave it at **as their personality says** if none fits |
| **Wins them over** | What makes them like someone, such as *people who say plainly what they want* |
| **Puts them off** | What they can't stand, such as *being rushed* |
| **First message** | The greeting a new chat starts with |
| **Example messages** | A few lines of conversation that show how they talk |

Leave **Chat model** on **The server's model**, unless this character should always answer with another one. Parley then has to load that model first, which can take a minute.

Leave the fields under **Instructions to the model** as they are, unless you want to experiment.

::: tip Two handy placeholders
Write `{{char}}` for the character's name and `{{user}}` for the person they talk to. Parley fills in the names.
:::

## How they feel about you

Characters remember how you treat them. Be good to them and they warm to you; insult them and they turn cold, and it shows in how they answer. What works depends on who they are: one likes it when you take charge, another needs patience.

Write it down under **What moves them** if you want to be sure, or leave those fields empty and let their personality decide. Each chat starts afresh, with the feeling you pick under **At the start of a chat they feel**.

## How emotional they are

This decides how much they let you see, and hear, of what they feel:

- **stoic:** hardly shows a feeling and weighs the facts. It takes a lot to win them over or to upset them.
- **steady:** even-tempered. Feelings show in a word or two.
- **emotional:** feels strongly, and you hear it at once.
- **volatile:** furious one moment and sweet the next. One remark can turn everything around.

## Change a character

Press **Edit** on the card, change what you like, and press **Save**. Chats you already have with them use the change from the next reply.

To try a variation, press **Save as a copy** instead. The original stays as it was.

## Share a character

- **Export** saves the character as a file. Give it to someone else, or keep it as a backup.
- **Import card** adds a character from such a file. It also takes character cards (PNG or JSON files) made with many other apps.

## Delete a character

Press **Delete** on the card. This also deletes every chat with them and can't be undone, so **Export** the character first if you might want them back.
