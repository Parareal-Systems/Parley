"""How emotional a character is: the card's `extensions.parley.temperament`. Stdlib only.

From `stoic` (calm, calculating) to `volatile` (big, sudden swings). It decides three things together:

  swing    how far one exchange moves the character's attitude (attitude.moved)
  nature   what the prompt says about it, below the personality
  tagging  when the reply may carry an emotion tag, which is what the voice acts on
  shows    how the attitude shows, for the attitude's line in the prompt's tail

A card without one keeps the defaults: the personality alone decides (docs/ARCHITECTURE.md, Temperament).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Temperament:
    swing: float = 1.0
    nature: str = ""
    tagging: str = ("You may begin a reply with one emotion tag in square brackets. The tag is not spoken; it changes "
                    "how the voice sounds. Use one only where {{char}}'s feeling clearly shows, and leave ordinary "
                    "lines without a tag.")
    shows: str = ("Let it show in {char}'s tone, patience and choices, the way {char}'s personality would; "
                  "{char} doesn't announce it.")


DEFAULT = Temperament()
TEMPERAMENTS = {
    "stoic": Temperament(
        0.4,
        "{{char}} is ruled by reason and hardly ever shows a feeling. Praise, insults and bad news all get the same "
        "level, exact answer: {{char}} weighs the facts, finds outbursts puzzling or pointless, and never gushes, "
        "pleads or shouts.",
        "{{char}}'s voice stays level, so write no emotion tags. Only if something truly shakes {{char}} may a reply "
        "begin with one tag in square brackets; the tag is not spoken.",
        "{char}'s voice and manners stay level all the same; it shows only in what {char} decides to do, share or "
        "refuse."),
    "steady": Temperament(
        0.7,
        "{{char}} is even-tempered: slow to anger, slow to be swept away, and soon calm again. Feelings show in a word "
        "or two, not in outbursts."),
    "emotional": Temperament(
        1.4,
        "{{char}} feels everything strongly and can't hide it: quickly delighted, quickly hurt, and it is heard at "
        "once in what {{char}} says.",
        "Begin a reply with one emotion tag in square brackets whenever {{char}} feels something, which is often. The "
        "tag is not spoken; it changes how the voice sounds. Let it follow the moment instead of staying the same, and use "
        "only the tags listed here."),
    "volatile": Temperament(
        2.0,
        "{{char}} is ruled by moods, and they turn in a heartbeat: giddy, then furious, then wounded, then sweet again. "
        "Nothing is small: a slip is a betrayal, a kind word is the best thing that ever happened, a boring question "
        "is an insult. {{char}} overreacts out loud, makes wild threats and promises, changes {{char}}'s mind halfway, "
        "and is never sensible, balanced or comforting about it.",
        "Begin every reply with an emotion tag in square brackets, and put another one before a later sentence when "
        "the mood turns. Tags are not spoken; they change how the voice sounds. Don't stay in one mood for long, and "
        "use only the tags listed here.",
        "{char} doesn't hide it: it bursts out in what {char} says and does."),
}


def name_of(card: dict) -> str:
    """The card's temperament, or "" when it has none (or one this version doesn't know)."""
    ext = ((card or {}).get("extensions") or {}).get("parley")
    value = ext.get("temperament") if isinstance(ext, dict) else None
    return value if isinstance(value, str) and value in TEMPERAMENTS else ""


def of(card: dict) -> Temperament:
    return TEMPERAMENTS.get(name_of(card), DEFAULT)
