"""Sentence chunker (docs/ARCHITECTURE.md, Speech output). Stdlib only."""
import unittest

import support  # noqa: F401

from parley.chunker import SentenceChunker, display_text, split_text


def stream(text, step=1, **kw):
    """Feed `text` a few characters at a time, as an LLM would; return (chunks, chunker)."""
    c = SentenceChunker(**kw)
    out = []
    for i in range(0, len(text), step):
        out += c.feed(text[i:i + step])
    out += c.flush()
    return out, c


class Splitting(unittest.TestCase):
    def texts(self, text, **kw):
        return [c.text for c in stream(text, **kw)[0]]

    def test_sentences(self):
        self.assertEqual(self.texts("Hello there, how are you today? I am doing fine thanks. And what about you?"),
                         ["Hello there, how are you today?", "I am doing fine thanks.", "And what about you?"])

    def test_short_sentences_merge_with_the_next(self):
        # "I am fine." has 3 words: below the 4-word minimum, so it waits for the next sentence
        self.assertEqual(self.texts("Hello there, how are you today? I am fine. Thanks for asking me that!"),
                         ["Hello there, how are you today?", "I am fine. Thanks for asking me that!"])

    def test_short_first_chunk_waits_for_four_words(self):
        c = SentenceChunker()
        self.assertEqual(c.feed("Oh! "), [])
        chunks = c.feed("That is wonderful news. ")
        self.assertEqual([x.text for x in chunks], ["Oh! That is wonderful news."])

    def test_short_sentence_is_not_merged_into_a_tagged_one(self):
        chunks, _ = stream("Oh! [sad] That is terrible news, truly.")
        self.assertEqual([(c.text, c.emotion) for c in chunks], [("Oh!", None), ("That is terrible news, truly.", "sad")])

    def test_a_sentence_is_released_as_soon_as_it_is_complete(self):
        c = SentenceChunker()
        self.assertEqual(c.feed("This is the first sentence here."), [])     # "." could still be "3.5"
        chunks = c.feed(" And")
        self.assertEqual([x.text for x in chunks], ["This is the first sentence here."])

    def test_newlines_end_a_chunk(self):
        self.assertEqual(self.texts("The first line is here\nThe second line is here too"),
                         ["The first line is here", "The second line is here too"])

    def test_abbreviations_decimals_and_initials(self):
        self.assertEqual(self.texts("Dr. Wren paid 3.50 dollars for it. Then J. R. Wren left the shop."),
                         ["Dr. Wren paid 3.50 dollars for it.", "Then J. R. Wren left the shop."])

    def test_dotted_abbreviations(self):
        self.assertEqual(self.texts("Meet me at 5 p.m. by the old gate. The U.S. office is closed today."),
                         ["Meet me at 5 p.m. by the old gate.", "The U.S. office is closed today."])

    def test_ellipsis_and_exclamations(self):
        self.assertEqual(self.texts("Well… I really think so!!! Do you agree with me?"),
                         ["Well… I really think so!!!", "Do you agree with me?"])

    def test_long_sentences_are_cut_near_max_chars(self):
        text = ("This sentence goes on and on, with clause after clause, and it keeps going without a stop; "
                "it has commas, semicolons and far more words than anyone would say in one breath, because "
                "the model is chatty today and nobody told it to stop talking about the weather.")
        chunks, _ = stream(text, step=3)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(len(c.text), 200)
        self.assertEqual(" ".join(c.text for c in chunks), text)
        self.assertTrue(chunks[0].text.endswith(","))      # cut after a clause, not mid-word

    def test_flush_emits_the_rest(self):
        chunks, _ = stream("No full stop at the end of this one")
        self.assertEqual([c.text for c in chunks], ["No full stop at the end of this one"])
        chunks, _ = stream("Hi!")
        self.assertEqual([c.text for c in chunks], ["Hi!"])

    def test_indexes_count_up(self):
        chunks, _ = stream("One two three four. Five six seven eight. Nine ten eleven twelve.")
        self.assertEqual([c.index for c in chunks], [0, 1, 2])


class TagsAndMarkup(unittest.TestCase):
    def test_leading_emotion_tag(self):
        chunks, _ = stream("[happy] What a lovely day it is! [Sad] But the plants are wilting.")
        self.assertEqual([(c.text, c.emotion) for c in chunks],
                         [("What a lovely day it is!", "happy"), ("But the plants are wilting.", "sad")])

    def test_untagged_chunk_has_no_emotion(self):
        chunks, _ = stream("[happy] What a lovely day it is! The plants are all doing well.")
        self.assertEqual([c.emotion for c in chunks], ["happy", None])

    def test_stray_tags_are_removed(self):
        chunks, _ = stream("I love it [laughs] so very much.")
        self.assertEqual(chunks[0].text, "I love it so very much.")

    def test_tags_of_up_to_three_words(self):
        chunks, _ = stream("You don't have to ask me twice. [laughing softly] I was hoping you'd say that. "
                           "[Voice Breaking] I mean it [half whispering now] so much.")
        self.assertEqual([(c.text, c.emotion) for c in chunks],
                         [("You don't have to ask me twice.", None), ("I was hoping you'd say that.", "laughing"),
                          ("I mean it so much.", "voice")])
        self.assertEqual(display_text("[happy] Hi there, you. [four words in here] Okay."),
                         "Hi there, you. Okay.")    # longer brackets are no tags: directions, dropped

    def test_actions_dropped_emphasis_kept(self):
        chunks, _ = stream("*smiles warmly* It is so good to see you! I *really* missed you so much. "
                           "*She leans in close.* Come here, you.")
        self.assertEqual([c.text for c in chunks],
                         ["It is so good to see you!", "I really missed you so much.", "Come here, you."])

    def test_a_pure_action_is_skipped(self):
        chunks, _ = stream("That is a very fine idea. *nods slowly and walks away*")
        self.assertEqual([c.text for c in chunks], ["That is a very fine idea."])

    def test_bold_and_code(self):
        chunks, _ = stream("This is **very** important, `really` it is.")
        self.assertEqual(chunks[0].text, "This is very important, really it is.")

    def test_tag_after_an_action(self):
        chunks, _ = stream("*grins* [playful] You will never guess what happened.")
        self.assertEqual((chunks[0].text, chunks[0].emotion), ("You will never guess what happened.", "playful"))


class StageDirections(unittest.TestCase):
    def test_bracketed_directions_are_never_spoken(self):
        chunks, _ = stream("[gesture to the wine] Try this one, it is lovely. [happy] Oh, you came after all! "
                           "[She pours two glasses, smiling.] It is from the valley, you know.")
        self.assertEqual([(c.text, c.emotion) for c in chunks],
                         [("Try this one, it is lovely.", None), ("Oh, you came after all!", "happy"),
                          ("It is from the valley, you know.", None)])
        for c in chunks:
            self.assertNotIn("[", c.text)

    def test_a_direction_with_a_full_stop_goes_out_whole(self):
        for step in (1, 3, 1000):
            chunks, _ = stream("That sounds perfect to me. [She stands. Then she walks to the window.] "
                               "Look at the moon tonight.", step=step)
            self.assertEqual([c.text for c in chunks], ["That sounds perfect to me.", "Look at the moon tonight."])

    def test_direction_then_tag(self):
        chunks, _ = stream("[gestures to the wine] [playful] Go on, have a sip of it.")
        self.assertEqual((chunks[0].text, chunks[0].emotion), ("Go on, have a sip of it.", "playful"))

    def test_mid_sentence_direction_and_punctuation(self):
        self.assertEqual(display_text("I love it [laughs a little too loud] . Truly I do."), "I love it. Truly I do.")

    def test_opening_and_whole_parentheses_are_directions(self):
        chunks, _ = stream("(smiling) Here you go, my friend. (She sets the glass down. It clinks.) "
                           "I went there (twice) last summer, honestly.")
        self.assertEqual([c.text for c in chunks],
                         ["Here you go, my friend.", "I went there (twice) last summer, honestly."])

    def test_pronoun_and_ing_parentheses_are_directions(self):
        self.assertEqual(display_text("Try this one (she smiles). Oh (laughing) stop it, you. It works (mostly)."),
                         "Try this one. Oh stop it, you. It works (mostly).")

    def test_underscore_actions(self):
        chunks, _ = stream("_leans closer_ Listen to me now, please. My snake_case_name stays _here_ too.")
        self.assertEqual([c.text for c in chunks], ["Listen to me now, please.", "My snake_case_name stays here too."])

    def test_a_sad_face_does_not_hold_the_sentence(self):
        chunks, _ = stream("Oh no, that is sad :( I am sorry. Tell me more about it, then.", step=2)
        self.assertEqual(len(chunks), 2)

    def test_history_keeps_tags_and_drops_directions(self):
        from parley.chunker import history_text
        self.assertEqual(history_text("[happy] Hi! [gestures to the wine] Try it. [laughs] Go on."),
                         "[happy] Hi! Try it. [laughs] Go on.")
        self.assertEqual(history_text("No directions here."), "No directions here.")

    def test_a_direction_after_a_short_opener_is_never_spoken(self):
        # the opener is too short for a chunk of its own, so the direction lands in the middle of one
        for step in (1, 3, 1000):
            chunks, _ = stream("Tea it is! (Wren stands up, crossing to the kettle.) Do you take milk? "
                               "[happy] Here! (smiling) (softly) Careful, it is hot.", step=step)
            self.assertEqual([(c.text, c.emotion) for c in chunks],
                             [("Tea it is! Do you take milk?", None), ("Here! Careful, it is hot.", "happy")])
        self.assertEqual(display_text("Come in! (Wren opens the door)"), "Come in!")
        self.assertEqual(display_text("I went there (twice) and back. It rained (a lot)."),
                         "I went there (twice) and back. It rained (a lot).")

    def test_history_drops_directions_in_parentheses(self):
        from parley.chunker import history_text
        self.assertEqual(history_text("[happy] Tea it is! (Wren stands up.) Milk? [sad] (sighing) (softly) We are out."),
                         "[happy] Tea it is! Milk? [sad] We are out.")
        self.assertEqual(history_text("(smiling) Hello. (She waves.)\n(Wren sits down) Stay a while."), "Hello.\nStay a while.")
        self.assertEqual(history_text("[happy] (smiling) Hi there."), "[happy] Hi there.")
        self.assertEqual(history_text("I went there (twice), honestly :( Really."), "I went there (twice), honestly :( Really.")
        self.assertEqual(history_text("[happy] (Wren nods.)"), "")     # the prompt then keeps it as it was


class Ranges(unittest.TestCase):
    def test_ranges_point_into_the_raw_text(self):
        raw = "[happy] Hello there, my good friend! [sad] I have some bad news for you."
        chunks, c = stream(raw, step=4)
        self.assertEqual(c.raw, raw)
        self.assertEqual(raw[chunks[0].start:chunks[0].end], "[happy] Hello there, my good friend!")
        self.assertEqual(raw[chunks[1].start:chunks[1].end], "[sad] I have some bad news for you.")
        self.assertEqual(c.emitted_end, len(raw))

    def test_emitted_end_lags_behind_unfinished_text(self):
        c = SentenceChunker()
        c.feed("The first sentence is done. The second one is still")
        self.assertEqual(c.raw[:c.emitted_end], "The first sentence is done.")


class Helpers(unittest.TestCase):
    def test_split_text(self):
        self.assertEqual([c.text for c in split_text("[happy] Oh, hi there! Perfect timing, come in.")],
                         ["Oh, hi there! Perfect timing, come in."])

    def test_display_text(self):
        self.assertEqual(display_text("[happy] Hi. *waves at you* [sad] Oh no."), "Hi. Oh no.")
        self.assertEqual(display_text(""), "")


if __name__ == "__main__":
    unittest.main()


class SpeakerLabels(unittest.TestCase):
    """Models often open a reply with their own name; it must never be spoken or shown."""

    def test_leading_label_is_dropped_and_tag_kept(self):
        for step in (1, 3, 50):
            chunks, _ = stream("Wren: [happy] Oh, hi there! Come in out of the rain, it's pouring.",
                               step=step, speakers=["Wren"])
            self.assertEqual(chunks[0].emotion, "happy")
            self.assertEqual(chunks[0].text, "Oh, hi there!")
            self.assertFalse(any("Wren" in c.text for c in chunks))

    def test_label_variants(self):
        for raw in ("**Wren:** Hello there, how are you today?", "wren : Hello there, how are you today?",
                    "Wren Ashford: Hello there, how are you today?", "  Wren:Hello there, how are you today?"):
            chunks, _ = stream(raw, step=2, speakers=["Wren Ashford", "Wren"])
            self.assertEqual(chunks[0].text, "Hello there, how are you today?", raw)

    def test_label_after_a_line_break(self):
        chunks, _ = stream("Wren: [sad] I miss it.\nWren: [happy] But spring is coming soon enough.",
                           speakers=["Wren"])
        self.assertEqual([c.text for c in chunks], ["I miss it.", "But spring is coming soon enough."])
        self.assertEqual([c.emotion for c in chunks], ["sad", "happy"])

    def test_label_after_an_emotion_tag(self):
        for step in (1, 3, 50):
            chunks, _ = stream("[happy] Wren: Oh, I'm terrible on boats, honestly. [sad] **Wren:** So sorry.",
                               step=step, speakers=["Wren"])
            self.assertEqual([(c.emotion, c.text) for c in chunks],
                             [("happy", "Oh, I'm terrible on boats, honestly."), ("sad", "So sorry.")])
        self.assertEqual(display_text("[nervous] Wren: Oh no.", ["Wren"]), "Oh no.")
        self.assertEqual(display_text("[happy] I told Wren: no.", ["Wren"]), "I told Wren: no.")

    def test_the_name_inside_a_sentence_stays(self):
        chunks, _ = stream("I'm Wren: plant doctor, tea maker and bad pun specialist.", speakers=["Wren"])
        self.assertEqual(chunks[0].text, "I'm Wren: plant doctor, tea maker and bad pun specialist.")

    def test_range_skips_the_label(self):
        raw = "Wren: Hello there, lovely to see you."
        chunks, _ = stream(raw, speakers=["Wren"])
        a, b = chunks[0].start, chunks[0].end
        self.assertEqual(raw[a:b], "Hello there, lovely to see you.")

    def test_no_speakers_changes_nothing(self):
        chunks, _ = stream("Wren: Hello there, lovely to see you.")
        self.assertEqual(chunks[0].text, "Wren: Hello there, lovely to see you.")

    def test_strip_labels(self):
        from parley.chunker import strip_labels
        self.assertEqual(strip_labels("Wren: [happy] Hi.\nWren: Bye now.", ["Wren"]), "[happy] Hi.\nBye now.")
        self.assertEqual(strip_labels("I'm Wren: hi.", ["Wren"]), "I'm Wren: hi.")
        self.assertEqual(strip_labels("Wren: hi.", []), "Wren: hi.")
        self.assertEqual(strip_labels("[happy] Wren: Hi.\n[sad] **Wren:** Bye.", ["Wren"]), "[happy] Hi.\n[sad] Bye.")
        self.assertEqual(strip_labels("[happy] I told Wren: no.", ["Wren"]), "[happy] I told Wren: no.")
