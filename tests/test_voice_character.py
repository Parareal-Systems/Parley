"""tools/voice_character.py: the parts that need no recording, no model and no Docker. Which words the numbers
get, which voice a name means, and what a model's answers must hold to become a card. Needs the repo, so it
runs on the host (skipped in the image)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import support  # noqa: F401  (makes the brain importable)

from parley.cards import card_view, load_card

TOOLS = Path(__file__).resolve().parent.parent / "tools"
if (TOOLS / "voice_character.py").is_file():
    sys.path.append(str(TOOLS))
    import voice_character as vc

LOW = {"seconds": 20.0, "pitch_hz": 95.0, "pitch_range": 5.0, "melody": 3.5, "endings": -0.5, "speaking": 15.0, "pauses": 6,
       "pause_seconds": 0.9, "pause_share": 0.25, "cut": False, "loudness_swing": 5.0, "brightness": -13.0, "steady_vowels": 0.45,
       "tone_to_noise": 8.0, "tract_cm": 17.5, "words": "The old bridge is closed, so we take the boat.", "words_from": "Whisper",
       "words_seconds": 4.0}
HIGH = {**LOW, "pitch_hz": 270.0, "pitch_range": 10.0, "melody": 9.0, "endings": -4.0, "pause_seconds": 0.3, "pause_share": 0.05,
        "loudness_swing": 14.0, "brightness": -4.0, "steady_vowels": 0.95, "tone_to_noise": 14.0, "tract_cm": 14.5, "words_seconds": 2.0}


class FakeModel:
    """Answers each request with the next thing in `answers[what]`, through the check as the real one does."""

    def __init__(self, **changes):
        self.prompts, self.log = {}, []
        self.answers = {
            "way of talking": [{"language": "English", "manner": "talking", "mood": "calm"}],
            "list of people": [[{"work": f"Stamps the permits for boat number {i} at the harbour office.",
                                 "twist": f"Owes the harbour master {i} jars of jam."} for i in range(6)]],
            "character sheet": [{
                "name": "Wren", "looks": "Wren wears two watches, and both are wrong.", "past": "Wren came for a week in 2009. The ferry was cancelled.",
                "wants": "Wren wants the stamp pad back from Sam.", "habits": "Reads other people's post aloud. Never shuts a door.",
                "likes": "Rowing to the island; the ferry's cook; the bench behind the office.", "dislikes": "The rule about hats. People who whistle. Wet forms.",
                "subject": "Wren always ends up talking about the ferry. When annoyed, Wren gets quieter.", "personality": "Stubborn, exact, fair, vain.",
                "wins_over": "People who wait their turn.", "puts_off": "People who wave at Wren through the glass.", "toward_strangers": "wary",
                "tags": ["Comedy, harbour", "dry"]}],
            "first scene": [{"event": "The stamp pad is gone.", "scenario": "{{char}} looks for the stamp pad. {{user}} is first in the queue.",
                             "first_mes": "[angry] Don't lean on that. *sighs* Is it under your elbow?", "emotion": "neutral"}],
            "check of the first line": [{"about": "the stamp pad", "clear": True, "sensible": True, "same_thing": True, "at_work": True}],
            "example lines": [[{"user": "Busy day?", "char": "Nine boats, one pen.", "emotion": "neutral"}] * 3], **changes}

    def ask(self, what, prompt, schema, seed, check=lambda a: a, tries=4, temperature=1.0):
        self.prompts[what] = prompt
        for answer in self.answers[what]:
            try:
                return check(json.loads(json.dumps(answer)))
            except vc.Unusable as e:
                self.log.append(str(e))
        raise AssertionError(f"{what}: {self.log}")


@unittest.skipUnless((TOOLS / "voice_character.py").is_file(), "needs the repo")
class Words(unittest.TestCase):
    def test_a_low_and_a_high_voice(self):
        low, high = ", ".join(vc.describe(LOW).values()), ", ".join(vc.describe(HIGH).values())
        for part in ("a low man's voice", "hardly any melody", "a slow pace", "long pauses", "the same loudness", "dark", "creaky"):
            self.assertIn(part, low)
        for part in ("a high, bright woman's voice", "leaps", "drop firmly", "a fast pace", "hardly a pause", "nearly whispered", "carries"):
            self.assertIn(part, high)

    def test_the_throat_decides_between_a_low_woman_and_a_light_man(self):
        for tract, who in ((14.8, "woman"), (17.4, "man"), (16.0, "person"), (None, "person")):
            self.assertEqual(vc.speaker({"pitch_hz": 162, "tract_cm": tract}), who)
        self.assertEqual((vc.speaker({"pitch_hz": 100, "tract_cm": 14}), vc.speaker({"pitch_hz": 220})), ("man", "woman"))

    def test_silence_put_in_by_an_editor_is_no_pause(self):
        self.assertNotIn("pauses", vc.describe({**LOW, "cut": True}))

    def test_what_is_missing_is_left_out(self):
        words = vc.describe({**LOW, "melody": None, "endings": None, "loudness_swing": None, "words": ""})
        self.assertEqual(set(words), {"voice", "pauses", "colour", "texture"})

    def test_the_voice_decides_the_temperament(self):
        level, lively = vc.movement(LOW), vc.movement(HIGH)
        self.assertEqual((vc.temperaments(level), vc.temperaments(lively)), (("stoic",), ("emotional", "volatile")))
        self.assertGreater(vc.movement(LOW, "cheerful"), level)
        for moved in range(-4, 5):
            self.assertLessEqual(set(vc.temperaments(moved)), {*vc.TEMPERAMENTS, None})

    def test_syllables(self):
        for text, count in (("", 0), ("Where is the old bridge?", 5), ("décidé", 3), ("你好吗", 3), ("안녕", 2), ("42", 1)):
            self.assertEqual(vc.syllables(text), count, text)


@unittest.skipUnless((TOOLS / "voice_character.py").is_file(), "needs the repo")
class Voices(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.voices = self.dir / "voices"
        (self.voices / "wren" / "model").mkdir(parents=True)
        for path in ("wren.wav", "wren.happy.wav", "wren/model/reference.wav", "../outside.wav"):
            (self.voices / path).write_bytes(b"RIFF")

    def test_names(self):
        for text, file, voice in (("breeze: wren", "wren.wav", "breeze: wren"), ("clone: wren.wav", "wren.wav", "clone: wren.wav"),
                                  ("Wren", "wren.wav", "clone: wren.wav"), ("breeze: wren.happy", "wren.happy.wav", "breeze: wren.happy"),
                                  ("trained: wren", "wren/model/reference.wav", "trained: wren")):
            self.assertEqual(vc.find_voice(text, self.voices), (self.voices / file, voice))

    def test_the_recordings_that_come_with_the_service(self):
        samples = self.dir / "samples"
        samples.mkdir()
        for name in ("Wren.wav", "Wren_Two.wav"):
            (samples / name).write_bytes(b"RIFF")
        for text in ("Wren", "clone: Wren.wav", "clone: wren.wav"):         # the user's own, whatever the capitals
            self.assertEqual(vc.find_voice(text, self.voices, samples), (self.voices / "wren.wav", "clone: wren.wav"))
        self.assertEqual(vc.find_voice("breeze: wren_two", self.voices, samples), (samples / "Wren_Two.wav", "breeze: Wren_Two"))
        self.assertEqual(vc.find_voice("Wren", self.dir / "none", samples)[1], "clone: Wren.wav")

    def test_what_they_say_is_known(self):
        samples = self.dir / "samples"
        samples.mkdir()
        self.assertEqual(vc.known_words(samples / "Wren.wav", samples), "")
        (samples / "credits.json").write_text(json.dumps({"Wren.wav": {"text": "The bridge is closed."}}))
        self.assertEqual(vc.known_words(samples / "Wren.wav", samples), "The bridge is closed.")
        self.assertEqual(vc.known_words(self.voices / "Wren.wav", samples), "")
        self.assertEqual(vc.known_words(samples / "wren_two.wav", samples), "")

    def test_files(self):
        self.assertEqual(vc.find_voice(str(self.voices / "wren.wav"), self.voices)[1], "clone: wren.wav")
        self.assertEqual(vc.find_voice(str(self.dir / "outside.wav"), self.voices)[1], None)

    def test_a_voice_without_a_recording(self):
        for text in ("Claribel Dervla", "openai: alloy", "clone: ../outside.wav", "trained: nobody", "clone: "):
            with self.assertRaises(SystemExit) as caught:
                vc.find_voice(text, self.voices)
            self.assertIn("wren", str(caught.exception))

    def test_the_folder(self):
        env = self.dir / ".env"
        for line, folder in (("PARLEY_VOICE_DIR=/disk/voice", "/disk/voice"), ("export PARLEY_VOICE_DIR='/my disk/voice'  # SSD", "/my disk/voice"),
                             ("PARLEY_VOICE_DIR=/disk/voice # SSD", "/disk/voice"), ("PARLEY_VOICE_DIR=", vc.REPO / "voice"), ("", vc.REPO / "voice")):
            env.write_text(f"OPENAI_API_KEY=secret\n{line}\n")
            self.assertEqual(vc.voice_dir({}, env), Path(folder), line)
        self.assertEqual(vc.voice_dir({"PARLEY_VOICE_DIR": "/shell"}, env), Path("/shell"))
        self.assertEqual(vc.voice_dir({}, self.dir / "none"), vc.REPO / "voice")


@unittest.skipUnless((TOOLS / "voice_character.py").is_file(), "needs the repo")
class Card(unittest.TestCase):
    def write(self, n=LOW, avoid=(), **how):
        self.model = FakeModel(**how.pop("answers", {}))
        return vc.write_card(self.model, n, avoid=avoid, log=self.model.log.append, **how)

    def test_the_brain_takes_it(self):
        fields = self.write(seed=3)
        card = vc.make_card({**fields, "voice": {"voice": "clone: wren.wav"}})
        view = card_view({"id": 1, "card": card})
        self.assertEqual((view["name"], view["temperament"], view["attitude"]["attitude_start"], view["tags"]),
                         ("Wren", "stoic", -15, ["comedy", "harbour", "dry", "sfw"]))
        self.assertIn("{{char}} wears two watches", view["description"])
        self.assertNotIn("Wren", "".join(view[k] for k in ("description", "personality", "scenario", "first_mes", "mes_example")))
        self.assertEqual(view["first_mes"], "Don't lean on that. Is it under your elbow?")       # no tag, no stage direction
        self.assertEqual(view["mes_example"].count("<START>\n{{user}}: Busy day?\n{{char}}: Nine boats, one pen."), 3)
        self.assertEqual(load_card(json.dumps({**vc.export_card(card), "analysis": LOW}).encode())[0]["name"], "Wren")

    def test_the_words_of_the_recording_stay_out_of_it(self):
        self.write()
        asked = self.model.prompts.pop("way of talking")
        self.assertIn(LOW["words"], asked)
        self.assertNotIn("bridge", "".join(self.model.prompts.values()))

    def test_no_name_from_the_recording_the_file_or_the_worn_out_ones(self):
        sheet = FakeModel().answers["character sheet"][0]
        names = [{**sheet, "name": name} for name in ("Robin", "Ada", "Elias", "Wren")]
        fields = self.write({**LOW, "words": "Read by Robin."}, avoid=["AdaSteady_2"], answers={"character sheet": names})
        self.assertEqual(fields["name"], "Wren")
        self.assertEqual(sum("taken" in line for line in self.model.log), 3)
        self.assertEqual(self.write({**LOW, "words": "Read by Robin."}, name="Robin")["name"], "Robin")     # asked for

    def test_a_wish_comes_before_chance(self):
        sheet = {**FakeModel().answers["character sheet"][0], "age": 12}
        fields = self.write(hint="an old wizard", answers={"character sheet": [sheet, {**sheet, "age": 81}]})
        self.assertTrue(fields["description"].startswith("{{char}} is an 81-year-old man."), fields["description"][:60])
        self.assertIn("the character has to be an adult", self.model.log)
        self.assertIn("an old wizard", self.model.prompts["list of people"])

    def test_one_seed_one_character_for_each_voice(self):
        self.write(seed=5)
        first = self.model.prompts
        self.write(seed=5)
        self.assertEqual(self.model.prompts, first)
        self.write(seed=6)
        self.assertNotEqual(self.model.prompts, first)
        self.write(HIGH, seed=5)
        self.assertNotIn(self.model.prompts["list of people"].split("living")[1], first["list of people"])

    def test_another_language(self):
        fields = self.write(answers={"way of talking": [{"language": "German", "manner": "reading aloud", "mood": "calm"}]})
        self.assertEqual(fields["voice"], {"language": "de"})
        self.assertIn("in German", self.model.prompts["first scene"])

    def test_what_the_brain_would_refuse(self):
        fields = self.write()
        for bad in ({"temperament": "furious"}, {"name": " "}, {"attitude": {"wins_over": "x" * 301}}, {"description": "word " * 1500}):
            with self.assertRaises(vc.Unusable):
                vc.make_card({**fields, **bad})

    def test_the_user_is_nobody_from_the_sheet(self):
        scene = FakeModel().answers["first scene"][0]
        lines = ("Move that crate, Sam.", "Sam, is it under your elbow?", "Sam has the pad, or is it under your elbow?")
        fields = self.write(answers={"first scene": [{**scene, "first_mes": line} for line in lines]})
        self.assertEqual(fields["first_mes"], lines[2])
        self.assertEqual(sum("isn't Sam" in line for line in self.model.log), 2)

    def test_the_scene_is_about_the_two_of_them(self):
        scene = FakeModel().answers["first scene"][0]
        scenes = [{**scene, "scenario": "Somebody looks for the stamp pad."}, {**scene, "scenario": "Wren is here and you are late."},
                  {**scene, "scenario": "Wren looks for the stamp pad. Sam is first in the queue."}, scene]
        self.write(answers={"first scene": scenes})
        self.assertEqual(sum("scenario" in line for line in self.model.log), 3)

    def test_a_first_line_that_nobody_understands_is_written_again(self):
        good, scene = FakeModel().answers["check of the first line"][0], FakeModel().answers["first scene"][0]
        lines = [f"Is it under your elbow, number {i}?" for i in range(4)]

        class Reader(FakeModel):                    # finds one thing wrong with the third line, two with the others
            def ask(self, what, prompt, *more, **how):
                if what == "check of the first line":
                    self.answers[what] = [{**good, "clear": False, "sensible": "number 2" in prompt}]
                return super().ask(what, prompt, *more, **how)
        model = Reader(**{"first scene": [{**scene, "first_mes": line} for line in lines]})
        fields = vc.write_card(model, LOW, log=model.log.append)
        self.assertEqual(fields["first_mes"], lines[2])         # after FUSSY tries the best one is taken
        self.assertEqual(sum("wouldn't understand" in line for line in model.log), vc.FUSSY)

    def test_angry_needs_a_reason(self):
        lines = [{"user": "Busy day?", "char": f"Nine boats, {n} pens.", "emotion": "angry"} for n in ("one", "two", "three")]
        fields = self.write(answers={"example lines": [lines]})
        self.assertEqual([("[angry]" in line) for line in fields["mes_example"].split("<START>")[1:]], [False, False, True])

    def test_worn_out_things_are_asked_out_of_it(self):
        sheet = FakeModel().answers["character sheet"][0]
        worn = {**sheet, "habits": "Leaves muddy boots in the hall. Never shuts a door."}
        fields = self.write(answers={"character sheet": [worn, sheet]})
        self.assertNotIn("boots", fields["description"])
        self.assertTrue(any("boots" in line for line in self.model.log))
        self.assertIn("boots", self.write(answers={"character sheet": [worn] * 4})["description"])      # some jobs need them

    def test_a_character_is_named_after_its_voice(self):
        for voice, label in (("breeze: calm_deep", "Calm Deep"), ("clone: wren.wav", "Wren"), ("trained: Wren_JN", "Wren JN"), ("", "")):
            self.assertEqual(vc.voice_label(voice), label)
        line = {"user": "Thank you, Wren.", "char": "Wren: Nine boats, one pen.", "emotion": "neutral"}
        fields = self.write(label="Robin Ashby", answers={"name": [{"words": "", "kind": vc.A_NAME}]})
        self.assertEqual(fields["name"], "Robin Ashby")
        self.assertIn('"Robin Ashby"', self.model.prompts["character sheet"])
        fields = self.write(label="Calm Deep", answers={"name": [{"words": "", "kind": vc.NO_NAME}], "example lines": [[line] * 3]})
        self.assertEqual(fields["name"], "Calm Deep")
        self.assertRegex(fields["description"], r"^\{\{char\}\} is an? \d+-year-old man called Wren, living")
        self.assertIn("{{user}}: Thank you, Wren.\n{{char}}: Nine boats", fields["mes_example"])       # said to Wren, not to Calm Deep
        self.assertEqual(self.write(label="Calm Deep", name="Ada")["name"], "Ada")      # asked for
        self.assertNotIn("name", self.model.prompts)
        self.assertEqual(vc.tidy("Robin waits for Mr Ashby, Robin Ashby says.", "Robin Ashby"), "{{char}} waits for Mr Ashby, {{char}} says.")

    def test_slips_of_the_pen(self):
        lines = [{"user": "Busy day?", "char": "[playful] Wren: Nine boats boats, one pen.", "emotion": "neutral"}] * 3
        fields = self.write(answers={"example lines": [lines]})
        self.assertEqual(fields["mes_example"].count("{{char}}: Nine boats, one pen."), 3)

    def test_people_have_whole_names(self):
        sheet = FakeModel().answers["character sheet"][0]
        for habits, refused in (("T forgets the lead.", True), ("S. tells everybody twice.", True), ("Talks about Y's records.", True),
                                ("Plays a B-flat, wears a T-shirt and eats Grade B eggs.", False)):
            self.write(answers={"character sheet": [{**sheet, "habits": habits}, sheet]})
            self.assertEqual(any("whole names" in line for line in self.model.log), refused, habits)

    def test_the_model_hears_everything_that_was_wrong(self):
        asked, answers = [], iter(["one", "two", "one", "three"])
        model = vc.Model("http://127.0.0.1:1", "wren", log=lambda line: None)
        model.call = lambda path, body: asked.append(body["messages"][0]["content"]) or {"choices": [{"message": {"content": "{}"}}]}

        def check(answer):
            why = next(answers)
            if why != "three":
                raise vc.Unusable(why)
            return why
        self.assertEqual(model.ask("sheet", "Write.", {}, 0, check), "three")
        self.assertEqual([[w for w in ("one", "two") if f"no use: {w}." in text] for text in asked], [[], ["one"], ["one", "two"], ["one", "two"]])


if __name__ == "__main__":
    unittest.main()
