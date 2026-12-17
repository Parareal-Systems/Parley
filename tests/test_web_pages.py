"""The two web pages (studio and Voice Studio): one look, and no loose ends between markup and script."""
import json
import re
import unittest
from pathlib import Path

import support  # noqa: F401  (finds the brain's modules)
from parley.attitude import LEVELS

ROOT = Path(__file__).resolve().parent.parent
STUDIO = ROOT / "services" / "brain" / "web" / "index.html"
VOICE = ROOT / "services" / "voice" / "server" / "web" / "index.html"


def shared(page):
    return page[page.index("/* shared:begin"):page.index("/* shared:end */")]


# Inside the brain image there is no repo around the tests, so no second page to compare with.
@unittest.skipUnless(STUDIO.is_file() and VOICE.is_file(), "needs the whole repo")
class WebPages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.studio = STUDIO.read_text(encoding="utf-8")
        cls.voice = VOICE.read_text(encoding="utf-8")

    def test_shared_styles_are_the_same(self):
        self.assertEqual(shared(self.studio).splitlines(), shared(self.voice).splitlines(),
                         "copy the block between shared:begin and shared:end to the other page")

    def test_the_script_names_only_elements_that_exist(self):
        for name, page in (("studio", self.studio), ("voice", self.voice)):
            ids = set(re.findall(r'\bid="([\w-]+)"', page))
            used = set(re.findall(r'\$\("#([\w-]+)"\)', page))
            self.assertEqual(sorted(used - ids), [], f"{name}: $(\"#…\") without such an id")

    def test_ids_are_unique_in_the_studio(self):
        ids = re.findall(r'\bid="([\w-]+)"', self.studio)
        self.assertEqual(sorted({i for i in ids if ids.count(i) > 1}), [])

    def test_every_page_is_in_the_sidebar(self):
        views = re.findall(r'"(\w+)"', re.search(r"const VIEWS = \[(.*?)\]", self.studio).group(1))
        self.assertEqual(views, re.findall(r'<a href="#\w+" data-view="(\w+)"', self.studio))
        for view in views:
            self.assertIn(f'id="view-{view}"', self.studio)

    def test_what_takes_recordings_waits_for_a_trainer(self):
        """The studio has no upload of recordings, and no way to the page that does, until a trainer runs."""
        main = self.studio[self.studio.index("<nav "):self.studio.index("<dialog")]
        for part in re.findall(r'<a href="#voices"[^>]*>|<section[^>]*>(?=(?:(?!</section>).)*id="vcFile")', main, re.S):
            self.assertTrue(part.endswith(" data-trainer hidden>"), part)
        self.assertEqual(re.findall(r'<a href="#\w+" data-view="(\w+)"[^>]* hidden>', self.studio), ["voices"])
        self.assertIn("""querySelectorAll("[data-trainer]")) el.hidden = !(t && t.running);""", self.studio)

    def test_every_address_on_the_api_page_has_an_example(self):
        rows = re.search(r"const ENDPOINTS = \[(.*?)\n\];", self.studio, re.S).group(1)
        listed = [f"{method} {path}" for method, path in re.findall(r'^    \["([A-Z]+)", "([^"]+)"', rows, re.M)]
        examples = json.loads(re.search(r'id="apExamples">(.*?)</script>', self.studio, re.S).group(1))
        self.assertEqual(listed, list(examples), "ENDPOINTS and apExamples: the same addresses in the same order")
        for key, example in examples.items():
            self.assertIn("frames" if key.startswith("WS") else "res", example, key)

    def test_the_chat_knows_every_level_of_attitude(self):
        tones = re.search(r"const ATT_TONE = \{(.*?)\}", self.studio).group(1)
        self.assertEqual(set(re.findall(r"(\w+):", tones)), {name for _, name, _ in LEVELS})

    def test_questions_are_asked_in_the_pages_own_popups(self):
        for page in (self.studio, self.voice):
            self.assertEqual(re.findall(r"(?<![\w.$])(?:confirm|prompt|alert)\(", page), [])


if __name__ == "__main__":
    unittest.main()
