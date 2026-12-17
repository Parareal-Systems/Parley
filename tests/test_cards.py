"""Character Card V1/V2/V3 import from JSON and PNG. Stdlib only.

The PNGs are built here, byte by byte: a 1x1 image plus the card's text chunk.
"""
import base64
import json
import struct
import unittest
import zlib

import support  # noqa: F401

from parley.cards import CardError, card_file_name, export_card, load_card, normalize, png_text_chunks
from parley.seed import DEFAULT_CARD

V2 = {
    "spec": "chara_card_v2", "spec_version": "2.0",
    "data": {"name": "Ada", "description": "{{char}} is a clockmaker.", "personality": "precise",
             "scenario": "", "first_mes": "Hello.", "mes_example": "", "tags": ["test", 3],
             "character_book": {"entries": [{"keys": ["clock"], "content": "Ada's shop is on Gear Street."}]},
             "extensions": {"parley": {"voice": "clone: ada.wav"}}},
}


def chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)


def png(*text_chunks: bytes) -> bytes:
    ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))     # 1x1 RGBA
    idat = chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00\xff"))         # filter byte + one pixel
    return b"\x89PNG\r\n\x1a\n" + ihdr + b"".join(text_chunks) + idat + chunk(b"IEND", b"")


def b64(obj) -> bytes:
    return base64.b64encode(json.dumps(obj).encode("utf-8"))


def text_chunk(keyword: str, payload: bytes) -> bytes:
    return chunk(b"tEXt", keyword.encode("latin-1") + b"\0" + payload)


def itxt_chunk(keyword: str, text: str, compressed=False) -> bytes:
    data = text.encode("utf-8")
    if compressed:
        data = zlib.compress(data)
    return chunk(b"iTXt", keyword.encode() + b"\0" + bytes([1 if compressed else 0, 0]) + b"\0" + b"\0" + data)


class PngCards(unittest.TestCase):
    def test_v2_in_a_text_chunk(self):
        card, source = load_card(png(text_chunk("chara", b64(V2))))
        self.assertEqual(source, "png")
        self.assertEqual(card["name"], "Ada")
        self.assertEqual(card["spec"], "chara_card_v2")
        self.assertEqual(card["description"], "{{char}} is a clockmaker.")
        self.assertEqual(card["extensions"]["parley"]["voice"], "clone: ada.wav")
        self.assertEqual(card["tags"], ["test", "3"])

    def test_ccv3_wins_over_chara(self):
        v3 = {"spec": "chara_card_v3", "spec_version": "3.0",
              "data": {"name": "Ada Three", "nickname": "A3", "assets": [{"type": "icon", "uri": "ccdefault:"}]}}
        card, _ = load_card(png(text_chunk("chara", b64(V2)), text_chunk("ccv3", b64(v3))))
        self.assertEqual(card["name"], "Ada Three")
        self.assertEqual(card["spec"], "chara_card_v3")
        self.assertEqual(card["spec_version"], "3.0")
        self.assertEqual(card["nickname"], "A3")              # V3 extras are kept
        self.assertEqual(card["alternate_greetings"], [])      # missing V2 fields are filled in

    def test_itxt_plain_and_compressed(self):
        for compressed in (False, True):
            card, _ = load_card(png(itxt_chunk("ccv3", b64(V2).decode(), compressed)))
            self.assertEqual(card["name"], "Ada")

    def test_ztxt(self):
        body = b"chara\0\0" + zlib.compress(b64(V2))
        card, _ = load_card(png(chunk(b"zTXt", body)))
        self.assertEqual(card["name"], "Ada")

    def test_unicode_survives(self):
        card = {"spec": "chara_card_v2", "data": {"name": "Zoë 🌿", "description": "naïve café"}}
        loaded, _ = load_card(png(text_chunk("chara", b64(card))))
        self.assertEqual((loaded["name"], loaded["description"]), ("Zoë 🌿", "naïve café"))

    def test_plain_json_payload_is_accepted(self):
        loaded, _ = load_card(png(text_chunk("chara", json.dumps(V2).encode())))
        self.assertEqual(loaded["name"], "Ada")

    def test_other_text_chunks_are_ignored(self):
        chunks = png_text_chunks(png(text_chunk("Software", b"paint"), text_chunk("chara", b64(V2))))
        self.assertEqual(set(chunks), {"Software", "chara"})

    def test_png_without_a_card(self):
        with self.assertRaisesRegex(CardError, "no character card"):
            load_card(png(text_chunk("Comment", b"hello")))

    def test_truncated_png(self):
        data = png(text_chunk("chara", b64(V2)))
        with self.assertRaises(CardError):
            load_card(data[:60])

    def test_bad_base64(self):
        with self.assertRaises(CardError):
            load_card(png(text_chunk("chara", b"!!!not base64 at all!!!")))


class JsonCards(unittest.TestCase):
    def test_v2_json(self):
        card, source = load_card(json.dumps(V2).encode())
        self.assertEqual((card["name"], source), ("Ada", "json"))
        self.assertIsInstance(card["character_book"], dict)

    def test_v1_flat_and_legacy_names(self):
        card = normalize({"char_name": "Old Timer", "char_greeting": "Howdy.", "example_dialogue": "<START>"})
        self.assertEqual((card["name"], card["first_mes"], card["spec"]), ("Old Timer", "Howdy.", "chara_card_v1"))

    def test_bom_and_whitespace(self):
        card, _ = load_card(b"\xef\xbb\xbf" + json.dumps(V2).encode())
        self.assertEqual(card["name"], "Ada")

    def test_types_are_normalised(self):
        card = normalize({"spec": "chara_card_v2", "data": {"name": "  Bo   Bo ", "description": None,
                                                              "alternate_greetings": "not a list",
                                                              "character_book": [], "extensions": "x"}})
        self.assertEqual(card["name"], "Bo Bo")
        self.assertEqual(card["description"], "")
        self.assertEqual(card["alternate_greetings"], [])
        self.assertIsNone(card["character_book"])
        self.assertEqual(card["extensions"], {})

    def test_errors(self):
        for data, pattern in ((b"", "empty"), (b"{not json", "not valid JSON"), (b"[1, 2]", "JSON object"),
                              (json.dumps({"spec": "chara_card_v2", "data": {"name": "  "}}).encode(), "no character name")):
            with self.subTest(data=data[:20]), self.assertRaisesRegex(CardError, pattern):
                load_card(data)

    def test_export_gives_the_same_card_back(self):
        v3 = {"spec": "chara_card_v3", "spec_version": "3.0", "data": {"name": "Wren", "nickname": "Birdie", "assets": []}}
        mine = {"spec": "chara_card_v2", "data": {"name": "Wren", "tags": ["a"], "character_book": {"entries": [{"keys": ["tea"], "content": "x"}]},
                                                 "extensions": {"parley": {"voice": "clone: wren.wav", "model": "m.gguf"}, "other": {"k": 1}}}}
        for source in (V2, v3, mine):
            card = normalize(source)
            out = export_card(card)
            again, kind = load_card(json.dumps(out).encode())
            self.assertEqual((again, kind), (card, "json"))
            self.assertEqual(set(out), {"spec", "spec_version", "data"})
            self.assertNotIn("spec", out["data"])
        self.assertNotIn("character_book", export_card(normalize(v3))["data"])
        old = normalize({"char_name": "Old Timer", "char_greeting": "Howdy."})
        self.assertEqual(export_card(old)["spec"], "chara_card_v2")         # V1 has no card file format of its own
        self.assertEqual(load_card(json.dumps(export_card(old)).encode())[0]["first_mes"], "Howdy.")

    def test_export_file_name(self):
        for name, file in (("Wren", "Wren.json"), ("../a/b: c?", "___a_b_ c_.json"), ("  ", "character.json"), ("Zoë", "Zoë.json")):
            self.assertEqual(card_file_name(name), file)

    def test_the_seed_card_is_valid(self):
        card = normalize(DEFAULT_CARD)
        self.assertEqual(card["name"], "Wren")
        self.assertIn("sfw", card["tags"])


if __name__ == "__main__":
    unittest.main()
