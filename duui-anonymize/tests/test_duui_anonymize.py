from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from collections import defaultdict
from unittest.mock import Mock, patch


SERVICE_DIR = Path(__file__).resolve().parents[1] / "src/main/python"
sys.path.insert(0, str(SERVICE_DIR))

_cwd = Path.cwd()
try:
    os.chdir(SERVICE_DIR)
    import duui_anonymize as service
finally:
    os.chdir(_cwd)

TEXT = "Alice at alice@example.com on Friday."
DEFAULT_ITEMS = [("private_person", "Alice"), ("private_email", "alice@example.com"), ("private_date", "Friday")]


def make_detections(text: str, items: list[tuple[str, str]]) -> list[dict]:
    pos, raw = 0, []
    for label, word in items:
        start = text.index(word, pos)
        pos = start + len(word)
        raw.append({"entity_group": label, "start": start, "end": pos, "word": word})
    return raw


class AnonymizeServiceTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = Mock(side_effect=lambda s: make_detections(s, DEFAULT_ITEMS))
        loader = patch.object(service, "_load_pipeline", return_value=self.pipeline)
        loader.start()
        self.addCleanup(loader.stop)

    def set_detections(self, text: str, items: list[tuple[str, str]]) -> None:
        self.pipeline.side_effect = None
        self.pipeline.return_value = make_detections(text, items)

    def process(self, options: dict, text: str = TEXT):
        return service._process(service.DUUIRequest(text=text, options={"device": "cpu", **options}))

    def test_exclude_labels_modes_and_case_sensitivity(self):
        for opts in [{}, {"exclude_labels": ""}, {"exclude_labels": []}, {"exclude_labels": None},
                     {"exclude_labels": "PRIVATE_EMAIL,email,unknown"}]:
            r = self.process(opts)
            self.assertEqual((r.redacted_text, len(r.detected_spans)),
                             ("[private_person] at [private_email] on [private_date].", 3))

        for excl in [" private_person, private_date,private_person, ",
                     ["private_person", " private_date ", "private_person", ""]]:
            for mode, expected in [("placeholder", "Alice at [private_email] on Friday."), ("remove", "Alice at  on Friday.")]:
                r = self.process({"exclude_labels": excl, "mode": mode})
                span, = r.detected_spans
                self.assertEqual((r.redacted_text, r.text, span.label, TEXT[span.start:span.end]),
                                 (expected, TEXT, "private_email", "alice@example.com"))

        for mode in ("placeholder", "remove"):
            r = self.process({"exclude_labels": "private_person,private_email,private_date", "mode": mode})
            self.assertEqual((r.redacted_text, r.detected_spans), (TEXT, []))

    def test_selection_preserves_surrounding_text_and_offsets(self):
        text = f"Before {TEXT} After"
        r = self.process({"exclude_labels": "private_person,private_date",
                          "selection_begin": 7, "selection_end": 7 + len(TEXT)}, text=text)
        self.pipeline.assert_called_once_with(TEXT)
        span, = r.detected_spans
        self.assertEqual((r.redacted_text, span.start, text[span.start:span.end]),
                         ("Before Alice at [private_email] on Friday. After", text.index("alice@example.com"), "alice@example.com"))

    def test_invalid_options_and_empty_text_skip_detection(self):
        for value in [True, 42, {}, ["private_email", 42]]:
            with self.assertRaisesRegex(ValueError, "exclude_labels must be"):
                self.process({"exclude_labels": value})
        with self.assertRaisesRegex(ValueError, "pseudo_use_nationality must be true or false"):
            self.process({"mode": "pseudo", "pseudo_use_nationality": "maybe"})
        for value in [True, 42, {}, ["name", 42]]:
            with self.assertRaisesRegex(ValueError, "pseudo_types must be"):
                self.process({"mode": "pseudo", "pseudo_types": value})
        for value in ["email", "all,email", ["name", "unknown"]]:
            with self.assertRaisesRegex(ValueError, "Unsupported pseudo_types"):
                self.process({"mode": "pseudo", "pseudo_types": value})
        self.assertEqual(self.process({"mode": "pseudo"}, text="").redacted_text, "")
        self.pipeline.assert_not_called()

    def test_pseudo_names_reuse_titles_and_nationality_toggle(self):
        text = TEXT + " Dr. ALICE returned."
        self.set_detections(text, [*DEFAULT_ITEMS, ("private_person", "Dr. ALICE")])
        nb = Mock(return_value=[{"label": "jordan"}])
        with patch.object(service, "_load_namebert", return_value=nb) as load_nb, \
                patch.object(service.ArabicLatinNameProvider, "first_names", ("Lina",)):
            r = self.process({"mode": "pseudo", "exclude_labels": "private_date"}, text=text)
        load_nb.assert_called_once_with("cpu")
        nb.assert_called_once_with("Alice", top_k=1)
        self.assertEqual(r.redacted_text, "Lina at [private_email] on Friday. Lina returned.")

        for value in (False, "false"):
            with patch.object(service, "_load_namebert") as load_nb:
                r = self.process({"mode": "pseudo", "pseudo_use_nationality": value}, text=text)
                load_nb.assert_not_called()
            first, email, date_span, second = r.detected_spans
            self.assertEqual(service._name_scripts(first.placeholder), {"Latin"})
            self.assertNotEqual(first.placeholder.casefold(), "alice")
            self.assertEqual((second.placeholder, email.placeholder, date_span.placeholder),
                             (first.placeholder, "[private_email]", "[private_date]"))

    def test_fake_name_scripts_and_fallback(self):
        jordan = Mock(return_value=[{"label": "jordan"}])
        prov = service.ArabicLatinNameProvider
        first, last = service._fake_name(jordan, "Ali Abusaleh", "name", "[private_person]")[0].split()
        self.assertTrue(first in prov.first_names and last in prov.last_names)
        self.assertIn(service._fake_name(jordan, "Abusaleh", "last_name", "[last_name]")[0], prov.last_names)
        for pred in (jordan, None):
            ar, _ = service._fake_name(pred, "علي", "first_name", "[first_name]")
            self.assertEqual(service._name_scripts(ar), {"Arabic"})
            self.assertNotEqual(ar, "علي")
        fake = Mock()
        fake.name.return_value = "山田 太郎"
        with patch.object(service, "Faker", return_value=fake):
            self.assertEqual(service._fake_name(Mock(return_value=[{"label": "japan"}]), "Taro Yamada", "name", "[p]")[0], "[p]")

    def test_pseudo_links_full_name_parts_and_requires_uniqueness(self):
        text = "FRANKE is my last name. I live in Frankfurt. My name is Edward Franke. Edward is my first name."
        for first_lbl, last_lbl in (("private_person", "private_person"), ("first_name", "last_name")):
            self.set_detections(text, [(last_lbl, "FRANKE"), ("private_person", "Edward Franke"), (first_lbl, "Edward")])
            faker = Mock(first_name=Mock(side_effect=["Edward", "Edda"]), last_name=Mock(return_value="Heydrich-Haase"))
            with patch.object(service, "Faker", return_value=faker):
                r = self.process({"mode": "pseudo", "pseudo_use_nationality": False}, text=text)
            self.assertEqual(r.redacted_text, "Heydrich-Haase is my last name. I live in Frankfurt. "
                                              "My name is Edda Heydrich-Haase. Edda is my first name.")
        keys = {("name", "edward franke"), ("name", "emma franke"), ("alias", "franke"), ("alias", "edward"),
                ("last_name", "franke"), ("name", "gabriel garcia marquez"), ("last_name", "garcia marquez")}
        self.assertEqual(service._name_part_links(keys), {
            ("alias", "edward"): ("edward franke", "first_name"),
            ("last_name", "garcia marquez"): ("gabriel garcia marquez", "last_name"),
        })

    def test_pseudo_reconciles_name_fragments_across_models(self):
        text = "My name is Robert-James Müller. Robert-James is my first name. Müller is my last name. My username is robert_24."
        cases = {
            "OpenMed/privacy-filter-nemotron": [("first_name", " Robert-J"), ("last_name", "ames Müller"),
                ("user_name", " Robert-"), ("first_name", "James"), ("first_name", " Müller"), ("user_name", " robert_24")],
            "bardsai/eu-pii-anonimization-multilang": [("PERSON_NAME", "Robert-James Müller"),
                ("PERSON_NAME", "Robert"), ("PERSON_NAME", "James"), ("PERSON_NAME", "Müller"), ("user_name", "robert_24")],
        }
        faker = Mock(first_name=Mock(return_value="Edda"), last_name=Mock(return_value="Heydrich-Haase"))
        for model, items in cases.items():
            self.set_detections(text, items)
            with patch.object(service, "Faker", return_value=faker):
                r = self.process({"model": model, "mode": "pseudo", "pseudo_use_nationality": False}, text=text)
            self.assertEqual(r.redacted_text, "My name is Edda Heydrich-Haase. Edda is my first name. "
                                              "Heydrich-Haase is my last name. My username is [user_name].")
            self.assertTrue(all(s.text == text[s.start:s.end].strip() for s in r.detected_spans))

        t2 = "My name is Aleksej Hörle. Aleksej is my first name. Hörle is my last name."
        self.set_detections(t2, [("last_name", " Ale"), ("first_name", "k"), ("user_name", "sej"),
                                 ("last_name", " Hörle"), ("first_name", "Aleksej"), ("first_name", "Hörle")])
        pred = Mock(return_value=[{"label": "germany"}])
        faker2 = Mock(first_name=Mock(return_value="Rolf"), last_name=Mock(return_value="Reiter"))
        with patch.object(service, "_load_namebert", return_value=pred), patch.object(service, "Faker", return_value=faker2):
            r = self.process({"model": "OpenMed/privacy-filter-nemotron", "mode": "pseudo"}, text=t2)
        self.assertEqual(r.redacted_text, "My name is Rolf Reiter. Rolf is my first name. Reiter is my last name.")
        pred.assert_called_once_with("Aleksej Hörle", top_k=1)

    def test_pseudo_dates_merge_labels_modes_and_offset(self):
        text = "Born on March 15, 1990 in Berlin."
        self.set_detections(text, [("private_date", " March 15, 199"), ("private_date", "0")])
        with patch.object(service, "_random_date_offset_days", return_value=-70):
            r = self.process({"mode": "pseudo"}, text=text)
        span, = r.detected_spans
        self.assertEqual((span.text, span.placeholder, r.redacted_text),
                         ("March 15, 1990", "January 4, 1990", "Born on January 4, 1990 in Berlin."))

        self.set_detections(text, [("private_date", "March 15, 1990")])
        with patch.object(service, "_random_date_offset_days", return_value=-70):
            self.assertEqual(self.process({"mode": "pseudo", "exclude_labels": "private_date"}, text=text).redacted_text, text)
        self.assertEqual(self.process({"mode": "placeholder"}, text=text).redacted_text, "Born on [private_date] in Berlin.")

        t2 = "DOB 1990-03-15, visited at 14:30."
        for label in ("private_date", "date", "date_of_birth", "date_time", "DATE_OF_BIRTH"):
            self.set_detections(t2, [(label, "1990-03-15"), ("time", "14:30")])
            with patch.object(service, "_random_date_offset_days", return_value=-70):
                self.assertEqual(self.process({"mode": "pseudo"}, text=t2).redacted_text, "DOB 1990-01-04, visited at [time].")

        offsets = {service._random_date_offset_days() for _ in range(200)}
        self.assertTrue(len(offsets) > 1 and all(o != 0 and o % 7 == 0 and -364 <= o <= 364 for o in offsets))

    def test_pseudo_dates_preserve_intervals_and_document_hints(self):
        cases = [
            (-91, ["12.04.1985", "15. März 2023", "22.03.2023", "05.04.2023", "Mai 2023"],
             ["11.01.1985", "14. Dezember 2022", "21.12.2022", "04.01.2023", "Februar 2023"]),
            (77, ["1985-04-12", "Wednesday, March 15, 2023", "March 22nd, 2023", "04/05/2023", "May 2023"],
             ["1985-06-28", "Wednesday, May 31, 2023", "June 7th, 2023", "06/21/2023", "July 2023"]),
        ]
        for offset, dates, expected in cases:
            text = "; ".join(dates)
            self.set_detections(text, [("private_date", d) for d in dates])
            with patch.object(service, "_random_date_offset_days", return_value=offset):
                self.assertEqual([s.placeholder for s in self.process({"mode": "pseudo"}, text=text).detected_spans], expected)

    def test_pseudo_types_selection(self):
        text = "Alice born on 1990-03-15."
        self.set_detections(text, [("private_person", "Alice"), ("private_date", "1990-03-15")])
        faker = Mock(first_name=Mock(return_value="Lina"))
        with patch.object(service, "Faker", return_value=faker), \
                patch.object(service, "_random_date_offset_days", return_value=-70):
            for opts in [{}, {"pseudo_types": ""}, {"pseudo_types": "all"}, {"pseudo_types": "DATE, name"},
                         {"pseudo_types": ["name", "date"]}]:
                r = self.process({"mode": "pseudo", "pseudo_use_nationality": False, **opts}, text=text)
                self.assertEqual(r.redacted_text, "Lina born on 1990-01-04.")
            r = self.process({"mode": "pseudo", "pseudo_use_nationality": False, "pseudo_types": "name"}, text=text)
            self.assertEqual(r.redacted_text, "Lina born on [private_date].")
            with patch.object(service, "_load_namebert") as load_nb:
                r = self.process({"mode": "pseudo", "pseudo_types": "date"}, text=text)
                load_nb.assert_not_called()
            self.assertEqual(r.redacted_text, "[private_person] born on 1990-01-04.")
            self.assertEqual(self.process({"mode": "placeholder", "pseudo_types": "invalid"}, text=text).redacted_text,
                             "[private_person] born on [private_date].")

    def test_pseudo_long_text_consistent_across_document(self):
        people = [("Xanthe", "Quillfeather"), ("Bodric", "Vantwerp"), ("Ilsabet", "Morrowind"),
                  ("Toralf", "Brindlecombe"), ("Ysolde", "Kettleborne"), ("Ambrus", "Fenwhistle")]
        paras, items = [], []
        for i in range(40):
            (af, al), (bf, bl) = people[i % 6], people[(i * 5 + 1) % 6]
            day = 1 + i % 27
            paras.append(f"Paragraph {i}: {af} {al} wrote to {bf} on {day} May 2024 about the budget. "
                         f"{bl} replied that {af} should check the spreadsheet before the board meeting. " * 3)
            items += [("private_person", f"{af} {al}"), ("private_person", bf), ("private_date", f"{day} May 2024"),
                      ("private_person", bl), ("private_person", af)] * 3
        text = "\n\n".join(paras)
        self.assertGreater(len(text), 15000)
        self.set_detections(text, items)
        with patch.object(service, "_random_date_offset_days", return_value=-70):
            r = self.process({"mode": "pseudo", "pseudo_use_nationality": False}, text=text)

        self.assertEqual(len(r.detected_spans), len(items))
        mapping = defaultdict(set)
        for span in r.detected_spans:
            mapping[text[span.start:span.end]].add(span.placeholder)
        self.assertTrue(all(len(reps) == 1 for reps in mapping.values()), mapping)
        for first, last in people:
            full, = mapping[f"{first} {last}"]
            self.assertEqual(mapping[first], {full.split()[0]})
            self.assertEqual(mapping[last], {full.split()[-1]})
            self.assertNotRegex(r.redacted_text, rf"\b({first}|{last})\b")
        self.assertEqual(mapping["1 May 2024"], {"21 February 2024"})
        self.assertEqual(mapping["27 May 2024"], {"18 March 2024"})
        self.assertEqual(r.redacted_text.count("Paragraph "), 120)


if __name__ == "__main__":
    unittest.main()
