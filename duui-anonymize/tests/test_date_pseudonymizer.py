from __future__ import annotations

from datetime import date
from pathlib import Path
import sys
import unittest


SERVICE_DIR = Path(__file__).resolve().parents[1] / "src/main/python"
sys.path.insert(0, str(SERVICE_DIR))

from date_pseudonymizer import document_date_hints, shift_date


class ShiftDateTests(unittest.TestCase):
    def test_supported_formats_with_fixed_offset(self) -> None:
        # 1990-03-15 shifted by -70 days (-10 weeks) is 1990-01-04.
        cases = [
            ("1990-03-15", -70, "1990-01-04"),
            ("15.03.1990", -70, "04.01.1990"),
            ("03/15/1990", -70, "01/04/1990"),
            ("15.03.90", -70, "04.01.90"),
            ("March 15, 1990", -70, "January 4, 1990"),
            ("March 15th, 1990", -70, "January 4th, 1990"),
            ("Mar 15 1990", -70, "Jan 4 1990"),
            ("15. März 1990", -70, "4. Januar 1990"),
            ("March 1990", -70, "January 1990"),
            # Ordinal suffix changes across st / nd / rd / th.
            ("March 15th, 1990", 7, "March 22nd, 1990"),
            ("March 15th, 1990", -14, "March 1st, 1990"),
            ("March 10th, 1990", -7, "March 3rd, 1990"),
            # Month-year crossing a year boundary (anchored on the 15th).
            ("March 1990", -91, "December 1989"),
            # Day and month without a year.
            ("March 15", -70, "January 4"),
            # Case preservation for month names.
            ("MARCH 15, 1990", -70, "JANUARY 4, 1990"),
            ("march 15, 1990", -70, "january 4, 1990"),
            ("MAR 15 1990", -70, "JAN 4 1990"),
            # Two-digit year rollover keeps leading zero.
            ("15.12.99", 28, "12.01.00"),
            # Time suffix is preserved unchanged.
            ("15.03.1990 14:30", -70, "04.01.1990 14:30"),
            ("1990-03-15T14:30:00", -70, "1990-01-04T14:30:00"),
            # Numeric day == month is allowed when month is spelled out.
            ("March 3, 2021", -70, "December 23, 2020"),
        ]
        for text, offset, expected in cases:
            with self.subTest(text=text, offset=offset):
                self.assertEqual(shift_date(text, offset), expected)

    def test_year_only_returns_input_unchanged(self) -> None:
        self.assertEqual(shift_date("1990", -70), "1990")
        self.assertEqual(shift_date("2021", 14), "2021")

    def test_unparseable_relative_and_ambiguous_dates_return_none(self) -> None:
        for text in [
            "",
            "   ",
            "yesterday",
            "3 days ago",
            "last year",
            "2 years ago",
            "Friday",
            "Christmas",
            "04/04/2021",
            "04.04.2021",
            "2021-04-04",
            "12:30",
        ]:
            with self.subTest(text=text):
                self.assertIsNone(shift_date(text, -70))

    def test_weekday_name_stays_valid_after_whole_week_shift(self) -> None:
        # 2025-03-03 is a Monday; shifting by -70 days yields 2024-12-23, also a Monday.
        shifted = shift_date("Monday, March 3, 2025", -70)
        self.assertEqual(shifted, "Monday, December 23, 2024")
        self.assertEqual(date(2025, 3, 3).weekday(), 0)
        self.assertEqual(date(2024, 12, 23).weekday(), 0)

    def test_document_date_hints(self) -> None:
        self.assertEqual(document_date_hints(["15. März 2023", "Mai 2023"]), (["de"], None))
        self.assertEqual(document_date_hints(["22.03.2023", "05.04.2023"]), (None, "DMY"))
        self.assertEqual(document_date_hints(["03/22/2023", "04/05/2023"]), (None, "MDY"))
        self.assertEqual(document_date_hints(["12.04.1985"]), (None, "DMY"))
        self.assertEqual(document_date_hints(["08.09.79"]), (None, "DMY"))
        self.assertEqual(document_date_hints(["12/31/23", "01/10/24"]), (None, "MDY"))
        self.assertEqual(document_date_hints(["22.03.2023", "03/22/2023"]), (None, None))
        self.assertEqual(document_date_hints(["22.03.2023", "03.22.2023"]), (None, None))

    def test_shift_date_with_hints_and_fallback(self) -> None:
        self.assertEqual(shift_date("Mai 2023", -91, languages=["de"]), "Februar 2023")
        self.assertEqual(shift_date("05.04.2023", -91, date_order="DMY"), "04.01.2023")
        self.assertEqual(shift_date("08.09.79", 231, date_order="DMY"), "26.04.80")
        # Setting languages=["de"] also yields DMY via PREFER_LOCALE_DATE_ORDER.
        self.assertEqual(shift_date("05.04.2023", -91, languages=["de"]), "04.01.2023")
        # Failed hinted parse falls back to parsing without hints.
        self.assertEqual(shift_date("March 15, 1990", -70, languages=["de"]), "January 4, 1990")


if __name__ == "__main__":
    unittest.main()
