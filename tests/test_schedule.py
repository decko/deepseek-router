"""Schedule logic tests, mirroring the GNOME extension's JS assertions."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from deepseek_router import schedule as S


def t(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def z(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ScheduleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.holidays, cls.meta = S.load_holidays_file()

    def test_bundled_holiday_data(self):
        self.assertIn("2027-02-05", self.holidays)
        self.assertIn("2027-02-13", self.holidays)
        self.assertNotIn("2027-02-14", self.holidays)
        self.assertNotIn("2026-12-25", self.holidays)
        self.assertEqual(self.holidays["2027-01-01"], "New Year's Day")
        self.assertEqual(S.holiday_years(self.holidays), (2026, 2027))
        self.assertEqual(self.meta["updated"], "2026-11-05")

    def test_normal_week(self):
        s = S.get_status(t("2026-12-23T13:36:00Z"), self.holidays)
        self.assertFalse(s.is_peak)
        self.assertEqual(s.reason, "between-windows")
        self.assertEqual(z(s.until), "2026-12-24T01:00:00Z")
        self.assertTrue(s.next_is_peak)
        self.assertEqual(s.remaining_seconds, 41040.0)
        self.assertEqual(z(s.since), "2026-12-23T10:00:00Z")

        s = S.get_status(t("2026-12-24T02:30:00Z"), self.holidays)
        self.assertTrue(s.is_peak)
        self.assertEqual(s.reason, "peak-window")
        self.assertEqual(z(s.since), "2026-12-24T01:00:00Z")
        self.assertEqual(z(s.until), "2026-12-24T04:00:00Z")
        self.assertEqual(s.remaining_seconds, 5400.0)
        self.assertFalse(s.next_is_peak)

        s = S.get_status(t("2026-12-24T04:00:00Z"), self.holidays)
        self.assertFalse(s.is_peak)
        self.assertEqual(s.reason, "between-windows")
        self.assertEqual(z(s.until), "2026-12-24T06:00:00Z")
        self.assertEqual(s.remaining_seconds, 7200.0)

        s = S.get_status(t("2026-12-24T06:00:00Z"), self.holidays)
        self.assertTrue(s.is_peak)
        self.assertEqual(z(s.until), "2026-12-24T10:00:00Z")

        s = S.get_status(t("2026-12-24T10:00:00Z"), self.holidays)
        self.assertFalse(s.is_peak)
        self.assertEqual(z(s.until), "2026-12-25T01:00:00Z")
        self.assertEqual(s.remaining_seconds, 54000.0)

        self.assertTrue(S.get_status(t("2026-12-25T07:00:00Z"), self.holidays).is_peak)

    def test_weekend(self):
        s = S.get_status(t("2026-12-26T02:00:00Z"), self.holidays)
        self.assertFalse(s.is_peak)
        self.assertEqual(s.reason, "weekend")
        self.assertEqual(z(s.until), "2026-12-28T01:00:00Z")
        self.assertEqual(s.remaining_seconds, 169200.0)
        self.assertEqual(z(s.since), "2026-12-25T10:00:00Z")

    def test_chinese_public_holidays(self):
        s = S.get_status(t("2027-01-01T08:00:00Z"), self.holidays)
        self.assertFalse(s.is_peak)
        self.assertEqual(s.reason, "holiday")
        self.assertEqual(s.holiday, "New Year's Day")
        self.assertEqual(z(s.until), "2027-01-04T01:00:00Z")
        self.assertEqual(s.remaining_seconds, 234000.0)
        self.assertEqual(z(s.since), "2026-12-31T10:00:00Z")

        # Make-up working Sunday in China is still a UTC weekend.
        s = S.get_status(t("2027-01-31T02:00:00Z"), self.holidays)
        self.assertFalse(s.is_peak)
        self.assertEqual(s.reason, "weekend")

        self.assertTrue(S.get_status(t("2027-01-04T01:00:00Z"), self.holidays).is_peak)
        self.assertTrue(S.get_status(t("2027-01-04T03:59:59Z"), self.holidays).is_peak)
        self.assertFalse(S.get_status(t("2027-01-04T04:00:00Z"), self.holidays).is_peak)

        self.assertTrue(S.get_status(t("2027-02-04T09:00:00Z"), self.holidays).is_peak)
        s = S.get_status(t("2027-02-05T02:00:00Z"), self.holidays)
        self.assertFalse(s.is_peak)
        self.assertEqual(s.reason, "holiday")
        self.assertEqual(s.holiday, "Spring Festival")
        self.assertEqual(z(s.until), "2027-02-15T01:00:00Z")
        self.assertEqual(s.remaining_seconds, 860400.0)
        self.assertEqual(z(s.since), "2027-02-04T10:00:00Z")

    def test_extra_holidays(self):
        extra = S.build_holidays([], "2028-03-01, 2028-03-02..2028-03-03;2028-04-05")
        self.assertIn("2028-03-01", extra)
        self.assertIn("2028-03-03", extra)
        self.assertIn("2028-04-05", extra)
        self.assertEqual(extra["2028-03-02"], "Custom holiday")
        with self.assertRaises(ValueError):
            S.build_holidays([], "not-a-date")
        with self.assertRaises(ValueError):
            S.parse_iso_date("2026-02-30")
        with self.assertRaises(ValueError):
            S.build_holidays([], "2028-03-03..2028-03-01")

    def test_china_date_conversion(self):
        self.assertEqual(S.iso_date_china(t("2027-01-01T08:00:00Z")), "2027-01-01")
        self.assertEqual(S.iso_date_china(t("2026-12-31T20:00:00Z")), "2027-01-01")


if __name__ == "__main__":
    unittest.main()
