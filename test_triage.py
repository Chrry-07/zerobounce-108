import unittest
from triage import Patient, load_hubs, route

A, S, C, W = ("AIIMS Bhubaneswar", "SCB Medical College Cuttack",
              "Capital Hospital Bhubaneswar", "Ashwini Hospital Cuttack")
AT_AIIMS, AT_CAP = (20.231, 85.778), (20.261, 85.822)
AT_SCB, AT_CDA = (20.472, 85.890), (20.491, 85.831)
KHORDHA, PIPILI, BHADRAK = (20.18, 85.62), (20.11, 85.83), (21.05, 86.50)
OK = dict(gcs=15, sbp=120, rr=16, spo2=98)

# (name, location, changes to normal vitals, category, hub)
CASES = [
    ("severe head beside Capital", AT_CAP, dict(gcs=6), "head", A),
    ("moderate head beside Capital", AT_CAP, dict(gcs=11), "head", A),
    ("GCS 13 boundary", AT_CAP, dict(gcs=13), "head", A),
    ("GCS 14 is not head", AT_CAP, dict(gcs=14), "minor", C),
    ("unequal pupils", AT_CAP, dict(unequal_pupils=True), "head", A),
    ("unknown GCS", AT_CAP, dict(gcs=None), "head", A),
    ("head with shock", AT_CAP, dict(gcs=8, sbp=70), "head", A),
    ("head near SCB", AT_SCB, dict(gcs=7), "head", S),
    ("head near Ashwini", AT_CDA, dict(gcs=7), "head", W),
    ("head at Khordha", KHORDHA, dict(gcs=9), "head", A),
    ("head at Pipili", PIPILI, dict(gcs=9), "head", A),
    ("head at Bhadrak", BHADRAK, dict(gcs=9), "head", S),
    ("low BP beside Capital", AT_CAP, dict(sbp=80), "unstable", C),
    ("SBP 90 boundary", AT_CAP, dict(sbp=90), "minor", C),
    ("low SpO2", AT_CAP, dict(spo2=85), "unstable", C),
    ("slow breathing", AT_CAP, dict(rr=8), "unstable", C),
    ("fast breathing", AT_CDA, dict(rr=34), "unstable", W),
    ("unstable near AIIMS", AT_AIIMS, dict(sbp=75), "unstable", A),
    ("major beside Capital", AT_CAP, dict(major_injury=True), "major", A),
    ("major near Ashwini takes L1", AT_CDA, dict(major_injury=True), "major", S),
    ("major near SCB", AT_SCB, dict(major_injury=True), "major", S),
    ("major at Khordha", KHORDHA, dict(major_injury=True), "major", A),
    ("minor near AIIMS", AT_AIIMS, {}, "minor", A),
    ("minor near SCB", AT_SCB, {}, "minor", S),
    ("minor near Ashwini", AT_CDA, {}, "minor", W),
]


class Scenarios(unittest.TestCase):
    def test_scenarios(self):
        self.assertEqual(len(CASES), 25)
        for name, (lat, lon), changes, category, hub in CASES:
            with self.subTest(name):
                r = route(Patient(lat, lon, **{**OK, **changes}))
                self.assertEqual((r["category"], r["hub"]), (category, hub))


class Safety(unittest.TestCase):
    def test_head_never_goes_to_partial_hub(self):
        for i in range(21):
            for j in range(21):
                p = Patient(20.0 + i * 0.05, 85.6 + j * 0.05, gcs=8)
                self.assertNotEqual(route(p)["hub"], C)

    def test_no_hubs_are_never_used(self):
        hubs = [dict(h, verified="no") for h in load_hubs()]
        self.assertIsNone(route(Patient(*AT_CAP, **OK), hubs)["hub"])

    def test_bad_gcs_rejected(self):
        with self.assertRaises(ValueError):
            route(Patient(*AT_CAP, gcs=2))


if __name__ == "__main__":
    unittest.main()
