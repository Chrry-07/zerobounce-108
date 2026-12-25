"""Automated tests for ZeroBounce-108 FastAPI backend, persistence, SMS, safety, and audit log."""
import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException
from pydantic import ValidationError

import api


class ApiBackendTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        api.reconfigure_db(Path(self._tmp.name) / "test.db")
        api.ADMIN_TOKEN = ""

    def tearDown(self):
        api.ADMIN_TOKEN = ""
        self._tmp.cleanup()

    def test_health_and_corridor_geofence(self):
        h = api.health()
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["facilities"], 56)
        self.assertEqual(h["corridor_points"], 83)
        with self.assertRaises(HTTPException) as ctx:
            api.recommend_route(api.RouteRequest(lat=28.6139, lon=77.2090, severity="severe", shift="night"))
        self.assertEqual(ctx.exception.status_code, 400)

    def test_all_null_vitals_default_to_safe_head_route(self):
        d = api.triage_and_route(api.TriageRouteRequest(lat=20.5617, lon=85.9859, shift="night"))
        self.assertEqual(d["triage_category"], "head")
        self.assertEqual(d["severity"], "severe")
        self.assertEqual(d["recommendation"]["name"], "SCB Medical College Cuttack")

    def test_heartbeat_persists_across_reload_and_safety_cap(self):
        api.update_heartbeat(api.HeartbeatRequest(hospital_idx=7, reported_capable=1, age_hours=0))
        # Simulate server restart by clearing memory and reloading from SQLite
        api.HEARTBEATS.clear()
        api.load_heartbeats_from_db()
        self.assertIn(7, api.HEARTBEATS)
        cap, conf, _ = api.effective_capability(7, "severe", 1)
        self.assertLessEqual(cap, api.PRIOR["severe"]["PHC"][1])
        self.assertGreater(conf, 0.99)

    def test_optional_admin_token_guards_mutations(self):
        api.ADMIN_TOKEN = "secret-pilot-token"
        with self.assertRaises(HTTPException) as ctx:
            api.update_heartbeat(api.HeartbeatRequest(hospital_idx=0, reported_capable=0, outage_type="ct_down"), x_zb_token=None)
        self.assertEqual(ctx.exception.status_code, 401)
        res = api.update_heartbeat(
            api.HeartbeatRequest(hospital_idx=0, reported_capable=0, outage_type="ct_down"),
            x_zb_token="secret-pilot-token",
        )
        self.assertEqual(res["outage_type"], "ct_down")

    def test_dual_l1_degraded_and_severity_aware_ct_down(self):
        api.update_heartbeat(api.HeartbeatRequest(hospital_idx=0, reported_capable=0, age_hours=0, outage_type="ct_down"))
        # Mild case near AIIMS ignores CT-down outage
        cap, _, note = api.effective_capability(0, "mild", 1)
        self.assertEqual(cap, api.PRIOR["mild"]["L1"][1])
        self.assertIn("unaffected", note.lower())

        api.update_heartbeat(api.HeartbeatRequest(hospital_idx=1, reported_capable=0, age_hours=0, outage_type="closed"))
        d = api.triage_and_route(api.TriageRouteRequest(lat=20.5617, lon=85.9859, shift="night", gcs=8))
        self.assertEqual(d["recommendation"]["name"], "Ashwini Hospital Cuttack")
        self.assertIsNotNone(d["corridor_alert"])

    def test_minor_near_aiims_never_bounces_to_unverified_private_h(self):
        d = api.triage_and_route(
            api.TriageRouteRequest(lat=20.23, lon=85.7779, shift="night", gcs=15, sbp=120, rr=16, spo2=98)
        )
        rec = d["recommendation"]
        # Either stays at verified AIIMS or goes to a verified/public DH/CHC — never unverified private H
        self.assertTrue(rec["verified"] == "yes" or rec["tier"] in ("DH", "CHC"))

    def test_mist_validation_lossless_sms_and_hospital_inbox(self):
        with self.assertRaises(ValidationError):
            api.MistPacketRequest(
                hospital_idx=0, eta_min=-10, severity="severe",
                mechanism="x", injuries="y", signs="z", treatment_given="t",
            )
        with self.assertRaises(ValidationError):
            api.MistPacketRequest(
                hospital_idx=0, eta_min=10, severity="severe",
                mechanism="   ", injuries="Head", signs="GCS 8", treatment_given="Oxygen",
            )

        p1 = api.send_mist_packet(api.MistPacketRequest(
            hospital_idx=0, eta_min=14.2, severity="severe",
            mechanism="Two-wheeler vs truck", injuries="Head, Chest / breathing",
            signs="Response: Pain / none · Blood pressure: Low (<90) · Breathing: Fast · Oxygen (SpO₂): Low (<90)",
            treatment_given="Oxygen, Neck collar",
            gcs=8, sbp=80, rr=34, spo2=85,
        ))
        p2 = api.send_mist_packet(api.MistPacketRequest(
            hospital_idx=1, eta_min=12.0, severity="moderate",
            mechanism="Car collision", injuries="Limb / pelvis",
            signs="Response: Alert · Blood pressure: Normal · Breathing: Normal · Oxygen (SpO₂): Normal",
            treatment_given="None yet",
        ))
        sms = p1["sms_fallback"]
        self.assertLessEqual(len(sms), 160)
        for token in ("G8", "B80", "R34", "O85", "M:2W-TRK", "I:HD,CHST", "T:O2,CLR", "P:CT,SURG,BLD"):
            self.assertIn(token, sms)
        self.assertIn("G15", p2["sms_fallback"])
        self.assertIn("OOK", p2["sms_fallback"])

        # Per-hospital inbox isolation
        aiims_inbox = api.list_mist_packets(hospital_idx=0)
        scb_inbox = api.list_mist_packets(hospital_idx=1)
        self.assertEqual(aiims_inbox["count"], 1)
        self.assertEqual(aiims_inbox["packets"][0]["packet_id"], p1["packet_id"])
        self.assertEqual(scb_inbox["count"], 1)
        self.assertEqual(scb_inbox["packets"][0]["packet_id"], p2["packet_id"])

    def test_decision_audit_and_csv_export(self):
        api.log_decision(api.DecisionRequest(
            action="accepted", recommended_hospital_idx=1, chosen_hospital_idx=1,
            severity="severe", shift="night", corridor_km=70.0, minutes_saved_vs_nearest=48.1,
        ))
        api.log_decision(api.DecisionRequest(
            action="overridden", recommended_hospital_idx=1, chosen_hospital_idx=0,
            severity="severe", shift="night", corridor_km=70.0, minutes_saved_vs_nearest=48.1,
            reason="SCB trauma ICU relocated; family requested AIIMS",
        ))
        audit = api.get_decision_audit()
        self.assertEqual(audit["total_decisions"], 2)
        self.assertEqual(audit["accepted"], 1)
        self.assertEqual(audit["overridden"], 1)
        self.assertEqual(audit["override_rate_pct"], 50.0)
        csv_resp = api.export_decision_audit_csv()
        self.assertIn("overridden", csv_resp.body.decode("utf-8"))
        self.assertIn("SCB trauma ICU relocated", csv_resp.body.decode("utf-8"))

    def test_proofs_includes_upgrade_sensitivity(self):
        proofs = api.get_simulation_proofs()
        self.assertIn("upgrade_sensitivity", proofs)
        probs = [r["assumed_night_prob"] for r in proofs["upgrade_sensitivity"]]
        self.assertEqual(probs, [0.65, 0.8, 0.92])


if __name__ == "__main__":
    unittest.main()
