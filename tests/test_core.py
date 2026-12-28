"""Unit tests for Customer Intelligence Studio core modules."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.analytics import (
    compute_cohort_retention,
    compute_dashboard_kpis,
    compute_forecast_by_segment,
    generate_business_insights,
    normalize_uploaded_dataset,
)
from src.auth import authenticate_user, register_user
from src.data_generator import generate_sample_customers
from src.database import (
    DEMO_EMAIL,
    DEMO_PASSWORD,
    create_campaign,
    init_db,
    load_campaigns_df,
    load_customers_df,
    run_safe_sql,
    save_predictions_df,
)
from src.ml_engine import run_churn_pipeline, run_customer_segmentation
from src.recommender import (
    build_executive_report_markdown,
    build_recommendations_table,
    draft_outreach_email,
)


class TestCustomerIntelligenceStudio(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_cis.db"
        init_db(self.db_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_demo_auth_and_registration(self) -> None:
        ok, user, _ = authenticate_user(DEMO_EMAIL, DEMO_PASSWORD, db_path=self.db_path)
        self.assertTrue(ok)
        self.assertIsNotNone(user)
        self.assertEqual(user["email"], DEMO_EMAIL)

        bad_ok, bad_user, _ = authenticate_user(DEMO_EMAIL, "WrongPass1", db_path=self.db_path)
        self.assertFalse(bad_ok)
        self.assertIsNone(bad_user)

        reg_ok, _ = register_user(
            "analyst@acme.io", "Secure123", "Jordan Lee", "Acme Corp", db_path=self.db_path
        )
        self.assertTrue(reg_ok)

        login_ok, new_user, _ = authenticate_user("analyst@acme.io", "Secure123", db_path=self.db_path)
        self.assertTrue(login_ok)
        self.assertEqual(new_user["full_name"], "Jordan Lee")

        dup_ok, _ = register_user("analyst@acme.io", "Secure123", "Jordan Lee", db_path=self.db_path)
        self.assertFalse(dup_ok)

    def test_ml_pipeline_and_segmentation(self) -> None:
        df = generate_sample_customers(n_accounts=285, seed=42)
        bundle = run_churn_pipeline(df)
        self.assertEqual(bundle.mode, "supervised")
        self.assertGreater(bundle.metrics["roc_auc"], 0.75)
        self.assertIn("churn_probability", bundle.scored_df.columns)
        self.assertIn("top_driver", bundle.scored_df.columns)

        seg_df, summary, meta = run_customer_segmentation(bundle.scored_df, n_clusters=4)
        self.assertEqual(meta["k"], 4)
        self.assertEqual(len(summary), 4)
        self.assertIn("predicted_segment", seg_df.columns)

        save_predictions_df(seg_df, db_path=self.db_path)
        sql_res = run_safe_sql("SELECT COUNT(*) AS n FROM predictions", db_path=self.db_path)
        self.assertEqual(int(sql_res.iloc[0]["n"]), 285)

    def test_sql_safety_blocks_dml_and_users(self) -> None:
        with self.assertRaises(ValueError):
            run_safe_sql("DELETE FROM customers", db_path=self.db_path)
        with self.assertRaises(ValueError):
            run_safe_sql("SELECT * FROM users", db_path=self.db_path)
        with self.assertRaises(ValueError):
            run_safe_sql("SELECT * FROM customers; DROP TABLE customers", db_path=self.db_path)

    def test_analytics_recommender_and_campaigns(self) -> None:
        df = load_customers_df(db_path=self.db_path)
        bundle = run_churn_pipeline(df)
        seg_df, seg_summary, _ = run_customer_segmentation(bundle.scored_df, n_clusters=4)
        kpis = compute_dashboard_kpis(seg_df)
        self.assertEqual(kpis["accounts_monitored"], 285)

        cohorts = compute_cohort_retention(seg_df)
        self.assertGreater(len(cohorts), 0)

        forecast = compute_forecast_by_segment(seg_df)
        self.assertEqual(len(forecast), 3)

        insights = generate_business_insights(seg_df, bundle.drivers_df)
        self.assertGreaterEqual(len(insights), 3)

        recs = build_recommendations_table(seg_df, top_n=10)
        self.assertEqual(len(recs), 10)

        email_txt = draft_outreach_email(seg_df.iloc[0])
        self.assertIn("Subject:", email_txt)

        report_md = build_executive_report_markdown(
            kpis, bundle.metrics, bundle.drivers_df, insights, seg_summary, "Alex", "Sample"
        )
        self.assertIn("Executive Report", report_md)

        cid = create_campaign(
            "Test Sprint", "Enterprise", "High", "Email", 10, 500000.0, "Check-in", DEMO_EMAIL, db_path=self.db_path
        )
        self.assertGreater(cid, 0)
        camps = load_campaigns_df(db_path=self.db_path)
        self.assertGreaterEqual(len(camps), 1)

    def test_upload_normalization_unlabeled(self) -> None:
        raw = pd.DataFrame({
            "company": ["Alpha Co", "Beta Inc", "Gamma LLC"],
            "revenue": [50000, 12000, 95000],
            "health": [88, 35, 62],
            "nps": [60, -25, 15],
        })
        cmap = {
            "account_name": "company",
            "arr": "revenue",
            "health_score": "health",
            "nps_score": "nps",
        }
        norm = normalize_uploaded_dataset(raw, cmap)
        self.assertEqual(len(norm), 3)
        bundle = run_churn_pipeline(norm)
        self.assertEqual(bundle.mode, "heuristic")


if __name__ == "__main__":
    unittest.main()
