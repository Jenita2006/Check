#!/usr/bin/env python3
"""Headless Playwright E2E test of the SatyaCheck Dashboard."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import uuid
from pathlib import Path

from playwright.sync_api import sync_playwright


def run_e2e(app_url: str, screenshots_dir: Path) -> dict[str, str]:
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    ws_id = f"pw_{uuid.uuid4().hex[:8]}"
    steps: dict[str, str] = {}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        txt_path = tmp_dir / "course_handbook.txt"
        txt_path.write_text(
            "Semester 3 Machine Learning has 60 enrolled students. The AI lab has 20 computers and opens at 8 AM on weekdays.\n",
            encoding="utf-8",
        )
        csv_path = tmp_dir / "enrollments.csv"
        csv_path.write_text(
            "course,semester,enrolled\nML,3,60\nNLP,3,45\n",
            encoding="utf-8",
        )

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1280, "height": 900})
            page = context.new_page()
            page.set_default_timeout(30000)

            page.goto(app_url, wait_until="networkidle")
            page.fill("#ws-input", ws_id)

            # 1. Upload TXT document
            try:
                page.get_by_role("button", name="Sources").click()
                page.set_input_files("#file-upload", str(txt_path))
                page.select_option("#trust-tier", "verified")
                page.get_by_role("button", name="Upload & Index").click()
                page.get_by_text("course_handbook.txt").wait_for(state="visible")
                page.screenshot(path=str(screenshots_dir / "dashboard_sources.png"), full_page=True)
                steps["upload_document"] = "PASS"
            except Exception as exc:
                steps["upload_document"] = f"FAIL ({exc})"

            # 2. Ask a document question -> answer, score, evidence
            try:
                page.get_by_role("button", name="Ask Local Data").click()
                page.fill("#ask-q", "How many students are enrolled in Machine Learning in Semester 3?")
                page.get_by_role("button", name="Ask & Verify").click()
                page.get_by_text("mode: documents").wait_for(state="visible", timeout=60000)
                page.get_by_text("Reliability:").wait_for(state="visible")
                page.locator(".evidence-card").first.wait_for(state="visible")
                body_text = page.locator("body").inner_text()
                assert "60" in body_text, f"Expected 60 in ask answer: {body_text[:400]}"
                page.screenshot(path=str(screenshots_dir / "dashboard_ask_docs.png"), full_page=True)
                steps["ask_document"] = "PASS"
            except Exception as exc:
                steps["ask_document"] = f"FAIL ({exc})"

            # 3. Verify wrong answer -> flagged span & highlighted source
            try:
                page.get_by_role("button", name="Verify & Evidence").click()
                page.fill("#resp-text", "There are 3 students.")
                page.fill(
                    "#src-ctx",
                    "Semester 3. Total students: 60. The lab has 20 computers and opens at 8 AM on weekdays.",
                )
                page.get_by_role("button", name="Verify Response").click()
                page.locator(".flag-item").first.wait_for(state="visible")
                page.locator(".evidence-card.highlight").first.wait_for(state="visible")
                hl_text = page.locator(".evidence-card.highlight").first.inner_text()
                assert "Total students: 60" in hl_text, f"Highlight mismatch: {hl_text}"
                badge_text = page.locator(".card .badge").first.inner_text()
                assert badge_text.strip() in ("REJECT", "HUMAN_REVIEW"), f"Unexpected badge: {badge_text}"
                page.screenshot(path=str(screenshots_dir / "dashboard_verify.png"), full_page=True)
                steps["verify_flagged_span_and_highlight"] = "PASS"
            except Exception as exc:
                steps["verify_flagged_span_and_highlight"] = f"FAIL ({exc})"

            # 4. Approve a review item
            try:
                page.get_by_role("button", name="Review Queue").click()
                page.get_by_placeholder("Reviewer notes...").first.wait_for(state="visible")
                page.get_by_placeholder("Reviewer notes...").first.fill("Confirmed student count error via dashboard E2E")
                page.get_by_role("button", name="Approve").first.click()
                page.locator(".evidence-card .badge", has_text="approved").first.wait_for(state="visible")
                page.screenshot(path=str(screenshots_dir / "dashboard_reviews.png"), full_page=True)
                steps["approve_review"] = "PASS"
            except Exception as exc:
                steps["approve_review"] = f"FAIL ({exc})"

            # 5. Upload CSV & run a SQL question
            try:
                page.get_by_role("button", name="Sources").click()
                page.set_input_files("#file-upload", str(csv_path))
                page.get_by_role("button", name="Upload & Index").click()
                page.get_by_text("enrollments.csv").wait_for(state="visible")

                page.get_by_role("button", name="Ask Local Data").click()
                page.fill("#ask-q", "What is the total enrolled?")
                page.get_by_role("button", name="Ask & Verify").click()
                page.get_by_text("mode: sql").wait_for(state="visible", timeout=30000)
                page.locator("pre", has_text="SELECT").first.wait_for(state="visible")
                assert "105" in page.locator("body").inner_text()
                page.screenshot(path=str(screenshots_dir / "dashboard_sql.png"), full_page=True)
                steps["sql_question"] = "PASS"
            except Exception as exc:
                steps["sql_question"] = f"FAIL ({exc})"

            # 6. Delete all uploaded sources in workspace
            try:
                page.get_by_role("button", name="Sources").click()
                page.get_by_text("Workspace Sources (2)").wait_for(state="visible")
                while page.get_by_role("button", name="Delete").count() > 0:
                    page.get_by_role("button", name="Delete").first.click()
                    page.wait_for_timeout(400)
                page.get_by_text("Workspace Sources (0)").wait_for(state="visible")
                page.screenshot(path=str(screenshots_dir / "dashboard_sources_deleted.png"), full_page=True)
                steps["delete_source"] = "PASS"
            except Exception as exc:
                steps["delete_source"] = f"FAIL ({exc})"

            browser.close()

    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Playwright E2E test for SatyaCheck Dashboard.")
    parser.add_argument("--url", default="http://localhost:5173")
    parser.add_argument("--screenshots-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()

    results = run_e2e(args.url, args.screenshots_dir)
    print(json.dumps(results, indent=2))
    if any(not v.startswith("PASS") for v in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
