#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

import requests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--username", required=True)
    parser.add_argument("--password", required=True)
    parser.add_argument("--report-id", default="NILM_001")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    session = requests.Session()
    ping = session.get(f"{base}/ping", timeout=15)
    login = session.post(
        f"{base}/login",
        data={"username": args.username, "password": args.password},
        timeout=15,
    )
    dashboard = session.get(f"{base}/", timeout=15)
    case = session.get(f"{base}/case/{args.report_id}", timeout=15)
    report = session.get(f"{base}/report-files/{args.report_id}.html", timeout=30)
    checks = {
        "ping": ping.status_code == 200 and ping.json().get("reports") == 200,
        "login": login.status_code == 200 and "严格门槛报告复核队列" in login.text,
        "dashboard": dashboard.status_code == 200
        and "严格门槛报告复核队列" in dashboard.text
        and "DEC 补充状态" in dashboard.text,
        "case": case.status_code == 200
        and (
            "逐 ROI 复核" in case.text
            or "逐 ROI 新增标注" in case.text
            or "本份补充复核已完成并锁定" in case.text
        ),
        "report": report.status_code == 200
        and "九、建议" in report.text
        and "十、病理医生复核意见" not in report.text,
    }
    result = {
        "checks": checks,
        "dashboard_bytes": len(dashboard.content),
        "case_bytes": len(case.content),
        "report_bytes": len(report.content),
        "passed": all(checks.values()),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
