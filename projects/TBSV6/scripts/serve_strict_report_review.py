#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import hmac
import html
import io
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
)
from fastapi.staticfiles import StaticFiles


SESSION_COOKIE = "tbsv6_report_reviewer"
SESSION_MAX_AGE = 7 * 24 * 60 * 60
LABELS = ("NILM", "LSIL", "HSIL", "SCC")
CHOICES = ("yes", "partial", "no", "uncertain")
ISSUES = (
    ("inflammatory_cells", "炎症细胞"),
    ("basal_parabasal_cells", "底层/旁基底细胞"),
    ("non_epithelial_cells", "非上皮细胞"),
    ("blur_out_of_focus", "模糊/失焦"),
    ("air_bubble", "气泡"),
    ("overlap", "细胞重叠"),
    ("poor_stain", "染色欠佳"),
    ("positive_cell_missed", "阳性细胞漏选"),
    ("evidence_mismatch", "形态证据错配"),
    ("diagnosis_mismatch", "诊断不一致"),
    ("duplicate_roi", "ROI 重复"),
    ("other", "其他"),
)
ROI_ISSUES = (
    ("none", "未见明显问题"),
    ("inflammatory_cell", "炎症细胞"),
    ("basal_parabasal_cell", "底层/旁基底细胞"),
    ("non_epithelial_cell", "非上皮细胞"),
    ("blur_out_of_focus", "模糊/失焦"),
    ("air_bubble", "气泡"),
    ("overlap", "细胞重叠"),
    ("poor_stain", "染色欠佳"),
    ("wrong_cell_semantics", "细胞语义错误"),
    ("wrong_morphology_evidence", "形态证据错误"),
    ("does_not_support_diagnosis", "不支持目标诊断"),
    ("duplicate_roi", "与其他 ROI 重复"),
    ("other", "其他"),
)
MORPHOLOGY_EVIDENCE = (
    ("high_nc_ratio", "高核浆比"),
    ("hyperchromasia", "核深染"),
    ("coarse_chromatin", "染色质粗糙"),
    ("irregular_nuclear_membrane", "核膜不规则"),
    ("koilocytosis", "挖空细胞改变"),
    ("binucleation_multinucleation", "双核/多核"),
    ("keratinization", "角化"),
    ("tumor_diathesis", "肿瘤性背景"),
    ("other", "其他形态证据"),
)
CONFOUNDERS = (
    ("inflammation", "炎症"),
    ("repair", "修复性改变"),
    ("metaplasia", "化生"),
    ("atrophy", "萎缩"),
    ("mucus_debris", "黏液/碎屑"),
    ("cell_overlap", "细胞重叠"),
    ("out_of_focus", "失焦"),
    ("poor_stain", "染色欠佳"),
    ("non_epithelial", "非上皮结构"),
    ("other", "其他混淆因素"),
)
CORRECTED_CELL_TYPES = (
    ("normal_squamous_epithelial", "正常鳞状上皮细胞"),
    ("normal_glandular_epithelial", "正常腺上皮细胞"),
    ("abnormal_glandular_epithelial", "异常腺上皮细胞"),
    ("koilocyte_lsil", "挖空细胞/LSIL 相关细胞"),
    ("dysplastic_hsil", "异型细胞/HSIL 相关细胞"),
    ("scc", "鳞状细胞癌细胞"),
    ("inflammatory", "炎症细胞"),
    ("basal_parabasal", "底层/旁基底细胞"),
    ("metaplastic_repair", "化生/修复细胞"),
    ("non_epithelial", "非上皮成分"),
    ("unassessable", "无法判读"),
)


def _safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    if not cleaned:
        raise ValueError("empty identifier")
    return cleaned


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _encode_session(username: str, secret: str) -> str:
    expires = int(time.time()) + SESSION_MAX_AGE
    body = f"{username}|{expires}"
    signature = hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()
    return base64.urlsafe_b64encode(f"{body}|{signature}".encode()).decode()


def _decode_session(value: str | None, secret: str, users: dict[str, str]) -> str | None:
    if not value:
        return None
    try:
        decoded = base64.urlsafe_b64decode(value.encode()).decode()
        username, expires_text, signature = decoded.split("|", 2)
        body = f"{username}|{expires_text}"
        expected = hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return None
        if int(expires_text) < int(time.time()) or username not in users:
            return None
        return username
    except (ValueError, UnicodeDecodeError):
        return None


class ReportCatalog:
    def __init__(self, report_dir: Path) -> None:
        manifest_path = report_dir / "manifest.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        reports = payload.get("reports") or []
        if not reports:
            raise RuntimeError(f"No reports found in {manifest_path}")
        self.reports = reports
        self.by_id = {str(row["report_id"]): row for row in reports}
        self.position = {str(row["report_id"]): index for index, row in enumerate(reports)}

    def neighbours(self, report_id: str) -> tuple[str | None, str | None]:
        index = self.position[report_id]
        previous_id = str(self.reports[index - 1]["report_id"]) if index > 0 else None
        next_id = (
            str(self.reports[index + 1]["report_id"])
            if index + 1 < len(self.reports)
            else None
        )
        return previous_id, next_id


class ReviewStore:
    def __init__(self, root: Path, reviewers: tuple[str, ...]) -> None:
        self.root = root
        self.records: dict[str, dict[str, dict[str, Any]]] = {
            reviewer: {} for reviewer in reviewers
        }
        for reviewer in reviewers:
            cases = root / "reviewers" / _safe_id(reviewer) / "cases"
            cases.mkdir(parents=True, exist_ok=True)
            for path in cases.glob("*.json"):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    self.records[reviewer][str(payload["report_id"])] = payload
                except (json.JSONDecodeError, KeyError):
                    continue

    def get(self, reviewer: str, report_id: str) -> dict[str, Any] | None:
        return self.records[reviewer].get(report_id)

    def save(self, reviewer: str, report_id: str, payload: dict[str, Any]) -> None:
        reviewer_root = self.root / "reviewers" / _safe_id(reviewer)
        path = reviewer_root / "cases" / f"{_safe_id(report_id)}.json"
        _atomic_json(path, payload)
        _append_jsonl(reviewer_root / "events.jsonl", payload)
        self.records[reviewer][report_id] = payload


def _select(name: str, value: str, options: tuple[tuple[str, str], ...], required: bool = False) -> str:
    option_html = ["<option value=''>请选择</option>"]
    for key, label in options:
        selected = " selected" if key == value else ""
        option_html.append(
            f"<option value='{html.escape(key)}'{selected}>{html.escape(label)}</option>"
        )
    required_attr = " required" if required else ""
    return f"<select name='{html.escape(name)}'{required_attr}>{''.join(option_html)}</select>"


def _radio_group(name: str, value: str, options: tuple[tuple[str, str], ...]) -> str:
    controls = []
    for key, label in options:
        checked = " checked" if key == value else ""
        controls.append(
            f"<label class='choice'><input type='radio' name='{html.escape(name)}' "
            f"value='{html.escape(key)}'{checked}> {html.escape(label)}</label>"
        )
    return "".join(controls)


def _checkbox_group(
    name: str,
    values: set[str],
    options: tuple[tuple[str, str], ...],
) -> str:
    return "".join(
        f"<label class='choice'><input type='checkbox' name='{html.escape(name)}' "
        f"value='{html.escape(key)}'{' checked' if key in values else ''}> "
        f"{html.escape(label)}</label>"
        for key, label in options
    )


def _option_label(options: tuple[tuple[str, str], ...], value: Any) -> str:
    labels = dict(options)
    return labels.get(str(value), str(value or "-"))


def _page(title: str, body: str, reviewer: str | None = None) -> str:
    account = (
        f"<span class='account'>当前账号：{html.escape(reviewer or '')}</span>"
        f"<a class='link-button' href='/logout'>退出</a>"
        if reviewer
        else ""
    )
    return f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<title>{html.escape(title)}</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f7fa;color:#1f2b3d;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft YaHei',sans-serif}}
a{{color:#0b678a;text-decoration:none}}.topbar{{height:60px;padding:0 24px;background:#14364a;color:white;display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:20}}
.brand{{font-weight:750;font-size:20px}}.account{{font-size:14px;margin-right:12px}}.link-button,.button{{display:inline-flex;align-items:center;justify-content:center;border-radius:8px;border:1px solid #bdd0dc;padding:8px 13px;background:white;color:#23465b;cursor:pointer;font-weight:650}}
.button.primary{{background:#0b789d;border-color:#0b789d;color:#fff}}.button.danger{{background:#a73333;border-color:#a73333;color:#fff}}.container{{max-width:1500px;margin:0 auto;padding:20px}}
.card{{background:white;border:1px solid #d9e3ea;border-radius:12px;box-shadow:0 3px 14px #18384a10;padding:18px}}.toolbar{{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:12px 0}}
.stats{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:14px 0}}.stat{{background:#eaf3f8;border-radius:10px;padding:14px}}.stat b{{display:block;font-size:24px}}.muted{{color:#647487;font-size:13px}}
table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #e3e9ee;padding:10px;text-align:left}}th{{background:#eef5f8;position:sticky;top:60px}}tr:hover{{background:#f6fafc}}.status{{display:inline-block;padding:3px 8px;border-radius:999px;font-size:12px;background:#fff2cf;color:#7b5500}}.status.done{{background:#dcf4e5;color:#17693b}}
input[type=text],input[type=password],input[type=number],textarea,select{{width:100%;border:1px solid #bdccd6;border-radius:7px;padding:9px;font:inherit;background:white}}textarea{{min-height:84px;resize:vertical}}label.field{{display:block;margin:10px 0;font-weight:650}}label.field small{{display:block;font-weight:400;color:#687789}}
.review-layout{{display:grid;grid-template-columns:minmax(0,1fr) 520px;gap:16px;align-items:start}}.report-frame{{width:100%;height:calc(100vh - 100px);border:1px solid #cedbe4;border-radius:10px;background:white}}.review-panel{{position:sticky;top:76px;max-height:calc(100vh - 94px);overflow:auto;padding:1px 3px 4px}}.review-panel>.card+ .card{{margin-top:14px}}.review-panel>.card h2{{margin-top:0}}
.form-section{{border-top:1px solid #e1e8ed;padding-top:12px;margin-top:14px}}.form-section h3{{margin:0 0 9px;font-size:16px;color:#21465d}}.choice{{font-weight:400;margin:4px 10px 4px 0;display:inline-flex;align-items:center;gap:3px}}.choice input{{width:auto}}
.issue-grid{{display:grid;grid-template-columns:1fr 1fr;gap:4px}}.roi-review{{display:grid;grid-template-columns:46px 1fr 1fr;gap:7px;align-items:center;margin:7px 0}}.roi-review b{{text-align:center}}.savebar{{position:sticky;bottom:-18px;background:white;padding:12px 0 4px;display:flex;gap:8px;border-top:1px solid #dde5ea;margin-top:15px}}.message{{font-size:13px;color:#17693b;align-self:center}}
.supplement-note{{background:#e9f6f0;border:1px solid #b9dfcf;border-radius:9px;padding:10px 12px;color:#245c47}}.locked-note{{background:#f3f5f7;border:1px solid #d7dfe5;border-radius:9px;padding:10px 12px;color:#566675}}.roi-supplement{{border:1px solid #dce6ec;border-radius:9px;margin:9px 0;background:#fbfdfe}}.roi-supplement summary{{cursor:pointer;padding:10px 12px;font-weight:700;color:#21465d}}.roi-supplement-body{{border-top:1px solid #e2e9ed;padding:4px 12px 12px}}.required-mark{{color:#a73333}}.button.disabled{{color:#82919b;background:#f1f4f6;border-color:#d8e0e5;cursor:not-allowed}}.status.supplement{{background:#e6e5fb;color:#49418b}}
.login{{max-width:430px;margin:12vh auto}}.pagination{{display:flex;gap:8px;justify-content:flex-end;margin-top:14px}}.empty{{padding:28px;text-align:center;color:#667889}}
@media(max-width:1000px){{.review-layout{{grid-template-columns:1fr}}.review-panel{{position:static;max-height:none}}.report-frame{{height:75vh}}.stats{{grid-template-columns:1fr 1fr}}}}
</style></head><body><header class='topbar'><div class='brand'>TBSV6 病理可解释性复核</div><div>{account}</div></header>{body}</body></html>"""


def _parse_accounts(values: list[str]) -> dict[str, str]:
    accounts: dict[str, str] = {}
    for value in values:
        if ":" not in value:
            raise SystemExit(f"Invalid --login-account value: {value}")
        username, password = value.split(":", 1)
        username = _safe_id(username)
        if not password:
            raise SystemExit(f"Empty password for {username}")
        accounts[username] = password
    if not accounts:
        raise SystemExit("At least one --login-account is required")
    return accounts


def create_app(
    report_dir: Path,
    annotation_dir: Path,
    accounts: dict[str, str],
    session_secret: str,
) -> FastAPI:
    report_dir = report_dir.resolve()
    annotation_dir = annotation_dir.resolve()
    catalog = ReportCatalog(report_dir)
    store = ReviewStore(annotation_dir, tuple(accounts))
    supplement_store = ReviewStore(annotation_dir / "supplements", tuple(accounts))
    app = FastAPI(title="TBSV6 strict report review", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def authentication(request: Request, call_next):
        path = request.url.path
        if path in {"/login", "/ping", "/favicon.ico"}:
            return await call_next(request)
        reviewer = _decode_session(request.cookies.get(SESSION_COOKIE), session_secret, accounts)
        if reviewer is None:
            if path.startswith("/api/") or path.startswith("/export/"):
                return JSONResponse({"detail": "login required"}, status_code=401)
            return RedirectResponse("/login", status_code=303)
        request.state.reviewer = reviewer
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        if path.startswith("/report-files/"):
            response.headers["Cache-Control"] = "private, max-age=3600"
        else:
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/ping")
    def ping() -> dict[str, Any]:
        return {
            "message": "PONG",
            "reports": len(catalog.reports),
            "reviewers": len(accounts),
            "listen": "0.0.0.0:8080",
        }

    @app.get("/login", response_class=HTMLResponse)
    def login_page(error: str = "") -> str:
        error_html = f"<p style='color:#a73333'>{html.escape(error)}</p>" if error else ""
        body = f"""<main class='login card'><h1>医生登录</h1><p class='muted'>两位医生的复核结果独立保存。</p>{error_html}
        <form method='post' action='/login'><label class='field'>账号<input name='username' autocomplete='username' required></label>
        <label class='field'>密码<input type='password' name='password' autocomplete='current-password' required></label>
        <button class='button primary' type='submit'>登录复核平台</button></form></main>"""
        return _page("医生登录", body)

    @app.post("/login", response_class=HTMLResponse)
    async def login(request: Request):
        form = await request.form()
        username = str(form.get("username") or "")
        password = str(form.get("password") or "")
        expected = accounts.get(username)
        if expected is None or not hmac.compare_digest(password, expected):
            return HTMLResponse(login_page("账号或密码错误"), status_code=401)
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(
            SESSION_COOKIE,
            _encode_session(username, session_secret),
            max_age=SESSION_MAX_AGE,
            httponly=True,
            samesite="strict",
        )
        return response

    @app.get("/logout")
    def logout() -> RedirectResponse:
        response = RedirectResponse("/login", status_code=303)
        response.delete_cookie(SESSION_COOKIE)
        return response

    @app.get("/", response_class=HTMLResponse)
    def index(
        request: Request,
        label: str = "",
        status: str = "",
        supplement_status: str = "",
        q: str = "",
        page: int = 1,
    ) -> str:
        reviewer = request.state.reviewer
        rows = list(catalog.reports)
        if label in LABELS:
            rows = [row for row in rows if row["label"] == label]
        if q:
            query = q.strip().lower()
            rows = [row for row in rows if query in str(row["report_id"]).lower()]
        if status == "done":
            rows = [row for row in rows if store.get(reviewer, str(row["report_id"]))]
        elif status == "pending":
            rows = [row for row in rows if not store.get(reviewer, str(row["report_id"]))]
        if supplement_status == "done":
            rows = [
                row
                for row in rows
                if supplement_store.get(reviewer, str(row["report_id"]))
            ]
        elif supplement_status == "pending":
            rows = [
                row
                for row in rows
                if not supplement_store.get(reviewer, str(row["report_id"]))
            ]
        catalog_ids = set(catalog.by_id)
        completed = sum(report_id in catalog_ids for report_id in store.records[reviewer])
        supplement_completed = sum(
            report_id in catalog_ids for report_id in supplement_store.records[reviewer]
        )
        per_page = 25
        page_count = max(1, math.ceil(len(rows) / per_page))
        page = min(max(1, page), page_count)
        visible = rows[(page - 1) * per_page : page * per_page]
        table_rows = []
        for row in visible:
            report_id = str(row["report_id"])
            review = store.get(reviewer, report_id)
            supplement = supplement_store.get(reviewer, report_id)
            state = "已复核" if review else "未复核"
            state_class = "done" if review else ""
            conclusion = html.escape(str((review or {}).get("review_conclusion", "")))
            if supplement:
                supplement_html = "<span class='status supplement'>补充已完成</span>"
                action = (
                    f"<a class='button' href='/case/{quote(report_id)}'>查看或修改</a>"
                )
                report_link = f"/case/{quote(report_id)}"
            elif review:
                supplement_html = "<span class='status'>待补充</span>"
                action = (
                    f"<a class='button primary' href='/case/{quote(report_id)}'>填写补充复核内容</a>"
                )
                report_link = f"/case/{quote(report_id)}"
            else:
                supplement_html = "<span class='status'>待补充（先完成原复核）</span>"
                action = f"<a class='button' href='/case/{quote(report_id)}'>进入本报告复核</a>"
                report_link = f"/case/{quote(report_id)}"
            table_rows.append(
                f"<tr><td><a href='{report_link}'>{html.escape(report_id)}</a></td>"
                f"<td>{html.escape(str(row['label']))}</td><td>{float(row['confidence']):.4f}</td>"
                f"<td><span class='status {state_class}'>{state}</span></td><td>{conclusion or '-'}</td>"
                f"<td>{supplement_html}</td><td>{action}</td></tr>"
            )
        filters = "".join(
            f"<a class='button' href='/?label={name}'>{name}</a>" for name in LABELS
        )
        previous_link = f"<a class='button' href='/?label={quote(label)}&status={quote(status)}&supplement_status={quote(supplement_status)}&q={quote(q)}&page={page-1}'>上一页</a>" if page > 1 else ""
        next_link = f"<a class='button' href='/?label={quote(label)}&status={quote(status)}&supplement_status={quote(supplement_status)}&q={quote(q)}&page={page+1}'>下一页</a>" if page < page_count else ""
        body = f"""<main class='container'><section class='card'><h1>严格门槛报告复核队列</h1>
        <p class='supplement-note'>沿用原来的 200 份报告。原复核与补充复核分别保存；已完成记录仍可修改，字段变化后自动保存并覆盖当前记录。</p>
        <div class='stats'><div class='stat'><span>报告总数</span><b>{len(catalog.reports)}</b></div><div class='stat'><span>原复核已完成</span><b>{completed}</b></div><div class='stat'><span>原复核待完成</span><b>{len(catalog.reports)-completed}</b></div><div class='stat'><span>补充复核已完成</span><b>{supplement_completed}</b></div><div class='stat'><span>补充复核待完成</span><b>{len(catalog.reports)-supplement_completed}</b></div></div>
        <div class='toolbar'><a class='button primary' href='/'>全部</a>{filters}<a class='button' href='/?status=pending'>原复核待完成</a><a class='button' href='/?status=done'>原复核已完成</a><a class='button' href='/?supplement_status=pending'>DEC 待补充</a><a class='button' href='/?supplement_status=done'>DEC 已完成</a></div>
        <div class='toolbar'><a class='button' href='/export/jsonl'>导出原复核 JSONL</a><a class='button' href='/export/csv'>导出原复核 CSV</a><a class='button' href='/export/supplement-jsonl'>导出 DEC 补充 JSONL</a><a class='button' href='/export/supplement-csv'>导出 DEC 病例 CSV</a><a class='button' href='/export/supplement-roi-csv'>导出 DEC 逐 ROI CSV</a></div>
        <form class='toolbar' method='get'><input style='max-width:260px' type='text' name='q' value='{html.escape(q)}' placeholder='搜索报告编号'><button class='button' type='submit'>搜索</button></form></section>
        <section class='card' style='margin-top:14px'><table><thead><tr><th>报告编号</th><th>类别</th><th>模型置信度</th><th>原复核状态</th><th>原复核结论</th><th>DEC 补充状态</th><th>操作</th></tr></thead><tbody>{''.join(table_rows) or "<tr><td colspan='7' class='empty'>没有匹配报告</td></tr>"}</tbody></table><div class='pagination'>{previous_link}<span class='muted'>第 {page}/{page_count} 页</span>{next_link}</div></section></main>"""
        return _page("报告复核队列", body, reviewer)

    @app.get("/case/{report_id}", response_class=HTMLResponse)
    def case_page(
        report_id: str,
        request: Request,
        edit_original: bool = False,
    ) -> Response:
        reviewer = request.state.reviewer
        report = catalog.by_id.get(report_id)
        if report is None:
            raise HTTPException(status_code=404, detail="report not found")
        existing = store.get(reviewer, report_id) or {}
        if existing and not edit_original:
            return supplement_page(report_id, request)
        previous_id, next_id = catalog.neighbours(report_id)
        tri_options = (("yes", "是"), ("partial", "部分"), ("no", "否"), ("uncertain", "不确定"))
        binary_options = (("yes", "是"), ("no", "否"), ("uncertain", "不确定"))
        conclusion_options = (
            ("meets_clinical_requirements", "符合临床要求"),
            ("usable_after_revision", "修改后可用"),
            ("not_clinically_usable", "不符合临床要求"),
        )
        issue_values = set(existing.get("issues") or [])
        issue_controls = "".join(
            f"<label class='choice'><input type='checkbox' name='issues' value='{key}'{' checked' if key in issue_values else ''}> {label}</label>"
            for key, label in ISSUES
        )
        existing_roi = {str(row.get("roi_id")): row for row in existing.get("roi_reviews") or []}
        roi_controls = []
        for index in range(1, 7):
            roi_id = f"R{index}"
            roi = existing_roi.get(roi_id, {})
            roi_controls.append(
                f"<div class='roi-review'><b>{roi_id}</b>"
                + _select(
                    f"roi_status_{roi_id}",
                    str(roi.get("status", "")),
                    (("supports", "支持诊断"), ("does_not_support", "不支持"), ("uncertain", "不确定")),
                )
                + _select(
                    f"roi_issue_{roi_id}",
                    str(roi.get("issue", "")),
                    ROI_ISSUES,
                )
                + "</div>"
            )
        report_url = f"/report-files/{quote(str(report['filename']))}"
        previous_button = f"<a class='button' href='/case/{quote(previous_id)}'>上一份</a>" if previous_id else ""
        next_button = f"<a class='button' href='/case/{quote(next_id)}'>下一份</a>" if next_id else ""
        body = f"""<main class='container'><div class='toolbar'><a class='button' href='/'>返回队列</a>{previous_button}{next_button}<span class='muted'>{html.escape(report_id)} · {html.escape(str(report['label']))} · 置信度 {float(report['confidence']):.4f}</span></div>
        <div class='review-layout'><iframe class='report-frame' src='{report_url}' loading='eager' title='{html.escape(report_id)} 报告'></iframe>
        <aside class='review-panel'><section class='card'><h2>原复核内容</h2><p class='muted'>结果仅保存到账号 {html.escape(reviewer)} 的原复核目录。{'修改字段后将自动保存并覆盖当前记录。' if existing else '首次填写完成后请点击保存。'}</p><form id='review-form'>
        <div class='form-section'><h3>总体与定位</h3>
        <label class='field'>总览图可判读<div>{_radio_group('overview_readable', str(existing.get('overview_readable','')), binary_options)}</div></label>
        <label class='field'>六个 ROI 坐标正确<div>{_radio_group('roi_coordinates_correct', str(existing.get('roi_coordinates_correct','')), tri_options)}</div></label>
        <label class='field'>六个 ROI 互不重复<div>{_radio_group('roi_nonoverlap', str(existing.get('roi_nonoverlap','')), binary_options)}</div></label>
        <label class='field'>报告诊断可接受<div>{_radio_group('diagnosis_acceptable', str(existing.get('diagnosis_acceptable','')), binary_options)}</div></label></div>
        <div class='form-section'><h3>细胞与证据</h3><div style='display:grid;grid-template-columns:1fr 1fr;gap:8px'>
        <label class='field'>真实上皮细胞 ROI 数<input type='number' min='0' max='6' name='epithelial_roi_count' value='{html.escape(str(existing.get('epithelial_roi_count','')))}'></label>
        <label class='field'>支持目标诊断 ROI 数<input type='number' min='0' max='6' name='supporting_roi_count' value='{html.escape(str(existing.get('supporting_roi_count','')))}'></label></div>
        <label class='field'>细胞语义正确<div>{_radio_group('cell_semantics_correct', str(existing.get('cell_semantics_correct','')), tri_options)}</div></label>
        <label class='field'>形态学证据正确<div>{_radio_group('morphology_evidence_correct', str(existing.get('morphology_evidence_correct','')), tri_options)}</div></label></div>
        <div class='form-section'><h3>逐 ROI 复核</h3><p class='muted'>可直接指出不符合要求的 ROI 和主要原因。</p>{''.join(roi_controls)}</div>
        <div class='form-section'><h3>主要问题（可多选）</h3><div class='issue-grid'>{issue_controls}</div></div>
        <div class='form-section'><label class='field'>复核结论{_select('review_conclusion', str(existing.get('review_conclusion','')), conclusion_options, required=True)}</label>
        <label class='field'>具体修改意见与不符合原因<textarea name='comment' placeholder='请说明哪些 ROI 或证据不符合，以及建议如何修改'>{html.escape(str(existing.get('comment','')))}</textarea></label></div>
        <div class='savebar'><button class='button primary' type='submit'>{'立即保存' if existing else '保存原复核并继续'}</button><span class='message' id='message'>{'已载入当前记录' if existing else ''}</span></div></form></section>
        <section class='card'><h2>补充复核内容</h2><p class='locked-note'><strong>{'原复核修改会自动保存。' if existing else '请先保存上方“原复核内容”。'}</strong><br>{'完成后可返回报告页面继续修改补充复核。' if existing else '保存后本页面会自动刷新并开放新增的证据充分性、反证/替代诊断、总体相容性及逐 ROI 新增标注。'}</p></section></aside></div></main>
        <script>
        const form=document.getElementById('review-form'); const message=document.getElementById('message');
        function value(name){{const element=form.elements[name]; return element ? element.value : '';}}
        function payload(){{
          const issues=[...form.querySelectorAll("input[name='issues']:checked")].map(x=>x.value);
          const roi_reviews=[1,2,3,4,5,6].map(i=>({{roi_id:`R${{i}}`,status:value(`roi_status_R${{i}}`),issue:value(`roi_issue_R${{i}}`)}}));
          return {{overview_readable:value('overview_readable'),roi_coordinates_correct:value('roi_coordinates_correct'),roi_nonoverlap:value('roi_nonoverlap'),diagnosis_acceptable:value('diagnosis_acceptable'),epithelial_roi_count:value('epithelial_roi_count'),supporting_roi_count:value('supporting_roi_count'),cell_semantics_correct:value('cell_semantics_correct'),morphology_evidence_correct:value('morphology_evidence_correct'),issues,roi_reviews,review_conclusion:value('review_conclusion'),comment:value('comment')}};
        }}
        const editing={json.dumps(bool(existing))}; let timer=null; let saving=false; let queued=false;
        async function save(redirectAfter=false){{
          if(!form.reportValidity())return;
          if(saving){{queued=true;return;}}
          saving=true;message.textContent='保存中…';
          let response;
          try{{response=await fetch('/api/reviews/{quote(report_id)}',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(payload())}});}}
          catch(error){{saving=false;queued=false;message.textContent='网络异常，本次修改尚未保存，请重试';return;}}
          saving=false;
          if(!response.ok){{const error=await response.json().catch(()=>({{}}));queued=false;message.textContent=error.detail||'保存失败，请重试';return;}}
          message.textContent='已自动保存';
          if(queued){{queued=false;save(false);return;}}
          if(redirectAfter)window.location.href='/case/'+encodeURIComponent({json.dumps(report_id)});
        }}
        function scheduleSave(){{if(!editing)return;clearTimeout(timer);message.textContent='有修改，等待保存…';timer=setTimeout(()=>save(false),700);}}
        form.addEventListener('change',scheduleSave);form.addEventListener('input',scheduleSave);
        form.addEventListener('submit',event=>{{event.preventDefault();save(!editing)}});
        </script>"""
        return _page(f"复核 {report_id}", body, reviewer)

    @app.get("/supplement/{report_id}", response_class=HTMLResponse)
    def supplement_page(report_id: str, request: Request) -> Response:
        reviewer = request.state.reviewer
        report = catalog.by_id.get(report_id)
        if report is None:
            raise HTTPException(status_code=404, detail="report not found")
        original = store.get(reviewer, report_id)
        if original is None:
            return RedirectResponse(f"/case/{quote(report_id)}", status_code=303)

        existing = supplement_store.get(reviewer, report_id) or {}
        report_ids = [str(row["report_id"]) for row in catalog.reports]
        position = report_ids.index(report_id)
        previous_id = report_ids[position - 1] if position > 0 else None
        next_id = report_ids[position + 1] if position + 1 < len(report_ids) else None
        ordered_after = report_ids[position + 1 :] + report_ids[:position]
        next_pending_id = next(
            (
                candidate
                for candidate in ordered_after
                if not supplement_store.get(reviewer, candidate)
            ),
            None,
        )
        report_url = f"/report-files/{quote(str(report['filename']))}"
        previous_button = (
            f"<a class='button' href='/case/{quote(previous_id)}'>上一份</a>"
            if previous_id
            else ""
        )
        next_button = (
            f"<a class='button' href='/case/{quote(next_id)}'>下一份</a>"
            if next_id
            else ""
        )
        navigation = (
            f"<div class='toolbar'><a class='button' href='/'>返回队列</a>"
            f"{previous_button}{next_button}<span class='muted'>{html.escape(report_id)} · "
            f"{html.escape(str(report['label']))} · 置信度 {float(report['confidence']):.4f}</span></div>"
        )

        sufficiency_options = (
            ("sufficient", "充分"),
            ("partial", "部分充分"),
            ("insufficient", "不充分"),
            ("uncertain", "无法确定"),
        )
        contradiction_options = (
            ("none", "无明确反证"),
            ("weak", "弱反证"),
            ("strong", "强反证"),
            ("uncertain", "无法确定"),
        )
        alternative_options = tuple(
            (label, label) for label in LABELS if label != str(report["label"])
        ) + (
            ("other", "其他诊断"),
            ("none", "无替代诊断"),
            ("uncertain", "无法确定"),
        )
        comparison_options = (
            ("target_stronger", "目标诊断证据更强"),
            ("equal", "两者相当"),
            ("alternative_stronger", "替代诊断证据更强"),
            ("uncertain", "无法确定"),
        )
        compatibility_options = (
            ("compatible", "诊断与证据相容"),
            ("partial", "部分相容"),
            ("incompatible", "不相容"),
            ("uncertain", "无法确定"),
        )
        assessability_options = (
            ("yes", "可判读"),
            ("no", "不可判读"),
            ("uncertain", "不确定"),
        )
        original_conclusion_options = (
            ("meets_clinical_requirements", "符合临床要求"),
            ("usable_after_revision", "修改后可用"),
            ("not_clinically_usable", "不符合临床要求"),
        )
        original_summary = f"""<section class='card'><h2>原复核内容</h2>
        <p class='supplement-note'><strong>原复核已完成。</strong><br>如需更正，可进入编辑；修改字段后自动保存并覆盖当前记录。</p>
        <p><b>原复核结论：</b>{html.escape(_option_label(original_conclusion_options, original.get('review_conclusion')))}</p>
        <p class='muted'>当前版本：{int(original.get('revision') or 1)} · 保存时间：{html.escape(str(original.get('updated_at') or '-'))}</p>
        <a class='button' href='/case/{quote(report_id)}?edit_original=true'>修改原复核内容</a></section>"""

        existing_roi = {
            str(row.get("roi_id")): row for row in existing.get("roi_reviews") or []
        }
        editable_cell_types = CORRECTED_CELL_TYPES + (
            ("normal_epithelial", "正常上皮细胞（旧版值，请按新分类更正）"),
        )
        roi_controls = []
        for index in range(1, 7):
            roi_id = f"R{index}"
            roi = existing_roi.get(roi_id, {})
            roi_controls.append(
                f"<details class='roi-supplement'{' open' if index == 1 else ''}><summary>{roi_id} 补充标注</summary>"
                "<div class='roi-supplement-body'>"
                f"<label class='field'>校正后的细胞类型 <span class='required-mark'>*</span>"
                f"{_select(f'cell_type_{roi_id}', str(roi.get('corrected_cell_type', '')), editable_cell_types, required=True)}</label>"
                f"<label class='field'>形态证据是否可判读 <span class='required-mark'>*</span><div>{_radio_group(f'evidence_assessability_{roi_id}', str(roi.get('evidence_assessability', '')), assessability_options)}</div></label>"
                f"<label class='field'>实际可见的形态证据<small>可多选；在“可判读”时不勾选表示未见所列证据。</small></label><div class='issue-grid'>{_checkbox_group(f'evidence_{roi_id}', set(roi.get('evidence_present') or []), MORPHOLOGY_EVIDENCE)}</div>"
                f"<label class='field'>混淆因素是否可判读 <span class='required-mark'>*</span><div>{_radio_group(f'confounder_assessability_{roi_id}', str(roi.get('confounder_assessability', '')), assessability_options)}</div></label>"
                f"<label class='field'>实际存在的混淆因素<small>可多选；在“可判读”时不勾选表示未见所列混淆因素。</small></label><div class='issue-grid'>{_checkbox_group(f'confounder_{roi_id}', set(roi.get('confounders_present') or []), CONFOUNDERS)}</div>"
                "</div></details>"
            )
        next_destination = (
            f"/case/{quote(next_id)}"
            if existing and next_id
            else f"/case/{quote(next_pending_id)}"
            if next_pending_id
            else "/?supplement_status=pending"
        )
        body = f"""<main class='container'>{navigation}<div class='review-layout'>
        <iframe class='report-frame' src='{report_url}' loading='eager' title='{html.escape(report_id)} 报告'></iframe>
        <aside class='review-panel'>{original_summary}<section class='card'><h2>补充复核内容</h2>
        <p class='supplement-note'><strong>{'补充复核已完成，可直接更正。' if existing else '仅填写原复核中未采集的内容。'}</strong><br>{'修改字段后系统将自动保存，并覆盖当前补充复核记录。' if existing else '不重复询问定位、报告可用性、支持 ROI 数或原有结论；补充答案单独保存。'}</p>
        <form id='supplement-form'>
        <div class='form-section'><h3>1. 病例级证据充分性</h3>
        <label class='field'>Top-6 局部证据是否足以支持报告目标诊断？ <span class='required-mark'>*</span>{_select('evidence_sufficiency', str(existing.get('evidence_sufficiency', '')), sufficiency_options, required=True)}</label>
        <label class='field'>若不充分，缺少哪些必要形态证据？<small>可多选；选择“充分”时可不勾选。</small></label><div class='issue-grid'>{_checkbox_group('missing_required_evidence', set(existing.get('missing_required_evidence') or []), MORPHOLOGY_EVIDENCE)}</div></div>
        <div class='form-section'><h3>2. 反证与替代诊断</h3>
        <label class='field'>是否存在与目标诊断冲突的证据？ <span class='required-mark'>*</span>{_select('contradiction_level', str(existing.get('contradiction_level', '')), contradiction_options, required=True)}</label>
        <label class='field'>这些 ROI 最支持的替代诊断 <span class='required-mark'>*</span>{_select('strongest_alternative_diagnosis', str(existing.get('strongest_alternative_diagnosis', '')), alternative_options, required=True)}</label>
        <label class='field'>支持替代诊断的 ROI 数 <span class='required-mark'>*</span><input type='number' min='0' max='6' name='alternative_supporting_roi_count' value='{html.escape(str(existing.get('alternative_supporting_roi_count', '')))}' required></label>
        <label class='field'>目标诊断与最强替代诊断相比 <span class='required-mark'>*</span>{_select('target_vs_alternative', str(existing.get('target_vs_alternative', '')), comparison_options, required=True)}</label></div>
        <div class='form-section'><h3>3. Diagnosis–Evidence Compatibility</h3>
        <label class='field'>报告诊断与展示的 Top-6 证据总体是否相容？ <span class='required-mark'>*</span>{_select('overall_compatibility', str(existing.get('overall_compatibility', '')), compatibility_options, required=True)}</label>
        <label class='field'>上述相容性判断的信心（1=最低，5=最高） <span class='required-mark'>*</span><input type='number' min='1' max='5' name='compatibility_confidence' value='{html.escape(str(existing.get('compatibility_confidence', '')))}' required></label>
        <label class='field'>补充说明（可选）<small>仅说明上述新增判断，例如“其他诊断”是什么；无需重复原复核意见。</small><textarea name='supplement_comment'>{html.escape(str(existing.get('supplement_comment', '')))}</textarea></label></div>
        <div class='form-section'><h3>4. 逐 ROI 新增标注</h3><p class='muted'>这些字段用于计算 ROI 细胞语义 Macro-F1、Evidence F1，并区分不可判读 ROI。它们不是原表中的“支持/不支持”和单一主要问题。</p>{''.join(roi_controls)}</div>
        <div class='savebar'><button class='button primary' type='submit'>{'立即保存' if existing else '保存补充复核'}</button><button class='button' type='button' id='save-next'>保存并进入下一份</button><span class='message' id='message'>{'已载入当前记录' if existing else ''}</span></div></form></section></aside></div></main>
        <script>
        const form=document.getElementById('supplement-form'); const message=document.getElementById('message');
        function value(name){{const element=form.elements[name]; return element ? element.value : '';}}
        function values(name){{return [...form.querySelectorAll(`input[name="${{name}}"]:checked`)].map(x=>x.value);}}
        function payload(){{
          const roi_reviews=[1,2,3,4,5,6].map(i=>{{const roi=`R${{i}}`;return {{roi_id:roi,corrected_cell_type:value(`cell_type_${{roi}}`),evidence_assessability:value(`evidence_assessability_${{roi}}`),evidence_present:values(`evidence_${{roi}}`),confounder_assessability:value(`confounder_assessability_${{roi}}`),confounders_present:values(`confounder_${{roi}}`)}};}});
          return {{evidence_sufficiency:value('evidence_sufficiency'),missing_required_evidence:values('missing_required_evidence'),contradiction_level:value('contradiction_level'),strongest_alternative_diagnosis:value('strongest_alternative_diagnosis'),alternative_supporting_roi_count:value('alternative_supporting_roi_count'),target_vs_alternative:value('target_vs_alternative'),overall_compatibility:value('overall_compatibility'),compatibility_confidence:value('compatibility_confidence'),supplement_comment:value('supplement_comment'),roi_reviews}};
        }}
        const editing={json.dumps(bool(existing))}; let timer=null; let saving=false; let queued=false; let goNextQueued=false;
        async function save(goNext=false){{
          if(!form.reportValidity())return;
          if(saving){{queued=true;goNextQueued=goNextQueued||goNext;return;}}
          saving=true;message.textContent='保存中…';
          let response;
          try{{response=await fetch('/api/supplements/{quote(report_id)}',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(payload())}});}}
          catch(error){{saving=false;queued=false;goNextQueued=false;message.textContent='网络异常，本次修改尚未保存，请重试';return;}}
          saving=false;
          if(!response.ok){{const error=await response.json().catch(()=>({{}}));queued=false;goNextQueued=false;message.textContent=error.detail||'保存失败，请检查字段组合';return;}}
          message.textContent='已自动保存';
          if(queued){{const queuedNext=goNextQueued;queued=false;goNextQueued=false;save(queuedNext);return;}}
          if(goNext)window.location.href={json.dumps(next_destination)};
          else if(!editing)window.location.href='/case/'+encodeURIComponent({json.dumps(report_id)});
        }}
        function scheduleSave(){{if(!editing)return;clearTimeout(timer);message.textContent='有修改，等待保存…';timer=setTimeout(()=>save(false),700);}}
        form.addEventListener('change',scheduleSave);form.addEventListener('input',scheduleSave);
        form.addEventListener('submit',event=>{{event.preventDefault();save(false)}});document.getElementById('save-next').addEventListener('click',()=>save(true));
        </script>"""
        return HTMLResponse(_page(f"补充复核内容 {report_id}", body, reviewer))

    @app.post("/api/reviews/{report_id}")
    async def save_review(report_id: str, request: Request) -> JSONResponse:
        reviewer = request.state.reviewer
        report = catalog.by_id.get(report_id)
        if report is None:
            raise HTTPException(status_code=404, detail="report not found")
        previous = store.get(reviewer, report_id) or {}
        incoming = await request.json()
        conclusion = str(incoming.get("review_conclusion") or "")
        allowed_conclusions = {
            "meets_clinical_requirements",
            "usable_after_revision",
            "not_clinically_usable",
        }
        if conclusion not in allowed_conclusions:
            raise HTTPException(status_code=400, detail="review_conclusion is required")
        for count_name in ("epithelial_roi_count", "supporting_roi_count"):
            value = str(incoming.get(count_name) or "")
            if value and (not value.isdigit() or not 0 <= int(value) <= 6):
                raise HTTPException(status_code=400, detail=f"invalid {count_name}")
        payload = {
            "schema_version": "tbsv6_report_review_v1",
            "report_id": report_id,
            "reviewer": reviewer,
            "label": report["label"],
            "model_prediction": report["model_prediction"],
            "model_confidence": report["confidence"],
            "overview_readable": str(incoming.get("overview_readable") or ""),
            "roi_coordinates_correct": str(incoming.get("roi_coordinates_correct") or ""),
            "roi_nonoverlap": str(incoming.get("roi_nonoverlap") or ""),
            "diagnosis_acceptable": str(incoming.get("diagnosis_acceptable") or ""),
            "epithelial_roi_count": str(incoming.get("epithelial_roi_count") or ""),
            "supporting_roi_count": str(incoming.get("supporting_roi_count") or ""),
            "cell_semantics_correct": str(incoming.get("cell_semantics_correct") or ""),
            "morphology_evidence_correct": str(incoming.get("morphology_evidence_correct") or ""),
            "issues": [str(item) for item in incoming.get("issues") or []],
            "roi_reviews": incoming.get("roi_reviews") or [],
            "review_conclusion": conclusion,
            "comment": str(incoming.get("comment") or "").strip(),
            "revision": int(previous.get("revision") or 0) + 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        store.save(reviewer, report_id, payload)
        return JSONResponse({"ok": True, "report_id": report_id, "revision": payload["revision"]})

    @app.get("/api/reviews/{report_id}")
    def get_review(report_id: str, request: Request) -> JSONResponse:
        reviewer = request.state.reviewer
        payload = store.get(reviewer, report_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="review not found")
        return JSONResponse(payload)

    @app.post("/api/supplements/{report_id}")
    async def save_supplement(report_id: str, request: Request) -> JSONResponse:
        reviewer = request.state.reviewer
        report = catalog.by_id.get(report_id)
        if report is None:
            raise HTTPException(status_code=404, detail="report not found")
        original = store.get(reviewer, report_id)
        if original is None:
            raise HTTPException(
                status_code=409,
                detail="请先完成本账号对该报告的原复核",
            )
        previous = supplement_store.get(reviewer, report_id) or {}

        incoming = await request.json()
        if not isinstance(incoming, dict):
            raise HTTPException(status_code=400, detail="invalid payload")

        allowed_sufficiency = {"sufficient", "partial", "insufficient", "uncertain"}
        allowed_contradiction = {"none", "weak", "strong", "uncertain"}
        allowed_alternatives = (set(LABELS) - {str(report["label"])}) | {
            "other",
            "none",
            "uncertain",
        }
        allowed_comparison = {
            "target_stronger",
            "equal",
            "alternative_stronger",
            "uncertain",
        }
        allowed_compatibility = {"compatible", "partial", "incompatible", "uncertain"}
        required_values = {
            "evidence_sufficiency": (str(incoming.get("evidence_sufficiency") or ""), allowed_sufficiency),
            "contradiction_level": (str(incoming.get("contradiction_level") or ""), allowed_contradiction),
            "strongest_alternative_diagnosis": (
                str(incoming.get("strongest_alternative_diagnosis") or ""),
                allowed_alternatives,
            ),
            "target_vs_alternative": (
                str(incoming.get("target_vs_alternative") or ""),
                allowed_comparison,
            ),
            "overall_compatibility": (
                str(incoming.get("overall_compatibility") or ""),
                allowed_compatibility,
            ),
        }
        for field, (value, allowed) in required_values.items():
            if value not in allowed:
                raise HTTPException(status_code=400, detail=f"请选择有效的 {field}")

        missing_evidence = incoming.get("missing_required_evidence") or []
        if not isinstance(missing_evidence, list):
            raise HTTPException(status_code=400, detail="invalid missing_required_evidence")
        allowed_evidence = {key for key, _ in MORPHOLOGY_EVIDENCE}
        missing_evidence = list(dict.fromkeys(str(item) for item in missing_evidence))
        if not set(missing_evidence) <= allowed_evidence:
            raise HTTPException(status_code=400, detail="invalid missing evidence label")
        if (
            required_values["evidence_sufficiency"][0] in {"partial", "insufficient"}
            and not missing_evidence
        ):
            raise HTTPException(status_code=400, detail="证据不充分时请勾选缺失的必要证据")

        contradiction = required_values["contradiction_level"][0]
        alternative = required_values["strongest_alternative_diagnosis"][0]
        if contradiction in {"weak", "strong"} and alternative in {"none", "uncertain"}:
            raise HTTPException(status_code=400, detail="存在反证时请选择最强替代诊断")
        if contradiction == "none" and alternative != "none":
            raise HTTPException(status_code=400, detail="无明确反证时替代诊断请选择“无替代诊断”")

        alternative_count_text = str(incoming.get("alternative_supporting_roi_count") or "")
        confidence_text = str(incoming.get("compatibility_confidence") or "")
        if not alternative_count_text.isdigit() or not 0 <= int(alternative_count_text) <= 6:
            raise HTTPException(status_code=400, detail="支持替代诊断的 ROI 数必须为 0–6")
        if contradiction == "none" and int(alternative_count_text) != 0:
            raise HTTPException(status_code=400, detail="无明确反证时替代诊断 ROI 数应为 0")
        if not confidence_text.isdigit() or not 1 <= int(confidence_text) <= 5:
            raise HTTPException(status_code=400, detail="相容性信心必须为 1–5")

        incoming_roi = incoming.get("roi_reviews") or []
        if not isinstance(incoming_roi, list) or len(incoming_roi) != 6:
            raise HTTPException(status_code=400, detail="必须完成 R1–R6 的新增标注")
        allowed_cell_types = {key for key, _ in CORRECTED_CELL_TYPES} | {
            "normal_epithelial"
        }
        allowed_confounders = {key for key, _ in CONFOUNDERS}
        allowed_assessability = {"yes", "no", "uncertain"}
        expected_roi_ids = {f"R{index}" for index in range(1, 7)}
        roi_reviews: list[dict[str, Any]] = []
        seen_roi_ids: set[str] = set()
        for row in incoming_roi:
            if not isinstance(row, dict):
                raise HTTPException(status_code=400, detail="invalid ROI record")
            roi_id = str(row.get("roi_id") or "")
            cell_type = str(row.get("corrected_cell_type") or "")
            evidence_assessability = str(row.get("evidence_assessability") or "")
            confounder_assessability = str(row.get("confounder_assessability") or "")
            evidence_present = row.get("evidence_present") or []
            confounders_present = row.get("confounders_present") or []
            if roi_id not in expected_roi_ids or roi_id in seen_roi_ids:
                raise HTTPException(status_code=400, detail="ROI 编号必须为唯一的 R1–R6")
            if cell_type not in allowed_cell_types:
                raise HTTPException(status_code=400, detail=f"请选择 {roi_id} 的校正细胞类型")
            if evidence_assessability not in allowed_assessability:
                raise HTTPException(status_code=400, detail=f"请选择 {roi_id} 的形态证据可判读性")
            if confounder_assessability not in allowed_assessability:
                raise HTTPException(status_code=400, detail=f"请选择 {roi_id} 的混淆因素可判读性")
            if not isinstance(evidence_present, list) or not isinstance(confounders_present, list):
                raise HTTPException(status_code=400, detail=f"invalid labels for {roi_id}")
            evidence_present = list(dict.fromkeys(str(item) for item in evidence_present))
            confounders_present = list(dict.fromkeys(str(item) for item in confounders_present))
            if not set(evidence_present) <= allowed_evidence:
                raise HTTPException(status_code=400, detail=f"invalid evidence label for {roi_id}")
            if not set(confounders_present) <= allowed_confounders:
                raise HTTPException(status_code=400, detail=f"invalid confounder label for {roi_id}")
            if evidence_assessability == "no" and evidence_present:
                raise HTTPException(status_code=400, detail=f"{roi_id} 不可判读时请勿勾选形态证据")
            if confounder_assessability == "no" and confounders_present:
                raise HTTPException(status_code=400, detail=f"{roi_id} 不可判读时请勿勾选混淆因素")
            seen_roi_ids.add(roi_id)
            roi_reviews.append(
                {
                    "roi_id": roi_id,
                    "corrected_cell_type": cell_type,
                    "evidence_assessability": evidence_assessability,
                    "evidence_present": evidence_present,
                    "confounder_assessability": confounder_assessability,
                    "confounders_present": confounders_present,
                }
            )
        if seen_roi_ids != expected_roi_ids:
            raise HTTPException(status_code=400, detail="必须完成 R1–R6 的新增标注")
        roi_reviews.sort(key=lambda row: row["roi_id"])

        payload = {
            "schema_version": "tbsv6_dec_supplement_v1",
            "report_id": report_id,
            "reviewer": reviewer,
            "label": report["label"],
            "model_prediction": report["model_prediction"],
            "model_confidence": report["confidence"],
            "source_group_id": report.get("source_group_id", ""),
            "source_record_id": report.get("source_record_id", ""),
            "original_review_revision": original.get("revision", 1),
            "original_review_updated_at": original.get("updated_at", ""),
            "evidence_sufficiency": required_values["evidence_sufficiency"][0],
            "missing_required_evidence": missing_evidence,
            "contradiction_level": contradiction,
            "strongest_alternative_diagnosis": alternative,
            "alternative_supporting_roi_count": int(alternative_count_text),
            "target_vs_alternative": required_values["target_vs_alternative"][0],
            "overall_compatibility": required_values["overall_compatibility"][0],
            "compatibility_confidence": int(confidence_text),
            "supplement_comment": str(incoming.get("supplement_comment") or "").strip(),
            "roi_reviews": roi_reviews,
            "revision": int(previous.get("revision") or 0) + 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        supplement_store.save(reviewer, report_id, payload)
        return JSONResponse(
            {"ok": True, "report_id": report_id, "revision": payload["revision"]}
        )

    @app.get("/api/supplements/{report_id}")
    def get_supplement(report_id: str, request: Request) -> JSONResponse:
        reviewer = request.state.reviewer
        payload = supplement_store.get(reviewer, report_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="supplement not found")
        return JSONResponse(payload)

    @app.get("/export/jsonl")
    def export_jsonl(request: Request) -> PlainTextResponse:
        reviewer = request.state.reviewer
        lines = [
            json.dumps(payload, ensure_ascii=False)
            for _, payload in sorted(store.records[reviewer].items())
        ]
        return PlainTextResponse(
            "\n".join(lines) + ("\n" if lines else ""),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": f"attachment; filename={reviewer}_reviews.jsonl"},
        )

    @app.get("/export/csv")
    def export_csv(request: Request) -> Response:
        reviewer = request.state.reviewer
        output = io.StringIO()
        fields = (
            "report_id", "reviewer", "label", "model_prediction", "model_confidence",
            "overview_readable", "roi_coordinates_correct", "roi_nonoverlap",
            "diagnosis_acceptable", "epithelial_roi_count", "supporting_roi_count",
            "cell_semantics_correct", "morphology_evidence_correct", "issues",
            "roi_reviews", "review_conclusion", "comment", "revision", "updated_at",
        )
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for _, payload in sorted(store.records[reviewer].items()):
            row = dict(payload)
            row["issues"] = ";".join(payload.get("issues") or [])
            row["roi_reviews"] = json.dumps(payload.get("roi_reviews") or [], ensure_ascii=False)
            writer.writerow({field: row.get(field, "") for field in fields})
        return Response(
            output.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename={reviewer}_reviews.csv"},
        )

    @app.get("/export/supplement-jsonl")
    def export_supplement_jsonl(request: Request) -> PlainTextResponse:
        reviewer = request.state.reviewer
        lines = [
            json.dumps(payload, ensure_ascii=False)
            for _, payload in sorted(supplement_store.records[reviewer].items())
        ]
        return PlainTextResponse(
            "\n".join(lines) + ("\n" if lines else ""),
            media_type="application/x-ndjson",
            headers={
                "Content-Disposition": f"attachment; filename={reviewer}_dec_supplements.jsonl"
            },
        )

    @app.get("/export/supplement-csv")
    def export_supplement_csv(request: Request) -> Response:
        reviewer = request.state.reviewer
        output = io.StringIO()
        fields = (
            "report_id",
            "reviewer",
            "label",
            "model_prediction",
            "model_confidence",
            "source_group_id",
            "source_record_id",
            "original_review_revision",
            "original_review_updated_at",
            "evidence_sufficiency",
            "missing_required_evidence",
            "contradiction_level",
            "strongest_alternative_diagnosis",
            "alternative_supporting_roi_count",
            "target_vs_alternative",
            "overall_compatibility",
            "compatibility_confidence",
            "supplement_comment",
            "roi_reviews",
            "revision",
            "updated_at",
        )
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for _, payload in sorted(supplement_store.records[reviewer].items()):
            row = dict(payload)
            row["missing_required_evidence"] = ";".join(
                payload.get("missing_required_evidence") or []
            )
            row["roi_reviews"] = json.dumps(
                payload.get("roi_reviews") or [], ensure_ascii=False
            )
            writer.writerow({field: row.get(field, "") for field in fields})
        return Response(
            output.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f"attachment; filename={reviewer}_dec_supplements.csv"
            },
        )

    @app.get("/export/supplement-roi-csv")
    def export_supplement_roi_csv(request: Request) -> Response:
        reviewer = request.state.reviewer
        output = io.StringIO()
        fields = (
            "report_id",
            "reviewer",
            "label",
            "model_prediction",
            "model_confidence",
            "source_group_id",
            "source_record_id",
            "roi_id",
            "corrected_cell_type",
            "evidence_assessability",
            "evidence_present",
            "confounder_assessability",
            "confounders_present",
            "evidence_sufficiency",
            "contradiction_level",
            "strongest_alternative_diagnosis",
            "target_vs_alternative",
            "overall_compatibility",
            "compatibility_confidence",
            "updated_at",
        )
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for _, payload in sorted(supplement_store.records[reviewer].items()):
            case_values = {field: payload.get(field, "") for field in fields}
            for roi in payload.get("roi_reviews") or []:
                row = dict(case_values)
                row.update(roi)
                row["evidence_present"] = ";".join(roi.get("evidence_present") or [])
                row["confounders_present"] = ";".join(
                    roi.get("confounders_present") or []
                )
                writer.writerow({field: row.get(field, "") for field in fields})
        return Response(
            output.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f"attachment; filename={reviewer}_dec_supplement_rois.csv"
            },
        )

    app.mount("/report-files", StaticFiles(directory=str(report_dir)), name="report_files")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve TBSV6 strict reports for independent doctor review")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--report-dir", default="results/reports/strict_4x50")
    parser.add_argument("--annotation-dir", default="results/reports/strict_4x50_reviews")
    parser.add_argument("--login-account", action="append", default=[], metavar="USER:PASSWORD")
    parser.add_argument("--session-secret", required=True)
    args = parser.parse_args()

    import uvicorn

    app = create_app(
        Path(args.report_dir),
        Path(args.annotation_dir),
        _parse_accounts(args.login_account),
        args.session_secret,
    )
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
