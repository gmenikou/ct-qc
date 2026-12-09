"""
CT IEC Constancy QC Reporter  (app.py)
Single self-contained file: PDF parser + app (no other module needed).

Repeated tests: for every function (Noise, Table Positioning, ...) the attempt with the
LATEST start time is the FINAL result. Older attempts stay in the history marked
SUPERSEDED, so nothing is deleted. A canceled repeat never replaces a real result.
"""
import base64
from datetime import datetime
import io
from pathlib import Path
import re
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
import requests  # noqa: E402
import streamlit as st  # noqa: E402

from pypdf import PdfReader  # noqa: E402

# =========================================================
# PDF PARSER  (Siemens SOMATOM IEC Constancy / Constancy Reference)
# Status is COMPUTED from value vs numeric tolerance; nothing is invented.
# Statuses: PASS, FAIL, REVIEW, CANCELED.
# =========================================================
# ----------------------------------------------------------------------------
# Regex building blocks
# ----------------------------------------------------------------------------
# Number with optional thousands separators: -1,004.00  0.0001890  12.05
NUM = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
EPS = 1e-9

TOL_RE = re.compile(rf"Tolerance:\s*({NUM})\s*…\s*({NUM})")
ROW_RE = re.compile(rf"^(\d+)\s+((?:{NUM}\s+)*{NUM})(?:\s+(In Tol\.|Out Tol\.))?$")
MARKER_RE = re.compile(r"S_t_a_t_u_s\.\w+\.\d+\.S_t_a_t_u_s")  # Siemens "failed" glyph text
STATUS_WORDS = r"(?:Not OK|OK|In Tol\.|Out Tol\.)"
REPORTED = {"OK": "PASS", "In Tol.": "PASS", "Not OK": "FAIL", "Out Tol.": "FAIL"}

SECTION_NAMES = [
    "Calibration",
    "Sagittal/Coronal Lightmarker",
    "Lightmarker",
    "Topogram Positioning",
    "Slice",
    "Homogeneity",
    "Noise",
    "MTF",
    "Contrast",
    "Table Positioning",
    "Tube Voltage",
]
# Top-level heading at line start, e.g. "3  Sagittal/Coronal Lightmarker (IEC".
# Lines ending in a page number (table of contents) are rejected.
HEAD_RE = re.compile(
    r"^(\d{1,2})[ \t]+(" + "|".join(re.escape(n) for n in SECTION_NAMES) + r")\b"
    r"(?![^\n]*[ \t]\d+[ \t]*$)",
    re.M,
)
TESTDATA_RE = re.compile(r"^\d+\.\d+[ \t]+Test Data[ \t]*$", re.M)
SUB_RE = re.compile(r"^(\d+\.\d+\.\d+)[ \t]+(.+?)[ \t]*$", re.M)

FOOTER_RES = [
    re.compile(r"^[ \t]*\|[^\n]*Serial Number:[^\n]*Customer ID:[^\n]*$", re.M),
    re.compile(r"^[ \t]*©[^\n]*Page \d+ of \d+[ \t]*$", re.M),
]

TEST_ORDER = [
    "Lightmarker", "Sagittal Lightmarker", "Coronal Lightmarker", "Topogram Positioning",
    "Slice Thickness", "Water Value", "Homogeneity", "Noise", "MTF 50%", "MTF 10%",
    "Contrast Water Value", "Contrast CT Air", "Contrast Scale",
    "Table Positioning (Continuous)", "Table Positioning (Stepwise)",
    "Tube Voltage", "Image Inspection",
]


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def num(s):
    try:
        return float(str(s).replace(",", "").strip())
    except Exception:
        return None


def fmt(x):
    return "" if x is None else f"{x:.7g}"


def within(v, lo, hi):
    return lo - EPS <= v <= hi + EPS


def collapse(t):
    return " ".join(str(t).split())


def clean_text(t):
    t = (
        t.replace("\u202f", " ").replace("\xa0", " ").replace("\u2212", "-")
    )
    # Join tolerances that wrap across lines: "-4.00 \n… 4.00" -> "-4.00 … 4.00"
    t = re.sub(r"\s*(?:…|\.\.\.)\s*", " … ", t)
    return t


def clean_lines(t):
    return [collapse(l) for l in t.splitlines() if l.strip()]


def make_result(func, test, label, value, unit, lo, hi, status, details, reported_status=None):
    if lo is not None and hi is not None:
        crit = f"Tolerance: {fmt(lo)} to {fmt(hi)} {unit}".strip()
    else:
        crit = "Tolerance: not found"
    return {
        "test_name": test,
        "value": value,
        "unit": unit,
        "criteria": crit,
        "status": status,
        "details": details,
        "sequence_label": label,
        "function": func,
        "tol_low": lo,
        "tol_high": hi,
        "reported_status": reported_status,
    }


def review(func, label, why, test=None):
    return make_result(func, test or func, label, None, "", None, None, "REVIEW", why)


def evaluate(func, label, cols, values, tols, reported):
    """cols = [(test_name or None, unit)], one per value. None = parsed but not stored."""
    n = len(cols)
    first = next((c[0] for c in cols if c[0]), func)
    if len(values) != n or len(tols) != n:
        return [review(func, label,
                       f"Parsed {len(values)} values and {len(tols)} tolerance pairs, expected {n}",
                       first)]
    flags = [within(v, lo, hi) for v, (lo, hi) in zip(values, tols)]
    row_status = "PASS" if all(flags) else "FAIL"
    conflict = reported is not None and reported != row_status
    out = []
    for (name, unit), v, (lo, hi), ok in zip(cols, values, tols, flags):
        if name is None:
            continue
        status = "REVIEW" if conflict else ("PASS" if ok else "FAIL")
        details = f"{fmt(v)} {unit} vs limits [{fmt(lo)}, {fmt(hi)}]"
        if conflict:
            details += f"; PDF reported {reported} but computed {row_status}"
        out.append(make_result(func, name, label, v, unit, lo, hi, status, details, reported))
    return out


# ----------------------------------------------------------------------------
# PDF text + metadata
# ----------------------------------------------------------------------------
def read_pdf_pages(src):
    if hasattr(src, "seek"):
        src.seek(0)
    reader = PdfReader(src)
    pages = []
    for p in reader.pages:
        try:
            pages.append(p.extract_text() or "")
        except Exception:
            pages.append("")
    if hasattr(src, "seek"):
        src.seek(0)
    return pages


def strip_footers(t):
    for rx in FOOTER_RES:
        t = rx.sub("", t)
    return t


def parse_dt(s):
    s = collapse(s)
    for f in ("%m/%d/%Y %I:%M:%S %p", "%d/%m/%Y %I:%M:%S %p"):
        try:
            return datetime.strptime(s, f)
        except ValueError:
            continue
    return None


def extract_meta(raw):
    warnings = []
    meta = {"site_name": "", "scanner_name": "", "serial_number": "", "customer_id": "",
            "timestamp_iso": "", "report_type": "Unknown", "reference_reason": ""}

    m = re.search(r"Customer\s+Name\s+(.+?)\s+Product\s+Name", raw, re.S)
    if m:
        meta["site_name"] = collapse(m.group(1))
    else:
        warnings.append("Site name not found in 'Demographical Data'; enter it manually.")

    m = re.search(r"\|\s*([^|\n]+?)\s*\|\s*Serial Number:\s*([A-Za-z0-9-]+)\s*\|\s*Customer ID:\s*([A-Za-z0-9-]+)", raw)
    if m:
        meta["scanner_name"], meta["serial_number"], meta["customer_id"] = (
            collapse(m.group(1)), m.group(2), m.group(3))
    else:
        warnings.append("Scanner name/serial not found in page footer; enter them manually.")

    m = re.search(r"©[^\n|]*\|\s*(\d{1,2}/\d{1,2}/\d{4}\s+\d{1,2}:\d{2}:\d{2}\s+[AP]M)", raw)
    if m:
        dt = parse_dt(m.group(1))
        if dt:
            meta["timestamp_iso"] = dt.isoformat(timespec="seconds")
            a, b = [int(x) for x in m.group(1).split()[0].split("/")[:2]]
            if a <= 12 and b <= 12 and a != b:
                warnings.append(f"Date '{m.group(1)}' is ambiguous; interpreted as MM/DD/YYYY.")
    if not meta["timestamp_iso"]:
        warnings.append("Report timestamp not found; the current time will be used.")

    m = re.search(r"IEC Constancy( Reference)?\s+Demographical Data", raw)
    if m:
        meta["report_type"] = "Reference" if m.group(1) else "Constancy"
    m = re.search(r"Reason for new reference measurement:[ \t]*([^\n]*)", raw)
    if m:
        meta["reference_reason"] = m.group(1).strip()
    if meta["report_type"] == "Reference":
        warnings.append("This is an IEC Constancy REFERENCE measurement (it sets the baseline), "
                        "not a routine constancy test.")
    return meta, warnings


def parse_summary(body):
    """Return ({function: 'OK'|'Not OK'|'Canceled'}, {function: start_time_iso})."""
    m = re.search(r"Summary\s+Function\s+Start Time\s+Result(.*?)(?:IEC Constancy Reference\s+Standard:|$)",
                  body, re.S)
    if not m:
        return {}, {}
    flat = collapse(m.group(1))
    status, times = {}, {}
    for mm in re.finditer(
        r"(.+?)\s+(\d{1,2}/\d{1,2}/\d{4}\s+\d{1,2}:\d{2}:\d{2}\s+[AP]M)\s+(Not OK|OK|Canceled|Cancelled)",
        flat,
    ):
        name = re.sub(r"\s*\(IEC Constancy Reference\)", "", mm.group(1)).strip()
        status[name] = mm.group(3).replace("Cancelled", "Canceled")
        dt = parse_dt(mm.group(2))
        times[name] = dt.isoformat(timespec="seconds") if dt else ""
    return status, times


def split_sections(body):
    ms = list(HEAD_RE.finditer(body))
    sections = {}
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(body)
        name = m.group(2)
        sections[name] = sections.get(name, "") + "\n" + body[m.end():end]
    return sections


def after_test_data(text):
    m = TESTDATA_RE.search(text)
    return text[m.end():] if m else text


def split_subsections(text):
    ms = list(SUB_RE.finditer(text))
    if not ms:
        return [("", text)]
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        out.append((collapse(m.group(2)), text[m.end():end]))
    return out


# ----------------------------------------------------------------------------
# Generic "numbered row" tables (Slice, Homogeneity, Noise, MTF, Contrast)
# ----------------------------------------------------------------------------
def scan_rows(text):
    """Yield dicts: ctx, idx, values, reported, tols. Tolerance headers that repeat
    after a page break simply reset the active tolerance list."""
    ctx, tols, collecting = None, [], False
    for line in clean_lines(text):
        if line.startswith("Water Value Results"):
            ctx, tols, collecting = "water", [], False
            continue
        if line.startswith("Results for System"):
            ctx, tols, collecting = "results", [], False
            continue
        pairs = [(num(a), num(b)) for a, b in TOL_RE.findall(line)]
        if pairs:
            tols = tols + pairs if collecting else pairs
            collecting = True
            continue
        m = ROW_RE.match(line)
        if m:
            collecting = False
            yield {
                "ctx": ctx,
                "idx": m.group(1),
                "values": [num(x) for x in m.group(2).split()],
                "reported": REPORTED.get(m.group(3)),
                "tols": list(tols),
            }


def parse_row_tables(func, text, cols_by_ctx):
    results = []
    for title, sub in split_subsections(text):
        rows = list(scan_rows(sub))
        if not rows:
            results.append(review(func, title, "No data rows found in this subsection"))
            continue
        for r in rows:
            cols = cols_by_ctx.get(r["ctx"]) or cols_by_ctx.get(None)
            label = f"{title} | slice {r['idx']}" if title else f"slice {r['idx']}"
            if not cols:
                results.append(review(func, label, f"Unexpected table context '{r['ctx']}'"))
                continue
            evals = evaluate(func, label, cols, r["values"], r["tols"], r["reported"])
            if func == "Noise" and title:
                for ev in evals:
                    if ev.get("value") is not None:
                        ev["test_name"] = f"Noise - {title}"
            if r["ctx"] == "results" and func == "Homogeneity" and len(evals) == 4:
                for ev, name in zip(evals, ["Diff.3", "Diff.6", "Diff.9", "Diff.12"]):
                    ev["sequence_label"] = f"{label} | {name}"
            results.extend(evals)
    return results


def p_slice(func, text):
    return parse_row_tables(func, text, {None: [("Slice Thickness", "mm")]})


def p_homog(func, text):
    return parse_row_tables(func, text, {
        "water": [("Water Value", "HU")],
        "results": [(None, "HU"), ("Homogeneity", "HU"), ("Homogeneity", "HU"),
                    ("Homogeneity", "HU"), ("Homogeneity", "HU")],
    })


def p_noise(func, text):
    return parse_row_tables(func, text, {None: [("Noise", "HU")]})


def p_mtf(func, text):
    return parse_row_tables(func, text, {None: [("MTF 50%", "lp/cm"), ("MTF 10%", "lp/cm")]})


def p_contrast(func, text):
    return parse_row_tables(func, text, {None: [
        ("Contrast Water Value", "HU"), ("Contrast CT Air", "HU"), ("Contrast Scale", "1/HUcm")]})


# ----------------------------------------------------------------------------
# Single-row tables (Lightmarker, Sagittal/Coronal, Topogram)
# ----------------------------------------------------------------------------
def parse_point_rows(func, text, cols):
    tols_all = [(num(a), num(b)) for a, b in TOL_RE.findall(text)]
    n = len(cols)
    if len(tols_all) < n:
        return [review(func, "", f"Found {len(tols_all)} tolerance pairs, expected {n}", cols[0][0])]
    tols = tols_all[:n]
    last = list(TOL_RE.finditer(text))[n - 1]
    rest = collapse(MARKER_RE.sub(" ", text[last.end():]))
    pat = re.compile(rf"(.+?)\s+({NUM}(?:\s+{NUM}){{{n - 1}}})\s+({STATUS_WORDS})(?=\s|$)")
    results = []
    for m in pat.finditer(rest):
        values = [num(x) for x in m.group(2).split()]
        results.extend(evaluate(func, collapse(m.group(1)), cols, values, tols, REPORTED[m.group(3)]))
    if not results:
        results.append(review(func, "", "No result row found", cols[0][0]))
    return results


def p_lightmarker(func, text):
    return parse_point_rows(func, text, [("Lightmarker", "mm")])


def p_sagcor(func, text):
    return parse_point_rows(func, text, [("Sagittal Lightmarker", "mm"), ("Coronal Lightmarker", "mm")])


def p_topogram(func, text):
    return parse_point_rows(func, text, [("Topogram Positioning", "mm")])


# ----------------------------------------------------------------------------
# Table positioning
# ----------------------------------------------------------------------------
POS_RE = re.compile(
    rf"Position\s+(\d+)\s+({NUM})\s+({NUM})\s*…\s*({NUM})\s+({NUM})\s+({NUM})\s*…\s*({NUM})"
)


def p_table(func, text):
    results = []
    for chunk in re.split(r"(?=Position\s+\d+\b)", text):
        if not re.match(r"Position\s+\d+\b", chunk):
            continue
        markers = len(MARKER_RE.findall(chunk))
        m = POS_RE.search(collapse(MARKER_RE.sub(" ", chunk)))
        pos = re.match(r"Position\s+(\d+)", chunk).group(1)
        if not m:
            results.append(review(func, f"Position {pos}", "Could not parse row"))
            continue
        cv, clo, chi, sv, slo, shi = [num(x) for x in m.groups()[1:]]
        rows = [
            evaluate(func, f"Position {pos}", [("Table Positioning (Continuous)", "mm")], [cv], [(clo, chi)], None)[0],
            evaluate(func, f"Position {pos}", [("Table Positioning (Stepwise)", "mm")], [sv], [(slo, shi)], None)[0],
        ]
        any_fail = any(r["status"] == "FAIL" for r in rows)
        if (markers > 0) != any_fail:  # PDF fail-glyph disagrees with our arithmetic
            for r in rows:
                r["status"] = "REVIEW"
                r["details"] += f"; PDF fail-marker count={markers} but computed fail={any_fail}"
        results.extend(rows)
    if not results:
        results.append(review(func, "", "No position rows found"))
    return results


def p_tube(func, text):
    return [review(func, "", "Tube Voltage section contains data but its layout is not supported yet "
                              "(no sample available).", "Tube Voltage")]


def p_calibration(func, text):
    return []  # status only appears in the Summary page; used for cross-check


PARSERS = {
    "Calibration": p_calibration,
    "Lightmarker": p_lightmarker,
    "Sagittal/Coronal Lightmarker": p_sagcor,
    "Topogram Positioning": p_topogram,
    "Slice": p_slice,
    "Homogeneity": p_homog,
    "Noise": p_noise,
    "MTF": p_mtf,
    "Contrast": p_contrast,
    "Table Positioning": p_table,
    "Tube Voltage": p_tube,
}


# ----------------------------------------------------------------------------
# Cross-check against the Summary page
# ----------------------------------------------------------------------------
def crosscheck(results, summary):
    warns = []
    by_func = {}
    for r in results:
        by_func.setdefault(r["function"], []).append(r["status"])
    mapped = {"OK": "PASS", "Not OK": "FAIL", "Canceled": "CANCELED"}
    for func, rep in summary.items():
        if func == "Calibration":
            continue
        sts = by_func.get(func)
        if not sts:
            warns.append(f"{func}: Summary says '{rep}' but no results were parsed.")
            continue
        comp = ("CANCELED" if "CANCELED" in sts else "FAIL" if "FAIL" in sts
                else "REVIEW" if "REVIEW" in sts else "PASS")
        if comp == "REVIEW":
            warns.append(f"{func}: some rows need manual review.")
        elif comp != mapped.get(rep):
            warns.append(f"{func}: Summary says '{rep}' but parsed values give {comp}.")
    return warns


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------
def parse_ct_pdf(uploaded_file):
    pages = read_pdf_pages(uploaded_file)
    raw = "\n\n".join(pages)
    meta, warnings = extract_meta(raw)

    body = clean_text(strip_footers(raw))
    # pypdf prints "Application canceled by user." ABOVE the heading of the section it
    # belongs to; move it just below that heading line so it lands in the right section.
    body = re.sub(
        r"(Application cancell?ed by user\.?)[ \t]*\n(\d{1,2}[ \t]+(?:%s)\b[^\n]*\n)"
        % "|".join(re.escape(n) for n in SECTION_NAMES),
        r"\2\1\n", body)
    summary, ftimes = parse_summary(body)
    sections_map = split_sections(body)

    results = []
    for func, text in sections_map.items():
        data = after_test_data(text)
        try:
            if re.search(r"canceled by user|cancelled by user", data, re.I):
                results.append(make_result(func, func, "", None, "", None, None, "CANCELED",
                                           "Application canceled by user"))
            else:
                results.extend(PARSERS[func](func, data))
        except Exception as e:  # one broken section must not kill the whole report
            results.append(review(func, "", f"Parser error: {type(e).__name__}: {e}"))

    for r in results:
        r["func_start"] = ftimes.get(r["function"], "") or meta["timestamp_iso"]
    for name in summary:
        if name not in sections_map and name != "Calibration":
            warnings.append(f"Section '{name}' is in the Summary but its heading was not found.")
    warnings.extend(crosscheck(results, summary))

    meta["summary"] = summary
    meta["function_times"] = ftimes
    meta["warnings"] = warnings
    return meta, results, raw, sections_map


# ----------------------------------------------------------------------------
# Repeated tests: the result with the LATEST start time per function wins
# ----------------------------------------------------------------------------
STATUS_RANK = {"FAIL": 3, "REVIEW": 2, "CANCELED": 1, "PASS": 0}


def resolve_finals(df):
    """
    Adds columns `qc_date` and `attempt_status` to a history DataFrame.

    Per (scanner_id, qc_date, function), every (timestamp, func_start) pair is one attempt.
      * The attempt with the latest start time wins           -> FINAL
      * Older real attempts                                    -> SUPERSEDED
      * Canceled attempts when a real result exists            -> CANCELED_ATTEMPT
        (a canceled repeat never replaces a real earlier result)
      * All attempts canceled                                  -> latest one is FINAL (CANCELED)
      * Two different PDFs with the identical start time       -> CONFLICT (not guessed)
    A later FAIL still wins over an earlier PASS: the latest result is the result.
    Rows without a `function` (older history) are left as FINAL.
    """
    import pandas as pd

    out = df.copy()
    for c in ("function", "func_start"):
        if c not in out.columns:
            out[c] = ""
        out[c] = out[c].fillna("").astype(str)
    when_src = out["func_start"].where(out["func_start"].str.strip() != "", out["timestamp"].astype(str))
    out["_when"] = pd.to_datetime(when_src, errors="coerce")
    out["qc_date"] = out["_when"].dt.strftime("%Y-%m-%d").fillna("")
    out["attempt_status"] = "FINAL"
    if out.empty:
        return out

    keyed = out[out["function"].str.strip() != ""]
    for _, g in keyed.groupby(["scanner_id", "qc_date", "function"]):
        attempts = {}
        for idx, row in g.iterrows():
            attempts.setdefault((row["timestamp"], row["func_start"]), []).append(idx)
        if len(attempts) == 1:
            continue
        info = []
        for _, idxs in attempts.items():
            sub = out.loc[idxs]
            when = sub["_when"].iloc[0]
            when = when if pd.notna(when) else pd.Timestamp.min
            info.append({"idxs": idxs, "when": when, "canceled": bool((sub["status"] == "CANCELED").all())})
        real = [a for a in info if not a["canceled"]]
        pool = real if real else info
        latest = max(a["when"] for a in pool)
        winners = [a for a in pool if a["when"] == latest]
        for a in info:
            if a in winners:
                state = "FINAL" if len(winners) == 1 else "CONFLICT"
            elif a["canceled"] and real:
                state = "CANCELED_ATTEMPT"
            else:
                state = "SUPERSEDED"
            out.loc[a["idxs"], "attempt_status"] = state
    return out



APP_TITLE = "CT IEC Constancy QC Reporter"

# =========================================================
# CONFIG / SECRETS
# =========================================================
sec_github = {}
try:
    if hasattr(st, "secrets") and st.secrets:
        if "github" in st.secrets:
            sec_github = st.secrets["github"]
        else:
            sec_github = {
                "token": st.secrets.get("GITHUB_TOKEN") or st.secrets.get("token", ""),
                "owner": st.secrets.get("GITHUB_OWNER") or st.secrets.get("owner", ""),
                "repo": st.secrets.get("GITHUB_REPO") or st.secrets.get("repo", ""),
                "branch": st.secrets.get("GITHUB_BRANCH") or st.secrets.get("branch", "main"),
                "path": st.secrets.get("GITHUB_CSV_PATH") or st.secrets.get("path", "ct_qc_data/ct_qc_history.csv"),
            }
except Exception:
    sec_github = {}

DEFAULT_GITHUB_OWNER = sec_github.get("owner", "gmenikou")
DEFAULT_GITHUB_REPO = sec_github.get("repo", "ct-qc")
DEFAULT_GITHUB_BRANCH = sec_github.get("branch", "main")
DEFAULT_GITHUB_CSV_PATH = sec_github.get("path", "ct_qc_data/ct_qc_history.csv")
DEFAULT_GITHUB_TOKEN = sec_github.get("token", "")

DATA_DIR = Path("ct_qc_data")
LOCAL_HISTORY_CSV = DATA_DIR / "ct_qc_history.csv"
REPORTS_DIR = DATA_DIR / "reports"
CHARTS_DIR = DATA_DIR / "charts"
LOGO_PATH = DATA_DIR / "logo.png"
for _d in (DATA_DIR, REPORTS_DIR, CHARTS_DIR):
    _d.mkdir(exist_ok=True)

FUNC_ORDER = [n for n in SECTION_NAMES if n != "Calibration"]
STATUS_RANK = {"FAIL": 3, "CONFLICT": 3, "REVIEW": 2, "CANCELED": 1, "PASS": 0}
STATUS_COLOR = {"PASS": "#16a34a", "FAIL": "#dc2626"}  # everything else amber
AMBER = "#d97706"
SUMMARY_COLS = ["scanner_id", "qc_date", "function", "final_run", "source_file",
                "status", "attempts", "earlier_attempts"]
SUPERSEDED_STATES = ["SUPERSEDED", "CANCELED_ATTEMPT", "CONFLICT"]
DEDUPE_KEY = ["scanner_id", "timestamp", "func_start", "test_name", "sequence_label"]


# =========================================================
# HELPERS
# =========================================================
def build_scanner_id(site_name, scanner_name):
    raw = f"{str(site_name).strip()}__{str(scanner_name).strip()}".lower()
    return re.sub(r"[^a-z0-9]+", "_", raw).strip("_") or "unknown_scanner"


def sanitize_filename(text):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(text or "").strip()) or "file"


def format_num(v, digits=2):
    if v is None or pd.isna(v):
        return ""
    try:
        fv = float(v)
    except Exception:
        return str(v)
    if fv == 0:
        return "0"
    if abs(fv) < 0.01:
        return f"{fv:.7g}"
    if abs(fv - round(fv)) < 1e-9:
        return str(int(round(fv)))
    return f"{fv:.{digits}f}"


def short_time(iso):
    try:
        return pd.to_datetime(iso).strftime("%H:%M:%S")
    except Exception:
        return str(iso or "")


def mode_of(label):
    return str(label).split(" | ")[0]


def worst(statuses):
    statuses = [s for s in statuses if s]
    return max(statuses, key=lambda s: STATUS_RANK.get(s, 2)) if statuses else ""


def ct_sort_key(test_name):
    return (TEST_ORDER.index(test_name), "") if test_name in TEST_ORDER else (999, str(test_name))


def func_sort_key(func):
    return FUNC_ORDER.index(func) if func in FUNC_ORDER else 999


HISTORY_COLS = [
    "timestamp", "session_label", "site_name", "scanner_name", "scanner_id", "test_name",
    "value", "unit", "criteria", "status", "details", "source_file", "sequence_label",
    "function", "func_start", "tol_low", "tol_high",
]
NUM_COLS = ["value", "tol_low", "tol_high"]


def empty_history_df():
    return pd.DataFrame(columns=HISTORY_COLS)


def normalize_history_df(df):
    if df is None or df.empty:
        return empty_history_df()
    df = df.copy()
    for c in HISTORY_COLS:
        if c not in df.columns:
            df[c] = None
    for c in HISTORY_COLS:
        if c in NUM_COLS:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = df[c].fillna("").astype(str)
    missing = df["scanner_id"].str.strip() == ""
    if missing.any():
        df.loc[missing, "scanner_id"] = df.loc[missing].apply(
            lambda r: build_scanner_id(r["site_name"], r["scanner_name"]), axis=1)
    return df[HISTORY_COLS]


def merge_histories(*dfs):
    """Union of histories; identical rows are stored once (safe against double upload)."""
    frames = [normalize_history_df(d) for d in dfs if d is not None and not d.empty]
    if not frames:
        return empty_history_df()
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=DEDUPE_KEY, keep="last").reset_index(drop=True)


# =========================================================
# STORAGE (local + GitHub)
# =========================================================
def load_local_history():
    if LOCAL_HISTORY_CSV.exists():
        try:
            return normalize_history_df(pd.read_csv(LOCAL_HISTORY_CSV))
        except Exception:
            st.error("Could not read the local history file; showing empty history.")
    return empty_history_df()


def save_local_history(df):
    normalize_history_df(df).to_csv(LOCAL_HISTORY_CSV, index=False)


def github_is_ready(cfg):
    return bool(cfg and cfg.get("token") and cfg.get("owner") and cfg.get("repo") and cfg.get("path"))


def _gh_url(cfg):
    return f"https://api.github.com/repos/{cfg['owner']}/{cfg['repo']}/contents/{cfg['path']}"


def fetch_github_csv(cfg):
    """Returns (df, error_message). Raw media type works for files above 1 MB too."""
    if not github_is_ready(cfg):
        return None, "GitHub is not configured."
    headers = {"Authorization": f"Bearer {cfg['token']}", "Accept": "application/vnd.github.raw+json"}
    try:
        resp = requests.get(_gh_url(cfg), headers=headers, params={"ref": cfg.get("branch", "main")}, timeout=20)
    except Exception as e:
        return None, f"Network error: {e}"
    if resp.status_code == 404:
        return empty_history_df(), None
    if resp.status_code != 200:
        return None, f"GitHub returned {resp.status_code}: {resp.text[:200]}"
    try:
        return normalize_history_df(pd.read_csv(io.StringIO(resp.text))), None
    except Exception as e:
        return None, f"Could not parse CSV from GitHub: {e}"


def push_github_csv(cfg, df, message):
    """Returns (ok, message)."""
    if not github_is_ready(cfg):
        return False, "GitHub is not configured."
    headers = {"Authorization": f"Bearer {cfg['token']}"}
    branch = cfg.get("branch", "main")
    try:
        g = requests.get(_gh_url(cfg), headers=headers, params={"ref": branch}, timeout=20)
        sha = g.json().get("sha") if g.status_code == 200 else None
        payload = {
            "message": message,
            "content": base64.b64encode(normalize_history_df(df).to_csv(index=False).encode("utf-8")).decode(),
            "branch": branch,
        }
        if sha:
            payload["sha"] = sha
        p = requests.put(_gh_url(cfg), headers=headers, json=payload, timeout=30)
    except Exception as e:
        return False, f"Network error: {e}"
    if p.status_code in (200, 201):
        return True, "Pushed to GitHub."
    if p.status_code in (409, 422):
        return False, "GitHub conflict: the file changed remotely. Click 'Fetch History from GitHub' and commit again."
    return False, f"GitHub returned {p.status_code}: {p.text[:200]}"


# =========================================================
# BUILDING ROWS FROM A PARSED PDF
# =========================================================
def rows_from_parsed(meta, results, source_name, site, scanner, session_label):
    sid = build_scanner_id(site, scanner)
    ts = meta["timestamp_iso"] or datetime.now().isoformat(timespec="seconds")
    rows = []
    for r in results:
        rows.append({
            "timestamp": ts, "session_label": session_label, "site_name": site,
            "scanner_name": scanner, "scanner_id": sid, "test_name": r["test_name"],
            "value": r["value"], "unit": r["unit"], "criteria": r["criteria"],
            "status": r["status"], "details": r["details"], "source_file": source_name,
            "sequence_label": r["sequence_label"], "function": r["function"],
            "func_start": r.get("func_start") or ts, "tol_low": r["tol_low"], "tol_high": r["tol_high"],
        })
    return normalize_history_df(pd.DataFrame(rows))


# =========================================================
# SUMMARIES (shared by the UI and the PDF report)
# =========================================================
def function_summary(resolved):
    """One row per (scanner, day, function): which attempt is final, and what came before."""
    rows = []
    d = resolved[resolved["function"].str.strip() != ""]
    for (sid, day, func), g in d.groupby(["scanner_id", "qc_date", "function"], sort=False):
        fin = g[g["attempt_status"].isin(["FINAL", "CONFLICT"])]
        conflict = (fin["attempt_status"] == "CONFLICT").any()
        status = "CONFLICT" if conflict else worst(fin["status"])
        earlier = []
        for (ts, fs), a in g[~g.index.isin(fin.index)].groupby(["timestamp", "func_start"]):
            earlier.append(f"{short_time(fs)} {worst(a['status'])}")
        rows.append({
            "scanner_id": sid, "qc_date": day, "function": func,
            "final_run": short_time(fin["func_start"].iloc[0]) if len(fin) else "",
            "source_file": fin["source_file"].iloc[0] if len(fin) else "",
            "status": status,
            "attempts": g.groupby(["timestamp", "func_start"]).ngroups,
            "earlier_attempts": ", ".join(sorted(earlier)),
        })
    out = pd.DataFrame(rows, columns=SUMMARY_COLS)
    if not out.empty:
        out["_o"] = out["function"].map(func_sort_key)
        out = out.sort_values(["qc_date", "_o"]).drop(columns="_o").reset_index(drop=True)
    return out


def aggregate_rows(df):
    """Compact view: one line per (test, mode, tolerance) with n, min..max and worst status."""
    if df.empty:
        return []
    d = df.copy()
    d["mode"] = d["sequence_label"].map(mode_of)
    out = []
    for (test, mode, unit, lo, hi), g in d.groupby(
            ["test_name", "mode", "unit", "tol_low", "tol_high"], dropna=False, sort=False):
        vals = g["value"].dropna()
        rng = ""
        if len(vals):
            a, b = format_num(vals.min()), format_num(vals.max())
            rng = a if a == b else f"{a} to {b}"
        out.append({
            "test": test, "mode": mode, "n": len(g), "range": f"{rng} {unit}".strip(),
            "tolerance": str(g["criteria"].iloc[0]).replace("Tolerance: ", ""),
            "status": worst(g["status"]), "run": short_time(g["func_start"].iloc[0]),
        })
    out.sort(key=lambda r: ct_sort_key(r["test"]))
    return out


# =========================================================
# TREND PLOT  (final results only; failed earlier attempts as red x)
# =========================================================
def generate_trend_plot(resolved, scanner_id, test_name, mode):
    d = resolved[(resolved["scanner_id"] == scanner_id) & (resolved["test_name"] == test_name)].copy()
    d["mode"] = d["sequence_label"].map(mode_of)
    d = d[d["mode"] == mode].dropna(subset=["value", "_when"])
    if d.empty:
        return None
    fin = (d[d["attempt_status"] == "FINAL"].groupby("_when", as_index=False)
           .agg(value=("value", "mean"), lo=("tol_low", "last"), hi=("tol_high", "last")).sort_values("_when"))
    bad = d[(d["attempt_status"] != "FINAL") & (d["status"] == "FAIL")].groupby("_when", as_index=False)["value"].mean()
    fig, ax = plt.subplots(figsize=(7, 3))
    if len(fin):
        ax.plot(fin["_when"], fin["value"], marker="o", linestyle="-", color="#1f77b4", label="Final result")
        lo, hi = fin["lo"].dropna(), fin["hi"].dropna()
        if len(lo) and len(hi):
            ax.axhspan(lo.iloc[-1], hi.iloc[-1], color="#16a34a", alpha=0.12, label="Tolerance")
    if len(bad):
        ax.scatter(bad["_when"], bad["value"], marker="x", color="#dc2626", s=60, zorder=5,
                   label="Failed (repeated)")
    unit = d["unit"].iloc[0]
    ax.set_title(f"{test_name} - {mode} (mean of slices)", fontsize=10)
    ax.set_ylabel(unit, fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)
    plt.xticks(rotation=25, fontsize=8)
    plt.tight_layout()
    path = CHARTS_DIR / f"trend_{sanitize_filename(scanner_id)}_{sanitize_filename(test_name)}_{sanitize_filename(mode)}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def generate_comparison_plot(resolved, scanner_ids, test_name, mode, start_date=None, end_date=None):
    """Overlay final QC trends for several scanners on one shared axis.

    Values are averaged per QC date and scanner. Tolerance limits are drawn
    per scanner, so differing limits remain visible rather than being merged.
    """
    d = resolved[
        resolved["scanner_id"].isin(scanner_ids)
        & (resolved["test_name"] == test_name)
    ].copy()
    d["mode"] = d["sequence_label"].map(mode_of)
    d = d[(d["mode"] == mode) & (d["attempt_status"] == "FINAL")]
    d = d.dropna(subset=["value", "_when"])
    if start_date is not None:
        d = d[d["_when"].dt.date >= start_date]
    if end_date is not None:
        d = d[d["_when"].dt.date <= end_date]
    if d.empty:
        return None, "No final numeric measurements for this selection."

    units = sorted({str(u) for u in d["unit"].dropna() if str(u).strip()})
    if len(units) > 1:
        return None, "Selected systems report different units for this parameter: " + ", ".join(units)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    plotted = 0
    labels = {}
    for sid in scanner_ids:
        g = d[d["scanner_id"] == sid].copy()
        if g.empty:
            continue
        label_parts = g[["site_name", "scanner_name"]].drop_duplicates().iloc[0]
        label = f"{label_parts['site_name']} - {label_parts['scanner_name']}"
        labels[sid] = label
        g["date"] = g["_when"].dt.normalize()
        daily = (g.groupby("date", as_index=False)
                 .agg(value=("value", "mean"), lo=("tol_low", "mean"), hi=("tol_high", "mean")))
        date_col = "date"
        color = f"C{plotted % 10}"
        ax.plot(daily[date_col], daily["value"], marker="o", linewidth=2,
                color=color, label=label)
        if daily["lo"].notna().any():
            ax.plot(daily[date_col], daily["lo"], linestyle="--", linewidth=0.9,
                    alpha=0.65, color=color)
        if daily["hi"].notna().any():
            ax.plot(daily[date_col], daily["hi"], linestyle=":", linewidth=0.9,
                    alpha=0.8, color=color)
        plotted += 1

    if not plotted:
        plt.close(fig)
        return None, "No data available for the selected systems."
    ax.set_title(f"Cross-system comparison: {test_name} - {mode}", fontsize=11)
    ax.set_ylabel(units[0] if units else "Value", fontsize=9)
    ax.set_xlabel("QC date", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="best")
    ax.tick_params(axis="x", rotation=25, labelsize=8)
    fig.tight_layout()
    return fig, None


# =========================================================
# PDF REPORT  (function summary + final results + repeated attempts)
# =========================================================
def generate_pdf_report(day_df, output_path, logo_path=None):
    """day_df = resolved rows of ONE scanner on ONE QC day (all attempts)."""
    doc = SimpleDocTemplate(str(output_path), pagesize=A4, rightMargin=30, leftMargin=30,
                            topMargin=30, bottomMargin=30)
    ss = getSampleStyleSheet()
    title = ParagraphStyle("T", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=17,
                           leading=21, textColor=colors.HexColor("#0f172a"))
    h2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12,
                        leading=15, textColor=colors.HexColor("#0f172a"), spaceBefore=10)
    meta_s = ParagraphStyle("M", parent=ss["Normal"], fontName="Helvetica", fontSize=10, leading=14,
                            textColor=colors.HexColor("#334155"))
    cell = ParagraphStyle("C", parent=ss["Normal"], fontName="Helvetica", fontSize=8, leading=10,
                          textColor=colors.HexColor("#1e293b"))

    def P(text, style=cell):
        return Paragraph(escape(str(text)), style)

    def S(status):
        col = STATUS_COLOR.get(status, AMBER)
        return Paragraph(f'<font color="{col}"><b>{escape(str(status))}</b></font>', cell)

    def table(data, widths):
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#94a3b8")),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        return t

    story = []
    if logo_path and Path(logo_path).exists():
        story += [RLImage(str(logo_path), width=120, height=40), Spacer(1, 8)]
    story.append(Paragraph(escape(APP_TITLE), title))
    story.append(Paragraph("IEC Constancy Quality Control Report", meta_s))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1"), spaceAfter=10))

    if day_df.empty:
        doc.build(story)
        return output_path

    r0 = day_df.iloc[0]
    story.append(Paragraph(
        f"<b>Site:</b> {escape(r0['site_name'])}<br/><b>Scanner:</b> {escape(r0['scanner_name'])}<br/>"
        f"<b>QC date:</b> {escape(r0['qc_date'])}<br/>"
        f"<b>Session label:</b> {escape(r0['session_label'])}<br/>"
        f"<b>Source files:</b> {escape(', '.join(sorted(day_df['source_file'].unique())))}", meta_s))

    finals = day_df[day_df["attempt_status"].isin(["FINAL", "CONFLICT"])]
    older = day_df[day_df["attempt_status"].isin(SUPERSEDED_STATES)]
    fs = function_summary(day_df)

    story.append(Paragraph("Function summary (latest result per function)", h2))
    data = [[P("Function"), P("Final run"), P("Status"), P("Attempts"), P("Earlier attempts")]]
    for _, r in fs.iterrows():
        data.append([P(r["function"]), P(r["final_run"]), S(r["status"]), P(r["attempts"]), P(r["earlier_attempts"] or "-")])
    story.append(table(data, [150, 60, 60, 50, 200]))
    if (fs["status"] == "CONFLICT").any():
        story += [Spacer(1, 6), Paragraph(
            "<b>Warning:</b> some functions have two attempts with identical start times and need manual review.", meta_s)]

    story.append(Paragraph("Final results", h2))
    data = [[P("Test"), P("Mode / sequence"), P("n"), P("Result"), P("Tolerance"), P("Status"), P("Run")]]
    for r in aggregate_rows(finals):
        data.append([P(r["test"]), P(r["mode"]), P(r["n"]), P(r["range"]), P(r["tolerance"]), S(r["status"]), P(r["run"])])
    story.append(table(data, [100, 120, 22, 72, 88, 50, 50]))

    if not older.empty:
        story.append(Paragraph("Repeated tests - earlier attempts (kept for the record)", h2))
        data = [[P("Test"), P("Mode / sequence"), P("n"), P("Result"), P("Tolerance"), P("Status"), P("Run"), P("State")]]
        for r in aggregate_rows(older.assign(_k=older["attempt_status"])):
            data.append([P(r["test"]), P(r["mode"]), P(r["n"]), P(r["range"]), P(r["tolerance"]), S(r["status"]), P(r["run"]), P("")])
        # attach state per line (state is identical per attempt)
        st_map = older.assign(mode=older["sequence_label"].map(mode_of)).groupby(["test_name", "mode", "func_start"])["attempt_status"].first()
        for i, r in enumerate(aggregate_rows(older), start=1):
            state = ""
            for (t, m, f), v in st_map.items():
                if t == r["test"] and m == r["mode"] and short_time(f) == r["run"]:
                    state = v
                    break
            data[i][7] = P(state)
        story.append(table(data, [92, 108, 20, 66, 80, 46, 46, 56]))

    doc.build(story)
    return output_path


# =========================================================
# STREAMLIT UI
# =========================================================
def status_icon(s):
    return {"PASS": "PASS", "FAIL": "FAIL"}.get(s, s)


def main():
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)

    # ---------------- sidebar: GitHub ----------------
    with st.sidebar:
        st.header("GitHub Sync")
        secrets_ready = bool(DEFAULT_GITHUB_TOKEN and DEFAULT_GITHUB_OWNER and DEFAULT_GITHUB_REPO)
        if secrets_ready:
            st.success("Connected via Streamlit Secrets")
            box = st.expander("Override configuration")
        else:
            st.warning("Secrets not detected. Enter configuration:")
            box = st.container()
        cfg = {
            "token": box.text_input("GitHub Token", value=DEFAULT_GITHUB_TOKEN, type="password"),
            "owner": box.text_input("GitHub Owner", value=DEFAULT_GITHUB_OWNER),
            "repo": box.text_input("GitHub Repo", value=DEFAULT_GITHUB_REPO),
            "branch": box.text_input("GitHub Branch", value=DEFAULT_GITHUB_BRANCH),
            "path": box.text_input("CSV Path in Repo", value=DEFAULT_GITHUB_CSV_PATH),
        }
        st.markdown("---")
        if st.button("Fetch History from GitHub"):
            remote, err = fetch_github_csv(cfg)
            if err:
                st.error(err)
            else:
                merged = merge_histories(load_local_history(), remote)
                save_local_history(merged)
                st.success(f"History merged: {len(merged)} rows (local + GitHub).")
        debug = st.checkbox("Show parser debug", value=False)

    tab_upload, tab_dash, tab_hist = st.tabs(["Upload & Parse", "Dashboard & Trends", "History Database"])

    # ---------------- upload ----------------
    with tab_upload:
        st.subheader("Upload CT QC PDF report(s)")
        st.caption("Upload every PDF from the same QC day (including repeats). For each function, the result "
                   "with the latest start time is the final one; earlier attempts are kept as superseded.")
        files = st.file_uploader("Choose CT QC PDF(s)", type=["pdf"], accept_multiple_files=True)
        c1, c2 = st.columns(2)
        site_input = c1.text_input("Site Name (override, applies to all files)")
        scanner_input = c2.text_input("Scanner Name (override, applies to all files)")
        session_label = st.text_input("Session Label / Notes", value="Routine QC")

        if files:
            cache = st.session_state.setdefault("parse_cache", {})
            frames, parsed_info = [], []
            for f in files:
                key = (f.name, f.size)
                if key not in cache:
                    with st.spinner(f"Parsing {f.name} ..."):
                        cache[key] = parse_ct_pdf(f)
                meta, results, pdf_text, sections_map = cache[key]
                site = site_input.strip() or meta["site_name"] or "Unknown Site"
                scanner = scanner_input.strip() or meta["scanner_name"] or "Unknown Scanner"
                frames.append(rows_from_parsed(meta, results, f.name, site, scanner, session_label))
                parsed_info.append((f.name, meta, results, site, scanner, sections_map, pdf_text))

            new_df = merge_histories(*frames)

            serials = {m["serial_number"] for _, m, *_ in parsed_info if m["serial_number"]}
            if len(serials) > 1:
                st.error(f"These PDFs come from different scanners (serial numbers {sorted(serials)}).")
            if new_df["scanner_id"].nunique() > 1:
                st.warning("Files resolve to different scanner IDs (site/scanner name differs). "
                           "Each scanner is merged separately. Use the override fields to unify them.")

            for name, meta, results, site, scanner, sections_map, pdf_text in parsed_info:
                with st.expander(f"{name}  -  {site} / {scanner}  -  {meta['timestamp_iso'] or 'no timestamp'}"):
                    st.json({k: v for k, v in meta.items() if k not in ("summary", "function_times", "warnings")})
                    for w in meta["warnings"]:
                        st.warning(w)
                    rdf = pd.DataFrame(results)
                    if not rdf.empty:
                        s = rdf.groupby("function")["status"].agg(
                            lambda x: ", ".join(f"{k}:{v}" for k, v in x.value_counts().items())).reset_index()
                        s["start"] = s["function"].map(lambda f: short_time(meta["function_times"].get(f, "")))
                        st.dataframe(s, width="stretch")
                        with st.expander("Detailed measurement audit (values vs tolerance)"):
                            audit_cols = [
                                "function", "test_name", "sequence_label", "value", "unit",
                                "tol_low", "tol_high", "status", "reported_status", "details",
                            ]
                            available = [c for c in audit_cols if c in rdf.columns]
                            audit = rdf[available].copy()
                            audit = audit.rename(columns={
                                "sequence_label": "measurement / scan mode",
                                "tol_low": "lower limit", "tol_high": "upper limit",
                                "reported_status": "Siemens reported status",
                                "status": "calculated status",
                            })
                            st.dataframe(audit, width="stretch", hide_index=True)
                    if debug:
                        for k, v in sections_map.items():
                            st.code(f"### {k} ({len(v)} chars)\n{v[:300]}...")

            # preview of the merged outcome (new files + existing history)
            history_df = load_local_history()
            combined = merge_histories(history_df, new_df)
            resolved = resolve_finals(combined)
            days = set(zip(new_df["scanner_id"], resolve_finals(new_df)["qc_date"]))
            view = resolved[[(s, d) in days for s, d in zip(resolved["scanner_id"], resolved["qc_date"])]]
            fsum = function_summary(view)

            st.markdown("### Result per function after merging (latest start time wins)")
            if fsum.empty:
                st.info("No results parsed.")
            else:
                st.dataframe(fsum.drop(columns=["scanner_id"], errors="ignore"), width="stretch")
                nf = (fsum["status"] == "FAIL").sum()
                nr = fsum["status"].isin(["REVIEW", "CONFLICT"]).sum()
                nc = (fsum["status"] == "CANCELED").sum()
                if nf:
                    st.error(f"{nf} function(s) FAIL in their final result.")
                if nr:
                    st.warning(f"{nr} function(s) need manual review.")
                if nc:
                    st.info(f"{nc} function(s) were canceled and have no valid result.")
                if not (nf or nr or nc):
                    st.success("All final results PASS.")

            before = len(history_df)
            if st.button("Commit Results to History"):
                updated = merge_histories(history_df, new_df)
                added = len(updated) - before
                save_local_history(updated)
                if added == 0:
                    st.info("These results were already in the history; nothing added.")
                else:
                    st.success(f"Saved {added} new rows locally.")
                if added and github_is_ready(cfg):
                    ok, msg = push_github_csv(cfg, updated, f"QC results {datetime.now():%Y-%m-%d %H:%M}")
                    (st.success if ok else st.warning)(msg if ok else f"Saved locally, but GitHub push failed: {msg}")

    # ---------------- dashboard ----------------
    with tab_dash:
        st.subheader("QC Dashboard & Trends")
        history_df = load_local_history()
        if history_df.empty:
            st.info("No history records available. Upload a PDF report first.")
        else:
            resolved = resolve_finals(history_df)
            scanners = history_df[["scanner_id", "site_name", "scanner_name"]].drop_duplicates()
            options = {f"{r.site_name} - {r.scanner_name} ({r.scanner_id})": r.scanner_id for r in scanners.itertuples()}
            sid = options[st.selectbox("Select Scanner", list(options.keys()))]
            sc = resolved[resolved["scanner_id"] == sid]
            dates = sorted([d for d in sc["qc_date"].unique() if d], reverse=True)
            if dates:
                day = st.selectbox("QC date", dates)
                day_df = sc[sc["qc_date"] == day]
                st.markdown("### Result per function")
                fsum_day = function_summary(day_df)
                if fsum_day.empty:
                    st.info("This day was saved by an older version of the app (no per-function data), "
                            "so there is no per-function summary. The detail table below still shows the rows. "
                            "Re-upload the PDF to get the full view.")
                else:
                    st.dataframe(fsum_day.drop(columns=["scanner_id"], errors="ignore"), width="stretch")

                show_all = st.checkbox("Show earlier / superseded attempts in the detail table", value=False)
                shown = day_df if show_all else day_df[day_df["attempt_status"].isin(["FINAL", "CONFLICT"])]
                st.markdown("### Final results (compact)")
                agg = pd.DataFrame(aggregate_rows(shown))
                st.dataframe(agg, width="stretch")
                with st.expander("All individual rows"):
                    st.dataframe(shown.drop(columns=["_when"]), width="stretch")

                if st.button("Generate PDF Report"):
                    path = REPORTS_DIR / f"QC_Report_{sanitize_filename(sid)}_{day}.pdf"
                    generate_pdf_report(day_df, path, logo_path=LOGO_PATH if LOGO_PATH.exists() else None)
                    with open(path, "rb") as fh:
                        st.download_button("Download PDF Report", fh.read(), file_name=path.name, mime="application/pdf")

            st.markdown("### Parameter trends (final results; red x = failed attempt that was repeated)")
            tests = sorted(sc["test_name"].unique(), key=ct_sort_key)
            if tests:
                t = st.selectbox("Test", tests)
                modes = sorted(sc[sc["test_name"] == t]["sequence_label"].map(mode_of).unique())
                m = st.selectbox("Mode / sequence", modes)
                p = generate_trend_plot(resolved, sid, t, m)
                if p and p.exists():
                    st.image(str(p))
                else:
                    st.info("No numeric values to plot for this selection.")

            # Cross-system comparison: same parameter/mode, multiple scanner lines.
            st.markdown("### Compare different CT systems")
            st.caption("Select two or more systems to overlay their final QC results. "
                       "Solid lines are measured values; dashed/dotted lines show each system's "
                       "own lower/upper tolerance limits.")
            system_labels = {}
            for r in scanners.itertuples():
                system_labels[f"{r.site_name} - {r.scanner_name} ({r.scanner_id})"] = r.scanner_id
            selected_labels = st.multiselect(
                "Systems to compare", list(system_labels.keys()),
                default=list(system_labels.keys())[:min(3, len(system_labels))],
                key="cross_system_selection")
            selected_ids = list(dict.fromkeys(system_labels[x] for x in selected_labels))
            if len(selected_ids) < 2:
                st.info("Select at least two systems to display parallel trendlines.")
            else:
                comparison_data = resolved[resolved["scanner_id"].isin(selected_ids)].copy()
                comparison_data["mode"] = comparison_data["sequence_label"].map(mode_of)
                comparable_tests = []
                for test_name in sorted(comparison_data["test_name"].dropna().unique(), key=ct_sort_key):
                    test_rows = comparison_data[comparison_data["test_name"] == test_name]
                    systems_with_test = set(test_rows["scanner_id"].unique())
                    if len(systems_with_test) >= 2:
                        comparable_tests.append(test_name)
                if not comparable_tests:
                    st.warning("The selected systems do not yet share a common test parameter.")
                else:
                    comp_test = st.selectbox("Parameter to compare", comparable_tests, key="cross_test")
                    test_rows = comparison_data[comparison_data["test_name"] == comp_test]
                    comparable_modes = []
                    for mode_name in sorted(test_rows["mode"].dropna().unique()):
                        mode_rows = test_rows[test_rows["mode"] == mode_name]
                        if mode_rows["scanner_id"].nunique() >= 2:
                            comparable_modes.append(mode_name)
                    if not comparable_modes:
                        st.warning("This parameter has no scan mode/sequence represented on at least two systems.")
                    else:
                        comp_mode = st.selectbox("Mode / sequence to compare", comparable_modes, key="cross_mode")
                        eligible = test_rows[test_rows["mode"] == comp_mode]
                        min_day = eligible["_when"].dropna().dt.date.min()
                        max_day = eligible["_when"].dropna().dt.date.max()
                        date_cols = st.columns(2)
                        start_day = date_cols[0].date_input("From", value=min_day, key="cross_from")
                        end_day = date_cols[1].date_input("To", value=max_day, key="cross_to")
                        if start_day > end_day:
                            st.warning("The start date must be on or before the end date.")
                        else:
                            fig, error = generate_comparison_plot(
                                resolved, selected_ids, comp_test, comp_mode, start_day, end_day)
                            if error:
                                st.info(error)
                            else:
                                st.pyplot(fig, clear_figure=True, use_container_width=True)
                                plt.close(fig)
                                st.caption("Each point is the mean of that system's final measurements on that QC date. "
                                           "Tolerance lines are calculated separately for each system.")

    # ---------------- history ----------------
    with tab_hist:
        st.subheader("Complete History Database")
        history_df = load_local_history()
        if history_df.empty:
            st.info("History is empty.")
        else:
            resolved = resolve_finals(history_df).drop(columns=["_when"])
            st.dataframe(resolved, width="stretch")
            st.download_button("Download Full History CSV", history_df.to_csv(index=False).encode("utf-8"),
                               file_name="ct_qc_history.csv", mime="text/csv")


if __name__ == "__main__":
    main()
