"""
ct_parser.py - parser for Siemens SOMATOM "IEC Constancy / IEC Constancy Reference"
PDF reports (tested on a SOMATOM go.Top report, 46 pages, VB20A).

Design rules
------------
* Tolerances are read from the PDF as numeric low/high limits.
* Status is COMPUTED from value vs limits (never assumed).
* The PDF's own reported status (In Tol./Out Tol./OK/Not OK) and the Summary page are
  used only as a cross-check. Any disagreement -> status "REVIEW" + a warning.
* Nothing is invented. If something cannot be parsed -> a "REVIEW" row, not a "PASS".
* Statuses: PASS, FAIL, REVIEW, CANCELED.

Public API (same return shape as the old parse_ct_pdf):
    meta, results, text, sections_map = parse_ct_pdf(file_or_path)
"""
import re
import sys
from datetime import datetime

from pypdf import PdfReader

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


def make_result(func, test, label, value, unit, lo, hi, status, details):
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
        out.append(make_result(func, name, label, v, unit, lo, hi, status, details))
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


# ----------------------------------------------------------------------------
# CLI:  python ct_parser.py report.pdf
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ct_parser.py report.pdf")
        sys.exit(1)

    path = sys.argv[1]
    meta, results, _, secs = parse_ct_pdf(path)
    print("META:", {k: v for k, v in meta.items() if k not in ("summary", "warnings")})
    print("SUMMARY (from PDF):", meta["summary"])
    print("SECTIONS:", list(secs))
    from collections import Counter
    c = Counter((r["function"], r["status"]) for r in results)
    for (f, s), n in sorted(c.items()):
        print(f"  {f:32s} {s:9s} {n}")
    print("\nNON-PASS ROWS:")
    for r in results:
        if r["status"] != "PASS":
            print(f"  [{r['status']}] {r['test_name']} | {r['sequence_label']} | {r['value']} | {r['criteria']} | {r['details']}")
    print("\nWARNINGS:")
    for w in meta["warnings"]:
        print("  -", w)
    print(f"\nTOTAL ROWS: {len(results)}")
