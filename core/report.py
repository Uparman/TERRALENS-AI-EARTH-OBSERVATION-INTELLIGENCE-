"""TerraLens AI — themed HTML report generator (v2.1).

Self-contained reports (inline CSS, no external assets) that render offline and
print cleanly to paper or PDF. The person picks a *theme* (look & feel), a paper
size, an optional cover page and which sections to include. Every section tags
its content MEASURED / INFERRED / UNAVAILABLE / LIMITATION.
"""
from __future__ import annotations

import datetime
import html
import json as _json
from typing import Any, Dict, List, Optional

from . import config


def _esc(x: Any) -> str:
    return html.escape(str(x), quote=True)


_SANS = "'Segoe UI',system-ui,-apple-system,Roboto,'Helvetica Neue',Arial,sans-serif"
_SERIF = "Georgia,'Iowan Old Style','Times New Roman',serif"
_MONO = "ui-monospace,'SF Mono',Menlo,Consolas,monospace"

# Each theme = CSS variables + a little extra CSS.
THEMES: Dict[str, Dict[str, Any]] = {
    "academic": {
        "name": "Academic Paper",
        "best_for": "College / project submission",
        "description": "White paper, serif text, numbered headings, formal title page.",
        "swatches": ["#ffffff", "#1a1a1a", "#8c1d2f", "#f3f3f3"],
        "vars": dict(bg="#e9e9e9", paper="#ffffff", ink="#1a1a1a", dim="#555555", line="#c9c9c9",
                     acc="#8c1d2f", head="#111111", card="#f6f6f6", code="#f0f0f0",
                     ok="#1b6e3c", info="#1f4e8c", mute="#666666", warn="#9a5b00",
                     font=_SERIF, hfont=_SERIF),
        "css": "h1{font-weight:700}h2{border-bottom:1.5px solid var(--ink);text-transform:none;"
               "font-size:19px;letter-spacing:0}.kpi{background:none;border-radius:0}"
               "body{line-height:1.7}.cover{text-align:center;align-items:center}.meta-grid{text-align:left}",
    },
    "executive": {
        "name": "Executive Brief",
        "best_for": "Managers and clients",
        "description": "Clean white layout, navy header band, large key-figure cards.",
        "swatches": ["#ffffff", "#0f2742", "#1f6feb", "#eef3fb"],
        "vars": dict(bg="#eef1f6", paper="#ffffff", ink="#1b2433", dim="#5b6679", line="#dbe2ee",
                     acc="#1f6feb", head="#0f2742", card="#f3f6fb", code="#eaf0fa",
                     ok="#0e8a5f", info="#1f6feb", mute="#6b7790", warn="#b26a00",
                     font=_SANS, hfont=_SANS),
        "css": ".band{background:#0f2742;margin:-44px -52px 22px;padding:28px 52px}"
               ".band h1,.band .hdr{color:#fff}"
               ".cover{background:#0f2742;color:#fff;margin:-44px -52px 10px;padding:60px 52px}"
               ".cover h1,.cover .hdr,.cover .meta-grid dt,.cover .brand{color:#fff}"
               "h2{color:var(--head);border-color:var(--acc)}"
               "@media(max-width:640px){.band,.cover{margin:-22px -16px 16px;padding:22px 16px}}"
               "@media print{.band,.cover{margin:0 0 14px;padding:24px 26px}}",
    },
    "midnight": {
        "name": "Mission Control",
        "best_for": "On-screen review",
        "description": "Dark console look from the app. Prints with its dark background.",
        "swatches": ["#070b14", "#e6edf7", "#4da3ff", "#0d1424"],
        "vars": dict(bg="#04070d", paper="#0a101e", ink="#e6edf7", dim="#8ea0bd", line="#1e2a44",
                     acc="#4da3ff", head="#ffffff", card="#0d1424", code="#0a1120",
                     ok="#22d39a", info="#4da3ff", mute="#8ea0bd", warn="#ffb020",
                     font=_SANS, hfont=_SANS),
        "css": "",
    },
    "terra": {
        "name": "Terra Field Report",
        "best_for": "Environment and agriculture",
        "description": "Soft sage paper with deep forest-green serif headings.",
        "swatches": ["#f6f9f3", "#1d4a33", "#3f8f5f", "#e3ecdd"],
        "vars": dict(bg="#dfe8d9", paper="#f6f9f3", ink="#1f2a22", dim="#58685c", line="#cdd9c6",
                     acc="#2f7d52", head="#1d4a33", card="#e8f0e2", code="#e1eadb",
                     ok="#1f7a48", info="#2a6f97", mute="#6a7a6e", warn="#a15c00",
                     font=_SANS, hfont=_SERIF),
        "css": "h2{color:var(--head);border-bottom:2px solid var(--acc);text-transform:none;"
               "font-size:18px;letter-spacing:0}",
    },
    "blueprint": {
        "name": "Blueprint",
        "best_for": "Technical documentation",
        "description": "Engineering-drawing blue with monospaced headings and a faint grid.",
        "swatches": ["#0b3a6b", "#e8f3ff", "#7cc4ff", "#124b86"],
        "vars": dict(bg="#072a4e", paper="#0b3a6b", ink="#e8f3ff", dim="#a9cdf0", line="#2f6aa8",
                     acc="#7cc4ff", head="#ffffff", card="#124b86", code="#0a3461",
                     ok="#8ff0c0", info="#9ad3ff", mute="#a9cdf0", warn="#ffd479",
                     font=_SANS, hfont=_MONO),
        "css": "h2{color:var(--acc);border-bottom:1px dashed var(--acc)}"
               ".paper{background-image:linear-gradient(rgba(124,196,255,.07) 1px,transparent 1px),"
               "linear-gradient(90deg,rgba(124,196,255,.07) 1px,transparent 1px);background-size:24px 24px}",
    },
    "minimal": {
        "name": "Ink Saver",
        "best_for": "Printing on paper",
        "description": "Black on white, thin rules, no backgrounds. Lowest ink use.",
        "swatches": ["#ffffff", "#000000", "#444444", "#ffffff"],
        "vars": dict(bg="#f2f2f2", paper="#ffffff", ink="#000000", dim="#444444", line="#999999",
                     acc="#000000", head="#000000", card="#ffffff", code="#ffffff",
                     ok="#000000", info="#000000", mute="#444444", warn="#000000",
                     font=_SANS, hfont=_SANS),
        "css": ".kpi{background:#fff;border:1px solid #000;border-radius:0}"
               "h2{border-bottom:1px solid #000;text-transform:none;font-size:17px}"
               "code{border:1px solid #bbb}figure img{border:1px solid #000}",
    },
}
DEFAULT_THEME = "executive"

SECTION_KEYS = ["summary", "understanding", "landcover", "objects", "insights", "change",
                "visuals", "findings", "recommendations", "reliability", "methodology",
                "glossary", "queries", "evidence", "limitations", "repro"]
SECTION_TITLES = {
    "summary": "Executive summary", "understanding": "Understanding the satellite image",
    "landcover": "Land-cover analysis", "objects": "Object detection",
    "insights": "Vegetation health and environmental insights",
    "change": "Change detection", "visuals": "Visual evidence",
    "findings": "Important findings", "recommendations": "Recommended next steps",
    "reliability": "Confidence and reliability", "methodology": "Methodology explained",
    "glossary": "Technical terms explained", "queries": "Queries",
    "evidence": "Evidence trail", "limitations": "Limitations and warnings",
    "repro": "Reproducibility",
}
REPORT_LEVELS = {
    "simple": {
        "name": "Simple Report",
        "description": "Plain-language findings and practical caveats.",
        "sections": ["summary", "understanding", "landcover", "objects", "insights",
                     "change", "visuals", "findings", "recommendations", "reliability",
                     "limitations", "glossary"],
    },
    "detailed": {
        "name": "Detailed Report",
        "description": "Recommended: readable explanations plus supporting evidence.",
        "sections": SECTION_KEYS[:],
    },
    "technical": {
        "name": "Technical Report",
        "description": "Detailed algorithms, evidence, parameters, and reproducibility.",
        "sections": SECTION_KEYS[:],
    },
}


def list_themes() -> List[Dict[str, Any]]:
    return [{"id": k, "name": v["name"], "best_for": v["best_for"],
             "description": v["description"], "swatches": v["swatches"]}
            for k, v in THEMES.items()]


def list_report_levels() -> List[Dict[str, Any]]:
    return [{"id": key, "name": value["name"], "description": value["description"],
             "sections": value["sections"][:]}
            for key, value in REPORT_LEVELS.items()]


def _tag(kind: str) -> str:
    return f'<span class="tag {kind}">{kind}</span>'


def _theme_css(theme_id: str, paper: str) -> str:
    t = THEMES[theme_id]
    var_css = ";".join(f"--{k}:{val}" for k, val in t["vars"].items())
    size = "Letter" if paper == "letter" else "A4"
    return f"""
:root{{{var_css}}}
*{{box-sizing:border-box}}
html{{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.6 var(--font)}}
.paper{{max-width:900px;margin:0 auto 24px;background:var(--paper);padding:44px 52px;
border:1px solid var(--line);border-radius:6px;overflow:hidden}}
h1{{font-family:var(--hfont);font-size:28px;line-height:1.2;margin:0 0 6px;color:var(--head)}}
h2{{font-family:var(--hfont);font-size:15px;letter-spacing:.8px;text-transform:uppercase;color:var(--dim);
border-bottom:1px solid var(--line);padding-bottom:7px;margin:34px 0 12px;break-after:avoid}}
h3{{font-size:14px;margin:16px 0 6px;color:var(--head)}}
table{{width:100%;border-collapse:collapse;font-size:12.5px;margin:6px 0}}
td,th{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{color:var(--dim);font-weight:600;font-size:11.5px}}
code{{background:var(--code);padding:1px 6px;border-radius:4px;font-size:11.5px;font-family:{_MONO};word-break:break-word}}
.hdr{{color:var(--dim);font-size:12px}}
.tag{{display:inline-block;font-size:10px;font-weight:700;letter-spacing:.5px;border:1px solid currentColor;
border-radius:99px;padding:1px 9px;margin-left:8px;vertical-align:middle;text-transform:uppercase;font-family:{_SANS}}}
.tag.MEASURED{{color:var(--ok)}}.tag.INFERRED{{color:var(--info)}}
.tag.UNAVAILABLE{{color:var(--mute)}}.tag.LIMITATION{{color:var(--warn)}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:14px 0}}
.kpi{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:11px 13px}}
.kpi b{{display:block;font-size:21px;line-height:1.2;color:var(--head);font-variant-numeric:tabular-nums}}
.kpi span{{font-size:11px;color:var(--dim)}}
.bar{{height:6px;background:var(--code);border-radius:4px;overflow:hidden;margin-top:3px}}
.bar i{{display:block;height:100%}}
figure{{margin:14px 0;break-inside:avoid}}
figure img{{max-width:100%;border-radius:6px;border:1px solid var(--line)}}
figcaption{{color:var(--dim);font-size:12px;margin-top:6px}}
.qbox{{margin:8px 0;padding:9px 12px;border:1px solid var(--line);border-radius:7px;break-inside:avoid}}
.event{{margin:8px 0;padding:10px 12px;border:1px solid var(--line);border-left:4px solid var(--acc);
border-radius:6px;break-inside:avoid}}
.lvl{{font-weight:700;font-size:11px;color:var(--warn)}}
.cover{{min-height:70vh;display:flex;flex-direction:column;justify-content:center;gap:14px;
border-bottom:1px solid var(--line);padding-bottom:40px;margin-bottom:10px}}
.cover h1{{font-size:38px}}.cover .brand{{font-size:12px;letter-spacing:2px;color:var(--acc);font-weight:700}}
.meta-grid{{display:grid;grid-template-columns:130px 1fr;gap:3px 12px;font-size:13px;margin-top:10px}}
.meta-grid dt{{color:var(--dim)}}.meta-grid dd{{margin:0}}
.toc{{columns:2;column-gap:30px;font-size:13px;padding-left:18px;margin:8px 0}}
.toc a{{color:var(--ink);text-decoration:none}}.toc a:hover{{color:var(--acc)}}
.toolbar{{position:sticky;top:0;display:flex;justify-content:flex-end;padding:10px 14px;z-index:5}}
.toolbar button{{font:600 12px {_SANS};padding:7px 14px;border-radius:7px;border:1px solid var(--line);
background:var(--paper);color:var(--ink);cursor:pointer}}
.foot{{margin-top:34px;border-top:1px solid var(--line);padding-top:10px;font-size:11px;color:var(--dim)}}
@page{{size:{size};margin:15mm 14mm}}
@media(max-width:640px){{.paper{{padding:22px 16px;margin:0;border-radius:0}}.toc{{columns:1}}
.meta-grid{{grid-template-columns:100px 1fr}}}}
@media print{{
 body{{background:var(--paper)}}.paper{{margin:0;max-width:none;border:0;padding:0;border-radius:0}}
 .toolbar{{display:none}}tr,figure,.event,.qbox,.kpi{{break-inside:avoid}}
 .cover{{min-height:90vh;break-after:page}}.toc a{{color:inherit}}
 figure img{{max-height:230mm;object-fit:contain}}section h2{{break-after:avoid}}
}}
{t["css"]}
"""


def _summary_sentence(scene: dict, legend: list, counts: dict, change: Optional[dict],
                      insights: Optional[dict]) -> str:
    parts = []
    if scene.get("area_km2") is not None:
        parts.append(f"The analysed scene covers about {float(scene['area_km2']):.2f} km² "
                     f"at {scene.get('gsd', '—')} m per pixel.")
    top = sorted(legend, key=lambda l: -float(l.get("fraction", 0)))[:3]
    if top:
        parts.append("Most of the image is classified as " + ", ".join(
            f"{l.get('label', '').lower()} ({float(l.get('fraction', 0)) * 100:.1f}%)"
            for l in top) + ". These are image-based classifications, not field-verified land use.")
    n = [f"{counts.get(k, 0)} {lbl}" for k, lbl in
         (("water_regions", "water bodies"), ("vessels", "probable vessels"),
          ("linear", "linear structures")) if counts.get(k)]
    if n:
        parts.append("Detected: " + ", ".join(n) + ".")
    if change:
        parts.append(f"Comparing two dates, the analysis flagged "
                     f"{float(change.get('changed_fraction', 0)) * 100:.2f}% of pixels as changed "
                     f"(severity {change.get('severity', '—')}).")
    else:
        parts.append("Only one date was analysed, so change over time cannot be determined.")
    ev = ((insights or {}).get("change") or {}).get("events") or []
    if ev:
        parts.append("Largest change event: " + ev[0]["message"])
    return " ".join(parts)


def generate_html_report(title: str, session_summary: Dict[str, Any],
                         queries: List[Dict[str, Any]],
                         evidence: List[Dict[str, Any]],
                         images: Dict[str, str],
                         reproducibility: Dict[str, Any],
                         limitations: List[str],
                         methodology: Optional[List[str]] = None,
                         theme: str = DEFAULT_THEME,
                         options: Optional[Dict[str, Any]] = None,
                         insights: Optional[Dict[str, Any]] = None) -> str:
    opts = options or {}
    theme = theme if theme in THEMES else DEFAULT_THEME
    paper = "letter" if str(opts.get("paper", "a4")).lower() == "letter" else "a4"
    cover = bool(opts.get("cover", False))
    level = str(opts.get("level", "detailed")).lower()
    if level not in REPORT_LEVELS:
        level = "detailed"
    author = str(opts.get("author", ""))[:120]
    org = str(opts.get("org", ""))[:120]
    requested_sections = opts.get("sections")
    want = [s for s in (requested_sections or REPORT_LEVELS[level]["sections"])
            if s in SECTION_KEYS]
    title = (str(opts.get("title", "")).strip()[:160]) or title

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    scene = session_summary.get("scene", {})
    legend = session_summary.get("legend", [])
    counts = session_summary.get("counts", {})
    change = session_summary.get("change")
    insights = insights or {}
    veg = insights.get("vegetation") or {}
    chg = insights.get("change") or {}
    ingestion = session_summary.get("ingestion") or {}
    georeferenced = bool(session_summary.get("georeferenced"))

    def plain_class_explanation(label: str) -> str:
        key = label.lower()
        if "bare soil" in key or "barren" in key:
            return ("Pixels that look like exposed soil, sand, rock, dry ground, or harvested fields. "
                    "This does not prove that the land is damaged or unsuitable for farming.")
        if "dense vegetation" in key:
            return "Pixels with a strong vegetation-like colour pattern; this is not a field-verified forest inventory."
        if "sparse vegetation" in key or "cropland" in key:
            return "Pixels with a weaker vegetation-like pattern, which may include crops, grass, or shrubs."
        if "built-up" in key or "impervious" in key:
            return "Pixels that look like buildings or hard surfaces such as roads and concrete."
        if "water" in key:
            return "Pixels with colours and texture consistent with water."
        if "cloud" in key or "snow" in key:
            return "Bright pixels that may be cloud, snow, or ice."
        if "shadow" in key:
            return "Dark pixels that may be shadows; dark surfaces can sometimes look similar."
        return "A visual category inferred from the image; check the map and source imagery."

    def leg_rows() -> str:
        return "".join(
            f"<tr><td><span style='display:inline-block;width:11px;height:11px;border-radius:3px;"
            f"background:{_esc(l.get('color', ''))}'></span> {_esc(l.get('label', ''))}"
            f"<div class='bar'><i style='width:{float(l.get('fraction', 0)) * 100:.1f}%;"
            f"background:{_esc(l.get('color', ''))}'></i></div></td>"
            f"<td style='text-align:right'>{float(l.get('fraction', 0)) * 100:.1f}%</td>"
            f"<td style='text-align:right'>{float(l.get('area_km2', 0)):.3f} km²</td></tr>"
            for l in legend)

    def ev_rows() -> str:
        rows = []
        for e in evidence[:80]:
            v = e.get("value")
            if isinstance(v, (dict, list)):
                v = _json.dumps(v)[:300]
            rows.append(f"<tr><td><code>{_esc(e.get('evidence_id', ''))}</code></td><td>{_esc(e.get('type', ''))}</td>"
                        f"<td>{_esc(e.get('note') or e.get('source', ''))}</td><td><code>{_esc(v)}</code></td>"
                        f"<td style='font-size:11px'>{_esc(e.get('method', ''))}</td></tr>")
        return "".join(rows) or "<tr><td colspan=5>No evidence recorded.</td></tr>"

    def q_rows() -> str:
        return "".join(
            f"<div class='qbox'><div class='hdr'>Q: {_esc(q.get('query', ''))}</div>"
            f"<div style='font-size:12px;margin-top:4px'>intent <code>{_esc(q.get('intent', ''))}</code> · "
            f"confidence {_esc(q.get('confidence', '—'))} · {_esc(q.get('ms', '—'))} ms</div></div>"
            for q in queries[-20:]) or "<p>No queries asked in this session.</p>"

    def img(key: str, cap: str, tag: str) -> str:
        uri = images.get(key, "")
        return (f"<figure><img src='{uri}' alt='{_esc(cap)}'/><figcaption>{_esc(cap)}{_tag(tag)}"
                f"</figcaption></figure>") if uri else ""

    technical_methodology = methodology or [
        "Ingest and validate the raster; record checksum, dimensions and band layout.",
        "Resample to analysis resolution (≤1024 px); stretch 16-bit inputs.",
        "Compute spectral and textural features (NDVI family, or RGB proxies when no NIR).",
        "MiniBatch k-means segmentation with physics-rule class labelling.",
        "Classical detectors: connected regions, contrast blobs, Hough lines.",
        "Bi-temporal path: ORB/RANSAC registration, histogram matching, CVA + Otsu.",
        "Insights: vegetation-health zones and classified change events.",
        "Natural-language plan → deterministic tools → grounded answer with overlay."]
    simple_methodology = [
        "The image is checked and resized for analysis; its original size and file details are recorded.",
        "The system measures visible colour and texture patterns in the pixels.",
        "Pixels with similar patterns are grouped and assigned likely land-cover labels.",
        "Separate image-pattern checks identify possible objects and line-like features.",
        "If two dates are supplied, the images are aligned and compared for possible changes.",
        "The report labels results as measured or inferred and records known limitations.",
    ]
    meth = "".join(f"<li>{_esc(s)}</li>" for s in
                   (simple_methodology if level == "simple" else technical_methodology))

    def ins_html() -> str:
        out = []
        if veg.get("available"):
            class_veg_area = sum(float(l.get("area_km2", 0)) for l in legend
                                 if "vegetation" in str(l.get("label", "")).lower())
            out.append(f"<h3>Vegetation screening {_tag('INFERRED')}</h3>"
                       f"<p>The land-cover model classified {class_veg_area:.3f} km² as vegetation. "
                       f"The vegetation screening examined {veg['vegetation_km2']:.3f} km² "
                       f"({veg['vegetation_fraction'] * 100:.1f}% of the scene) after excluding "
                       f"pixels in those classes that did not pass its green-pixel check. "
                       "These values describe different processing subsets and should not be read "
                       "as contradictory totals.</p>"
                       f"<p>{_esc(veg['basis'])} {_esc(veg['note'])}</p>"
                       "<table><tr><th>Zone</th><th style='text-align:right'>Area</th>"
                       "<th style='text-align:right'>Share of vegetation</th></tr>" +
                       "".join(f"<tr><td>{_esc(z['zone'].title())}</td><td style='text-align:right'>"
                               f"{z['area_km2']:.3f} km²</td><td style='text-align:right'>"
                               f"{z['share_of_vegetation'] * 100:.1f}%</td></tr>" for z in veg["zones"]) + "</table>")
            if veg.get("watch_cells"):
                out.append(f"<p class='hdr'>Watch cells (highest stressed share, grid {_esc(veg['grid'])}): " +
                           ", ".join(f"<b>{_esc(c['cell'])}</b> {c['stressed_fraction'] * 100:.0f}%"
                                     for c in veg["watch_cells"]) + ".</p>")
            out.append(img("vegetation", "Vegetation-health zones (green healthy, amber moderate, red stressed).",
                           "INFERRED"))
        elif veg:
            out.append(f"<p>{_tag('UNAVAILABLE')} {_esc(veg.get('reason', ''))}</p>")
        if chg.get("available"):
            out.append(f"<h3>Change events {_tag('INFERRED')}</h3><p>{_esc(chg['summary'])}</p>")
            for e in chg["events"]:
                out.append(f"<div class='event'><b>{_esc(e['title'])}</b> "
                           f"<span class='lvl'>{_esc(e['level'])}</span><br/>{_esc(e['message'])}"
                           f"<div class='hdr'>{_esc(e['basis'])}</div></div>")
            out.append(img("events", "Change-event overlay on the later scene.", "INFERRED"))
        return "".join(out) or "<p>No insight analyses available for this session.</p>"

    def change_html() -> str:
        if not change:
            return ("<p>Change detection needs two images of the same area from different dates. "
                    "Only one image was provided, so this report cannot determine whether land "
                    "cover increased, decreased, or changed over time.</p>")
        return (f"<p>Changed fraction: <b>{float(change.get('changed_fraction', 0)) * 100:.2f}%</b> · "
                f"severity <b>{_esc(change.get('severity', '—'))}</b>. This is the share flagged by "
                "the image-comparison algorithm, not a confirmed real-world change.<br/>"
                f"Image alignment method: {_esc(change.get('registration', '—'))}</p>")

    objects_html = (
        "<table><tr><th>Detector</th><th style='text-align:right'>Count</th></tr>"
        f"<tr><td>Water regions</td><td style='text-align:right'>{counts.get('water_regions', '—')}</td></tr>"
        f"<tr><td>Probable vessels</td><td style='text-align:right'>{counts.get('vessels', '—')}</td></tr>"
        f"<tr><td>Bright targets</td><td style='text-align:right'>{counts.get('bright_targets', '—')}</td></tr>"
        f"<tr><td>Linear structures</td><td style='text-align:right'>{counts.get('linear', '—')}</td></tr></table>"
        "<p>These are candidate features, not confirmed objects. “Bright targets” are compact bright "
        "spots that might be vehicles, rooftops, or equipment. “Linear structures” are elongated "
        "patterns that might be roads, canals, or other edges. Review the detection map before "
        "drawing conclusions; the detector does not verify each feature.</p>")

    kpis = [(f"{float(scene.get('area_km2', 0)):.2f} km²", "scene footprint"),
            (f"{scene.get('gsd', '—')} m", "ground sample distance")]
    if legend:
        t0 = max(legend, key=lambda l: float(l.get("fraction", 0)))
        kpis.append((f"{float(t0.get('fraction', 0)) * 100:.1f}%", f"top class: {t0.get('label', '')}"))
    if change:
        kpis.append((f"{float(change.get('changed_fraction', 0)) * 100:.2f}%", "scene changed"))
    kpi_html = "<div class='kpis'>" + "".join(
        f"<div class='kpi'><b>{_esc(a)}</b><span>{_esc(b)}</span></div>" for a, b in kpis) + "</div>"

    bodies = {
        "summary": (kpi_html + f"<p>{_esc(_summary_sentence(scene, legend, counts, change, insights))}</p>"
                    "<p>Percentages and areas below are computed from image pixels. Land-cover labels, "
                    "vegetation screening, and object detections are computer-generated estimates, "
                    "not on-the-ground confirmation.</p>", "MEASURED"),
        "understanding": (
            f"<p>This image is <b>{_esc(scene.get('name', 'the supplied scene'))}</b>, "
            f"{scene.get('width', '—')} × {scene.get('height', '—')} pixels, analysed over about "
            f"{float(scene.get('area_km2', 0)):.2f} km² using the supplied scale of "
            f"{_esc(scene.get('gsd', '—'))} metres per pixel.</p>"
            f"<p>{'Geographic coordinates are available from the source metadata.' if georeferenced else 'The source did not provide usable geographic coordinates. Locations and boxes in this report are image-pixel positions, not map coordinates.'} "
            f"Image format: {_esc(ingestion.get('format', 'unavailable'))}; bands: "
            f"{_esc(ingestion.get('bands', 'unavailable'))}; NIR band: "
            f"{'present' if scene.get('has_nir') else 'not present'}.</p>"
            "<p>Land cover means the visible material on the ground, such as vegetation, water, "
            "soil, or built surfaces. The labels are inferred from pixel appearance.</p>",
            "MEASURED"),
        "methodology": (f"<ol>{meth}</ol>", "INFERRED"),
        "landcover": (
            "<table><tr><th>What the image is classified as</th><th>Plain-language meaning</th>"
            "<th style='text-align:right'>Share</th><th style='text-align:right'>Area</th></tr>"
            + "".join(
                f"<tr><td>{_esc(l.get('label', ''))}</td>"
                f"<td>{_esc(plain_class_explanation(str(l.get('label', ''))))}</td>"
                f"<td style='text-align:right'>{float(l.get('fraction', 0)) * 100:.1f}%</td>"
                f"<td style='text-align:right'>{float(l.get('area_km2', 0)):.3f} km²</td></tr>"
                for l in legend)
            + "</table><p>“Bare soil / barren” describes how pixels look; it does not establish soil quality, "
            "fertility, land ownership, or whether the area is suitable for farming.</p>",
            "MEASURED"),
        "objects": (objects_html, "MEASURED"),
        "change": (change_html(), "MEASURED" if change else "UNAVAILABLE"),
        "insights": (ins_html(), "INFERRED"),
        "visuals": ((img("original", "Original scene (analysis resolution).", "MEASURED") +
                     img("landcover", "Land-cover overlay (algorithmically inferred classes).", "INFERRED") +
                     img("veg", "Vegetation-index map.", "MEASURED") +
                     img("detections", "Candidate detections, not confirmed objects.", "INFERRED") +
                     img("t2", "Second-date image, when supplied.", "MEASURED") +
                     img("change", "Change map (before/after comparison).", "INFERRED")) or
                    "<p>No images available.</p>", "MEASURED"),
        "queries": (q_rows(), "MEASURED"),
        "evidence": ("<table><tr><th>ID</th><th>Type</th><th>Item</th><th>Value</th><th>Method</th></tr>"
                     f"{ev_rows()}</table>", "MEASURED"),
        "limitations": ("<ul>" + ("".join(f"<li>{_esc(s)}</li>" for s in limitations) or "<li>None recorded.</li>")
                        + "</ul>", "LIMITATION"),
        "findings": (
            "<ul>" + "".join(
                f"<li><b>{_esc(l.get('label', ''))}: "
                f"{float(l.get('fraction', 0)) * 100:.1f}% "
                f"({float(l.get('area_km2', 0)):.3f} km²).</b> "
                f"{_esc(plain_class_explanation(str(l.get('label', ''))))}</li>"
                for l in sorted(legend, key=lambda row: -float(row.get("fraction", 0)))[:3])
            + "".join(
                f"<li>{int(counts.get(k, 0))} candidate {label} detected; individual items are not verified.</li>"
                for k, label in (("linear", "linear features"), ("bright_targets", "bright targets"))
                if counts.get(k))
            + (f"<li>{float(change.get('changed_fraction', 0))*100:.2f}% of image pixels were flagged "
               f"for change between the two supplied dates.</li>" if change else
               "<li>No time-based finding is available because a second date was not provided.</li>")
            + "</ul>", "INFERRED"),
        "recommendations": (
            "<ul><li>Check the classified map against the original image, especially for areas important to your decision.</li>"
            "<li>Use field observations or trusted reference data before treating inferred land-cover classes or detections as confirmed.</li>"
            + ("<li>For change conclusions, compare well-aligned images of the same area from known dates and review the change overlay.</li>"
               if change else "<li>To assess change over time, provide a second image of the same area from another date.</li>")
            + ("<li>If map coordinates are needed, provide a georeferenced image; this report currently uses image-pixel positions.</li>"
               if not georeferenced else "")
            + "<li>Use local environmental, agricultural, or planning expertise before taking action; this image analysis alone cannot determine land condition or suitability.</li></ul>",
            "INFERRED"),
        "reliability": (
            f"<p><b>Measured:</b> pixel counts, percentages, image dimensions, and areas derived using the supplied "
            f"ground scale ({_esc(scene.get('gsd', '—'))} m/px).</p>"
            "<p><b>Inferred:</b> land-cover labels, vegetation screening zones, candidate objects, and any change-event descriptions. "
            "They are algorithmic interpretations and have not been independently ground-truth validated.</p>"
            f"<p><b>Data quality:</b> classification quality is {_esc((session_summary.get('quality') or {}).get('label', 'not recorded'))}. "
            f"{'A near-infrared (NIR) band was available.' if scene.get('has_nir') else 'No near-infrared (NIR) band was available; vegetation assessment uses visible-colour information and cannot provide absolute plant-health measurements.'}</p>",
            "INFERRED"),
        "glossary": (
            "<dl>"
            "<dt><b>Land cover</b></dt><dd>What appears to cover the ground: for example water, plants, soil, or buildings.</dd>"
            "<dt><b>GSD (ground sampling distance)</b></dt><dd>How much ground distance one image pixel represents.</dd>"
            "<dt><b>Impervious surface</b></dt><dd>A hard surface, such as a roof or pavement, that does not readily absorb water.</dd>"
            "<dt><b>VARI</b></dt><dd>A vegetation-related index calculated from visible red, green, and blue colours.</dd>"
            "<dt><b>NDVI</b></dt><dd>A vegetation index using red and near-infrared light; it is unavailable when the image has no NIR band.</dd>"
            "<dt><b>Georeferencing</b></dt><dd>Connecting image pixels to real-world map coordinates.</dd>"
            "<dt><b>K-means</b></dt><dd>A method that groups pixels with similar measured characteristics; it does not know the true ground type.</dd>"
            "<dt><b>Hough transform</b></dt><dd>A pattern-finding method that can identify line-like shapes in an image.</dd>"
            "<dt><b>Registration</b></dt><dd>Aligning two images of the same place so corresponding pixels can be compared.</dd>"
            "<dt><b>Confidence / quality</b></dt><dd>A pipeline quality indicator, not a guarantee that a label is correct.</dd>"
            "</dl>", "INFERRED"),
        "repro": ("<table>" + "".join(f"<tr><td>{_esc(k)}</td><td><code>{_esc(v)}</code></td></tr>"
                                      for k, v in reproducibility.items()) +
                  "</table><p class='hdr'>Reproduce with the same input checksum, parameters and pipeline "
                  "version. Deterministic stages use seed 42.</p>", "MEASURED"),
    }
    chosen = [k for k in SECTION_KEYS if k in want]
    sec_html, toc = [], []
    for n, k in enumerate(chosen, 1):
        body, tag = bodies[k]
        toc.append(f"<li><a href='#s-{k}'>{_esc(SECTION_TITLES[k])}</a></li>")
        sec_html.append(f"<section id='s-{k}'><h2>{n} · {_esc(SECTION_TITLES[k])} {_tag(tag)}</h2>{body}</section>")

    info = (f"Scene: {_esc(scene.get('name', '—'))} · {scene.get('width', '—')}×{scene.get('height', '—')} px · "
            f"GSD {scene.get('gsd', '—')} m · footprint {scene.get('area_km2', '—')} km² · "
            f"spectral basis {_esc(scene.get('veg_index', '—'))} / {_esc(scene.get('water_index', '—'))}")
    cover_html = top = ""
    if cover:
        rows = [("Prepared by", author), ("Organisation", org), ("Date", now),
                ("Scene", scene.get("name", "—")), ("Software", f"{config.PRODUCT} v{config.VERSION}")]
        meta = "".join(f"<dt>{_esc(a)}</dt><dd>{_esc(b)}</dd>" for a, b in rows if b)
        cover_html = (f"<div class='cover'><div class='brand'>{_esc(config.PRODUCT.upper())} · "
                      f"EARTH OBSERVATION REPORT</div><h1>{_esc(title)}</h1>"
                      f"<p class='hdr'>{info}</p><dl class='meta-grid'>{meta}</dl></div>")
    else:
        cls = "band" if theme == "executive" else ""
        top = (f"<div class='{cls}'><p class='hdr'>{_esc(config.PRODUCT.upper())} · EARTH OBSERVATION "
               f"INTELLIGENCE · v{config.VERSION} · generated {now}"
               f"{' · ' + _esc(author) if author else ''}</p><h1>{_esc(title)}</h1>"
               f"<p class='hdr'>{info}</p></div>")
    toc_html = f"<h2>Contents</h2><ol class='toc'>{''.join(toc)}</ol>" if len(chosen) > 3 else ""
    foot = (f"<div class='foot'>{_esc(config.PRODUCT)} v{config.VERSION} · theme: "
            f"{_esc(THEMES[theme]['name'])} · generated {now}</div>")

    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'/>"
            f"<title>{_esc(config.PRODUCT)} Report</title>"
            f"<style>{_theme_css(theme, paper)}</style></head><body>"
            f"<div class='toolbar'><button onclick='window.print()'>Print / Save as PDF</button></div>"
            f"<main class='paper'>{cover_html}{top}{toc_html}{''.join(sec_html)}{foot}</main></body></html>")
