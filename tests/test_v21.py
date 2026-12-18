"""v2.1: report themes, vegetation health, change insights, GeoJSON, Ollama guard."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

import app as app_mod
from core import ai_reasoning
from core.report import THEMES

client = TestClient(app_mod.app)


def _sess(name="delta_t1.png", name2="delta_t2.png"):
    d = {"name": name, "gsd": "10", "k": "7"}
    if name2:
        d["name2"] = name2
    r = client.post("/api/analyze_sample", data=d)
    assert r.status_code == 200, r.text[:200]
    return r.json()["session"]


@pytest.fixture(scope="module")
def pair():
    return _sess()


def test_theme_registry():
    t = client.get("/api/report/themes").json()["data"]
    assert {x["id"] for x in t["themes"]} == set(THEMES) and len(THEMES) == 6
    assert "evidence" in t["sections"]


@pytest.mark.parametrize("theme", list(THEMES))
def test_every_theme_renders(pair, theme):
    r = client.get("/api/report", params={"session": pair, "theme": theme})
    assert r.status_code == 200
    assert "TerraLens AI Report" in r.text and THEMES[theme]["name"] in r.text
    assert "@page" in r.text and "Executive summary" in r.text


def test_report_options_and_escaping(pair):
    r = client.get("/api/report", params={
        "session": pair, "theme": "academic", "cover": "true", "paper": "letter",
        "author": "<script>x</script>", "org": "BCA Dept", "sections": "summary,landcover"})
    assert "size:Letter" in r.text and "BCA Dept" in r.text
    assert "<script>x</script>" not in r.text and "&lt;script&gt;" in r.text
    assert "Evidence trail" not in r.text and "Land-cover statistics" in r.text


def test_report_audience_levels(pair):
    info = client.get("/api/report/themes").json()["data"]
    levels = {item["id"] for item in info["report_levels"]}
    assert levels == {"simple", "detailed", "technical"}

    simple = client.get("/api/report", params={"session": pair, "level": "simple"})
    assert simple.status_code == 200
    assert "Plain-language meaning" in simple.text
    assert "farmland" in simple.text
    assert "Evidence trail" not in simple.text

    technical = client.get("/api/report", params={"session": pair, "level": "technical"})
    assert technical.status_code == 200
    assert "Evidence trail" in technical.text
    assert "K-means" in technical.text
    assert client.get("/api/report", params={"session": pair, "level": "unknown"}).status_code == 400


def test_report_download_header_and_bad_theme(pair):
    r = client.get("/api/report", params={"session": pair, "theme": "blueprint", "download": "true"})
    assert "attachment" in r.headers["content-disposition"]
    assert 'filename="terralens-report-blueprint.html"' in r.headers["content-disposition"]
    assert "<title>TerraLens AI Report</title>" in r.text
    assert client.get("/api/report", params={"session": pair, "theme": "nope"}).status_code == 400


def test_change_insights_on_demo_pair(pair):
    d = client.get("/api/insights", params={"session": pair}).json()["data"]
    chg = d["change"]
    assert chg["available"] and chg["events"]
    for e in chg["events"]:
        assert e["tag"] == "INFERRED" and e["area_km2"] > 0 and e["level"] in ("LOW", "MEDIUM", "HIGH")
    # the demo's known edit is vegetation -> bare ground (clearings)
    assert "vegetation_loss" in {e["id"] for e in chg["events"]}
    assert d["vegetation"]["available"] and "events" in d["images"]
    assert abs(sum(z["share_of_vegetation"] for z in d["vegetation"]["zones"]) - 1) < 0.01


def test_single_date_has_no_change_events():
    s = _sess("harbour_port.png", None)
    d = client.get("/api/insights", params={"session": s}).json()["data"]
    assert d["change"]["available"] is False
    report = client.get("/api/report", params={"session": s, "level": "simple"})
    assert "Only one image was provided" in report.text
    assert "image-pixel positions, not map coordinates" in report.text


def test_geojson_is_honest_and_valid(pair):
    r = client.get("/api/export/geojson", params={"session": pair, "layer": "all"})
    gj = json.loads(r.text)
    assert gj["type"] == "FeatureCollection" and gj["features"]
    assert gj["terralens"]["georeferenced"] is False and "image-space" in gj["terralens"]["coordinate_space"]
    assert client.get("/api/export/geojson", params={"session": pair, "layer": "x"}).status_code == 422


def test_ollama_guard_rejects_invented_numbers(monkeypatch):
    class H(BaseHTTPRequestHandler):
        reply = "Water covers 58.8 percent [E1]"
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            b = json.dumps({"response": H.reply}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers()
            self.wfile.write(b)
        def log_message(self, *a): pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("TERRALENS_OLLAMA_URL", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setenv("TERRALENS_OLLAMA_MODEL", "test")
    p = ai_reasoning.OllamaProvider()
    bundle = {"intent": "x", "measurements": {"water": 58.8}, "evidence": [{"evidence_id": "E1", "value": 58.8}]}
    ok = p.explain(bundle, "water?")
    assert not ok["refused"] and ok["citations"] == ["E1"]
    H.reply = "Water covers 91.3 percent [E1]"
    assert p.explain(bundle, "water?")["refused"] is True
    srv.shutdown()
