"""TerraLens AI v2 — optional AI reasoning layer (grounded, never authoritative).

Architecture::

    User Query -> Query Planner -> Deterministic Tools -> Evidence Object
        -> AI Reasoning / Explanation -> Grounded Answer

The reasoning layer receives ONLY the structured evidence bundle. It may
rephrase and organise, but must never invent measurements, objects, dates,
sensors, coordinates or certainty. Every numeric claim is rendered from the
bundle with its evidence ID cited.

The default provider is fully offline and deterministic (template-based),
so the product works with zero API keys. External VLM adapters implement
:class:`VisionModelProvider` but their output is post-checked against the
evidence bundle before display.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class VisionModelProvider(ABC):
    """Provider-agnostic interface for presentational reasoning."""

    name = "base"

    @abstractmethod
    def explain(self, bundle: Dict[str, Any], query: str) -> Dict[str, Any]:
        """Return ``{"text": ..., "citations": [...], "refused": bool}``."""

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "available": True}


def _num(bundle: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    m = bundle.get("measurements", {})
    for k in keys:
        if k in m:
            return m[k]
    return default


class OfflineTemplateProvider(VisionModelProvider):
    """Deterministic, offline explanation composer. No model calls."""

    name = "offline-template"

    def explain(self, bundle: Dict[str, Any], query: str) -> Dict[str, Any]:
        measurements = bundle.get("measurements", {}) or {}
        evidence = bundle.get("evidence", []) or []
        limitations = bundle.get("limitations", []) or []
        intent = bundle.get("intent", "scene_summary")

        if not measurements and not evidence:
            return {
                "text": ("I don't have enough evidence to answer this reliably. "
                         "Run an analysis first, then ask a question grounded in "
                         "the computed measurements."),
                "citations": [], "refused": True}

        lines: List[str] = []
        citations: List[str] = []
        lines.append(f"**Grounded interpretation** (intent: `{intent}`).")
        lines.append("")
        lines.append(f"Question: _{query}_")
        lines.append("")
        # Render each measurement with its evidence citation.
        for ev in evidence[:14]:
            eid = ev.get("evidence_id", "?")
            metric = ev.get("note") or ev.get("type", "measurement")
            val = ev.get("value")
            method = ev.get("method", "")
            if isinstance(val, (dict, list)):
                import json as _j
                val = _j.dumps(val)[:220]
            conf = ev.get("confidence")
            conf_s = f" (confidence {conf:.2f})" if isinstance(conf, (int, float)) else ""
            lines.append(f"- **{metric}**: `{val}` [{eid}]{conf_s}")
            lines.append(f"  _Method: {method}_")
            citations.append(eid)
        if limitations:
            lines.append("")
            lines.append("**Limitations (from the evidence bundle):**")
            for lim in limitations[:6]:
                lines.append(f"- {lim}")
        lines.append("")
        lines.append("_Every figure above comes from the deterministic analysis "
                     "pipeline; no values were generated or estimated by a "
                     "language model._")
        return {"text": "\n".join(lines), "citations": citations, "refused": False}


class OllamaProvider(VisionModelProvider):
    """Local-LLM adapter (Ollama HTTP API). Opt-in, never required.

    Enable with ``TERRALENS_OLLAMA_URL`` (e.g. http://localhost:11434) and
    ``TERRALENS_OLLAMA_MODEL`` (e.g. llama3.2). The model only *phrases* the
    supplied evidence bundle. Guard rail: every number in its reply must occur
    in the bundle, otherwise the reply is rejected and the caller falls back to
    the deterministic composer.
    """

    name = "ollama"

    def describe(self) -> Dict[str, Any]:
        import os
        url = os.environ.get("TERRALENS_OLLAMA_URL", "")
        model = os.environ.get("TERRALENS_OLLAMA_MODEL", "")
        return {"name": self.name, "available": bool(url and model),
                "url_set": bool(url), "model": model or "unconfigured"}

    def explain(self, bundle: Dict[str, Any], query: str) -> Dict[str, Any]:
        import json
        import os
        import re
        import urllib.request

        d = self.describe()
        if not d["available"]:
            return {"text": ("No local model is configured (set TERRALENS_OLLAMA_URL and "
                             "TERRALENS_OLLAMA_MODEL). Using the offline grounded composer."),
                    "citations": [], "refused": True}
        facts = json.dumps({k: bundle.get(k) for k in ("intent", "measurements", "evidence", "limitations")},
                           default=str)[:12000]
        prompt = ("You explain satellite-image analysis results. Use ONLY the JSON facts below. "
                  "Never invent or round numbers. Cite evidence ids like [E1]. If facts are "
                  "insufficient, say so.\n\nFACTS:\n" + facts + f"\n\nQUESTION: {query}\nANSWER:")
        req = urllib.request.Request(
            os.environ["TERRALENS_OLLAMA_URL"].rstrip("/") + "/api/generate",
            data=json.dumps({"model": d["model"], "prompt": prompt, "stream": False,
                             "options": {"temperature": 0}}).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 (operator-configured URL)
                text = str(json.loads(r.read().decode()).get("response", "")).strip()
        except Exception as e:  # network/model failure -> caller falls back
            return {"text": f"Local model unreachable ({type(e).__name__}). Using offline composer.",
                    "citations": [], "refused": True}
        known = set(re.findall(r"\d+(?:\.\d+)?", facts))
        bad = [n for n in re.findall(r"\d+(?:\.\d+)?", text)
               if n not in known and not re.fullmatch(r"\d", n)]
        if not text or bad:
            return {"text": "Local model reply rejected: it contained numbers not present in the "
                            f"evidence ({', '.join(bad[:5]) or 'empty reply'}). Using offline composer.",
                    "citations": [], "refused": True}
        return {"text": text, "citations": re.findall(r"E\d+", text), "refused": False}


OllamaProviderStub = OllamaProvider  # backward-compatible alias


_PROVIDERS: Dict[str, VisionModelProvider] = {
    "offline-template": OfflineTemplateProvider(),
    "ollama": OllamaProvider(),
}


def get_provider(name: Optional[str] = None) -> VisionModelProvider:
    if name and name in _PROVIDERS:
        return _PROVIDERS[name]
    return _PROVIDERS["offline-template"]


def list_providers() -> List[Dict[str, Any]]:
    return [p.describe() for p in _PROVIDERS.values()]


def build_bundle(intent: str, measurements: Dict[str, Any],
                 detections: List[dict], changes: List[dict],
                 limitations: List[str], evidence: List[dict],
                 scene: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Assemble the ONLY context the reasoning layer is allowed to see."""
    return {"intent": intent, "scene": scene or {},
            "measurements": measurements, "detections": detections,
            "changes": changes, "limitations": limitations,
            "evidence": evidence}
