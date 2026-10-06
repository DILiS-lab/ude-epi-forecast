"""
Generate (or refresh) the human-verification checklist for the literature parameter table.

The source of truth is docs/literature/kinetic_parameter_ranges.md: every numeric record lives in a
fenced ```yaml block carrying its own `citation:` key. This script globs those blocks and emits a
paper-major checklist with two tick columns per observation:

    T  transcribed  -- does the number in the file match what the paper says?
    I  interpreted  -- does it mean what the file claims it means?

Those are different failures. A value can be transcribed perfectly and still be the wrong quantity
(RNA shedding vs infectious period; a CI vs a prediction interval; incubation vs latent).

Existing ticks are PRESERVED across regeneration, keyed by (citation, param signature), so the
checklist can be rebuilt after the evidence table changes without losing completed work.

Priority tiers are derived, not hand-assigned:
    P1  the value is quoted in a Part 2 decision's rationale -> it is load-bearing
    P2  the citation is listed in a Part 2 decision's `sources:`
    P3  corroboration only

Usage:
    uv run python scripts/build_verification_checklist.py
"""
from __future__ import annotations
import re
import pathlib
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "literature" / "kinetic_parameter_ranges.md"
OUT = ROOT / "docs" / "literature" / "VERIFICATION_CHECKLIST.md"

TICK_ROW = re.compile(r"^\|\s*(\[[ xX]\])\s*\|\s*(\[[ xX]\])\s*\|.*`([^`]+)`\s*\|\s*$", re.M)


def parse_blocks(text: str) -> tuple[list[dict], list[dict]]:
    """Split the fenced yaml blocks into evidence blocks and Part 2 decision blocks."""
    evidence, decisions = [], []
    for raw in re.findall(r"```yaml\n(.*?)```", text, re.S):
        doc = yaml.safe_load(raw)
        if not isinstance(doc, dict):
            continue
        (decisions if "parameter" in doc else evidence).append(doc)
    return evidence, decisions


def fmt_value(p: dict) -> str:
    """Render whatever value-shaped fields an observation happens to carry."""
    bits = []
    for key in ("value", "value_range", "value_range_commonly_cited", "iqr", "range",
                "percentiles_5_95"):
        if key in p:
            bits.append(f"{p[key]}")
            break
    for key, label in (("ci", ""), ("ui", "UI "), ("prediction_interval", "PI "),
                       ("range_minmax", "min-max "), ("iqr", "IQR ")):
        if key in p and key != "iqr":
            bits.append(f"{label}{p[key]}")
        elif key == "iqr" and "iqr" in p and "value" in p:
            bits.append(f"IQR {p['iqr']}")
    if "sd" in p:
        bits.append(f"SD {p['sd']}")
    unit = p.get("unit", "")
    out = " ".join(str(b) for b in bits) or "(no value)"
    return f"{out} {unit}".strip()


QUALIFIER_FIELDS = ("variant", "stratum", "subset", "context", "location", "site",
                    "pathogen", "subtype", "at_weeks", "scenario", "timing", "statistic",
                    "analysis", "denominator", "design", "outbreak", "setting", "scope",
                    "distribution", "model", "via", "assumption", "method", "conditions")


def signature(cit: str, p: dict) -> str:
    """
    Stable key for one observation, so ticks survive regeneration.

    The value is part of the key on purpose: if a number is later corrected, its tick should be
    invalidated rather than silently carried over onto the new value. Qualifier fields cover
    observations that share a name but differ by variant, stratum, assumed input, etc.
    """
    qualifiers = [str(p.get(k)) for k in QUALIFIER_FIELDS if p.get(k) is not None]
    val = next((str(p[k]) for k in ("value", "value_range", "iqr", "range") if k in p), "")
    parts = [cit, str(p.get("name", "?"))]
    if qualifiers:
        parts.append("/".join(qualifiers))
    if val:
        parts.append(val)
    return "::".join(parts)


def priority(cit: str, p: dict, decisions: list[dict]) -> str:
    """P1 if the number is quoted in a decision rationale; P2 if the paper is cited there."""
    val = p.get("value")
    cited_by = [d for d in decisions if cit in (d.get("sources") or [])]
    if val is not None and cited_by:
        candidates = {str(val)}
        if isinstance(val, (int, float)):
            candidates.add(str(abs(val)))            # rationales write "2.3 d before onset" for -2.3
            candidates.add(f"{abs(val):g}")
        needles = set()
        for c in candidates:
            needles.add(c.rstrip("0").rstrip(".") if "." in c else c)
        for d in cited_by:
            prose = " ".join(str(d.get(k, "")) for k in
                             ("rationale", "correction_history", "caveat",
                              "design_note", "fallback_rationale", "note"))
            if any(re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", prose) for n in needles):
                return "P1"
    return "P2" if cited_by else "P3"


def main() -> None:
    text = SRC.read_text(encoding="utf-8")
    evidence, decisions = parse_blocks(text)

    prior = {}
    if OUT.exists():
        for t_tick, i_tick, sig in TICK_ROW.findall(OUT.read_text(encoding="utf-8")):
            prior[sig] = (t_tick.lower() == "[x]", i_tick.lower() == "[x]")

    rows_by_cit, order = {}, []
    for blk in evidence:
        cit = blk.get("citation")
        if not cit:
            continue
        order.append(cit)
        rows = []
        for p in blk.get("params", []):
            sig = signature(cit, p)
            t_done, i_done = prior.get(sig, (False, False))
            rows.append({
                "sig": sig,
                "pri": priority(cit, p, decisions),
                "name": p.get("name", "?"),
                "qual": ", ".join(f"{k}={p[k]}" for k in
                                  ("variant", "stratum", "subset", "context", "location",
                                   "site", "pathogen", "subtype", "at_weeks", "scenario",
                                   "timing", "statistic", "analysis", "model", "outbreak")
                                  if k in p),
                "val": fmt_value(p),
                "src": p.get("source", "?"),
                "loc": p.get("locator") or p.get("note", "")[:80],
                "caveat": p.get("caveat", ""),
                "t": t_done, "i": i_done,
            })
        rows.sort(key=lambda r: ({"P1": 0, "P2": 1, "P3": 2}[r["pri"]], r["name"]))
        rows_by_cit[cit] = (blk, rows)

    total = sum(len(r) for _, r in rows_by_cit.values())
    done_t = sum(1 for _, r in rows_by_cit.values() for x in r if x["t"])
    done_i = sum(1 for _, r in rows_by_cit.values() for x in r if x["i"])
    p1 = sum(1 for _, r in rows_by_cit.values() for x in r if x["pri"] == "P1")
    p1_done = sum(1 for _, r in rows_by_cit.values() for x in r
                  if x["pri"] == "P1" and x["t"] and x["i"])

    L: list[str] = []
    L.append("# Verification checklist\n")
    L.append("**Generated file — do not edit anything but the tick boxes.**")
    L.append("Regenerate with `uv run python scripts/build_verification_checklist.py`;")
    L.append("your ticks are preserved across regeneration.\n")
    L.append("Two independent checks per row, because they fail differently:\n")
    L.append("- **T — transcribed**: does the number (and its interval) match the paper?")
    L.append("- **I — interpreted**: does it *mean* what the file claims? Right quantity, right")
    L.append("  denominator, right interval type, right population.\n")
    L.append("Most extraction errors found so far were **I**, not **T**.\n")
    L.append(f"| | Count | T done | I done |")
    L.append(f"|---|---|---|---|")
    L.append(f"| **P1** — quoted in a Part 2 rationale | {p1} | — | {p1_done} fully cleared |")
    L.append(f"| All observations | {total} | {done_t} | {done_i} |\n")
    L.append("**Start with P1.** Those are the numbers that actually set a range; the rest is")
    L.append("corroboration and a small error in them changes nothing.\n")
    L.append("Priority is derived automatically: **P1** the value is quoted verbatim in a Part 2")
    L.append("rationale; **P2** the paper is listed in a Part 2 `sources:`; **P3** corroboration.\n")
    L.append("---\n")

    seen = set()
    for cit in order:
        if cit in seen:
            continue
        seen.add(cit)
        blk, rows = rows_by_cit[cit]
        doi = blk.get("doi", "")
        ver = blk.get("verification", "?")
        badge = "⚠️ **ABSTRACT ONLY**" if ver == "abstract-only" else "full-text"
        L.append(f"## `{cit}`\n")
        meta = [f"[{doi}](https://doi.org/{doi})" if doi else "(no DOI)"]
        if blk.get("pmc"):
            meta.append(f"`{blk['pmc']}`")
        meta.append(f"verification: {badge}")
        L.append(" · ".join(meta) + "\n")
        if ver == "abstract-only":
            L.append("> Full text was not retrievable. These values rest on the abstract alone —")
            L.append("> the highest-risk rows in the file. If you have journal access, this is")
            L.append("> where checking pays off most.\n")
        if blk.get("locator"):
            L.append(f"*Where things live:* {blk['locator']}\n")
        L.append("| T | I | Pri | Parameter | Value | Source | Notes | key |")
        L.append("|---|---|---|---|---|---|---|---|")
        for r in rows:
            t = "[x]" if r["t"] else "[ ]"
            i = "[x]" if r["i"] else "[ ]"
            name = f"**{r['name']}**" if r["pri"] == "P1" else r["name"]
            if r["qual"]:
                name += f"<br><sub>{r['qual']}</sub>"
            loc = r["loc"].replace("\n", " ").replace("|", "/")[:90]
            if r["caveat"]:
                loc += f" <br>⚠ {r['caveat']}"
            L.append(f"| {t} | {i} | {r['pri']} | {name} | {r['val']} "
                     f"| {r['src']} | {loc} | `{r['sig']}` |")
        L.append("")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"  {len(rows_by_cit)} papers, {total} observations "
          f"(P1={p1}, P2={sum(1 for _, r in rows_by_cit.values() for x in r if x['pri']=='P2')}, "
          f"P3={sum(1 for _, r in rows_by_cit.values() for x in r if x['pri']=='P3')})")
    print(f"  ticks preserved: {len(prior)}")


if __name__ == "__main__":
    main()
