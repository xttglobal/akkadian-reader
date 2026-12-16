"""Fill the paper's computed numbers and tables from the results, so none of them is typed by hand.

(Facts of the training data and the recorded probes, e.g. 123,750 passages or 15,020 Claude
translations, are written in the text; templates outside this repository use doi_link and bands_short.)

    python paper/render.py            # paper/paper.tex -> paper/build/paper.tex

Sources: eval/expected.json (python -m eval.report), paper/experiments/out/splits.json
(split_tm.py), paper/experiments/out/examples.json (examples.py) and paper/ablation.json (training-time
scores on the tuning split, which this repository does not ship). In the template, {{key}} is a number and
a line %%TABLE:name%% (LaTeX) or <!-- TABLE:name --> (markdown) a table. An unknown key fails the build.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BINS = (("<0.378", "1", "< 0.378"), ("0.378-0.540", "2", "0.378–0.540"), ("0.540-0.744", "3", "0.540–0.744"),
        (">=0.744", "4", "≥ 0.744"), ("no_neighbour", "0", "none"))


def load():
    checks = json.loads((ROOT / "eval/expected.json").read_text())["checks"]
    splits = json.loads((HERE / "experiments/out/splits.json").read_text())
    ablation = json.loads((HERE / "ablation.json").read_text())
    examples = json.loads((HERE / "experiments/out/examples.json").read_text())
    return checks, splits, ablation, examples


def n(x: int) -> str:
    return f"{x:,}"


def p(block: dict) -> str:
    return f"{block['point']:.2f}"


def ci(block: dict) -> str:
    if block.get("lower") is None:
        return p(block).replace("-", "−")
    return f"{block['point']:.2f} [{block['lower']:.2f}, {block['upper']:.2f}]".replace("-", "−")


def sd(block: dict) -> str:
    """A signed difference with its interval."""
    s = f"{block['point']:+.2f}".replace("-", "−")
    if block.get("lower") is None:
        return s
    return s + f" [{block['lower']:.2f}, {block['upper']:.2f}]".replace("-", "−")


def neg(block: dict) -> dict:
    """The difference the other way round: point negated, interval ends swapped and negated."""
    out = {"point": -block["point"]}
    if block.get("lower") is not None:
        out["lower"], out["upper"] = -block["upper"], -block["lower"]
    return out


class R:
    def __init__(self, checks):
        self.by = {(c["split"], c["set"], c["subset"], c["system"], c.get("against")): c for c in checks}

    def __call__(self, split, system, against=None, set_="primary", subset="overall"):
        return self.by[(split, set_, subset, system, against)]


def values(r: R, splits: list[dict], ablation: dict) -> dict:
    v = {}
    rt = lambda s, a=None, **k: r("reserved_test", s, a, **k)  # noqa: E731
    dv = lambda s, a=None, **k: r("dev_eval", s, a, **k)  # noqa: E731
    br = lambda s, a=None, **k: r("bar", s, a, **k)  # noqa: E731
    v["rt_n"], v["rt_novel_n"] = n(rt("reader")["items"]), n(rt("reader", subset="novel")["items"])
    v["rt_reader"], v["rt_reader_p"] = ci(rt("reader")["chrf"]), p(rt("reader")["chrf"])
    v["rt_reader_novel"] = ci(rt("reader", subset="novel")["chrf"])
    v["rt_reader_novel_p"] = p(rt("reader", subset="novel")["chrf"])
    v["rt_tm"], v["rt_tm_p"] = ci(rt("tm", "reader")["chrf"]), p(rt("tm", "reader")["chrf"])
    v["rt_reader_minus_tm"] = sd(rt("tm", "reader")["diff"])
    v["rt_broad_reader"] = ci(rt("reader", set_="broad")["chrf"])
    v["rt_broad_n"] = n(rt("reader", set_="broad")["items"])
    v["dev_n"], v["dev_novel_n"] = n(dv("reader")["items"]), n(dv("reader", subset="novel")["items"])
    v["dev_reader"], v["dev_reader_p"] = ci(dv("reader")["chrf"]), p(dv("reader")["chrf"])
    v["dev_reader_novel"] = ci(dv("reader", subset="novel")["chrf"])
    for s in ("tm", "cnn", "byt5_here"):
        v[f"dev_{s}_p"] = p(dv(s, "reader")["chrf"])
        v[f"dev_reader_minus_{s}"] = sd(dv(s, "reader")["diff"])
        v[f"dev_reader_minus_{s}_novel"] = sd(dv(s, "reader", subset="novel")["diff"])
    v["dev_cnn_clean_n"] = n(dv("cnn", "reader", subset="cnn_clean")["items"])
    dev_rows = [json.loads(x) for x in gzip.open(ROOT / "eval/data/dev_eval.jsonl.gz", "rt", encoding="utf-8")]
    v["cnn_empty_n"] = n(sum(1 for r in dev_rows if "primary" in r["sets"] and not (r.get("cnn") or "").strip()))
    v["dev_cnn_clean_p"] = p(dv("cnn", "reader", subset="cnn_clean")["chrf"])
    v["cl_n"] = n(dv("claude_wide", "reader")["items"])
    v["cl_novel_n"] = n(dv("claude_wide", "reader", subset="novel")["items"])
    v["cl_reader_p"] = f"{dv('claude_wide', 'reader')['against_point']:.2f}"
    v["claude_wide_lead"] = ci(neg(dv("claude_wide", "reader")["diff"]))
    v["claude_wide_lead_novel"] = ci(neg(dv("claude_wide", "reader", subset="novel")["diff"]))
    for s in ("claude_bare", "claude_context", "claude_wide"):
        v[f"{s}_p"] = p(dv(s, "reader")["chrf"])
        v[f"{s}_minus_reader"] = sd(neg(dv(s, "reader")["diff"]))
        v[f"{s}_minus_reader_novel"] = sd(neg(dv(s, "reader", subset="novel")["diff"]))
    v["bar_n"] = n(br("expert", "reader")["items"])
    v["bar_expert"] = ci(br("expert", "reader")["chrf"])
    v["bar_reader"] = ci(br("reader")["chrf"])
    v["bar_reader_minus_expert"] = sd(br("expert", "reader")["diff"])
    nov = br("expert", "reader", subset="novel")
    v["bar_novel_n"], v["bar_novel_diff"] = n(nov["items"]), sd(nov["diff"])
    hi = br("expert", "reader", subset="similarity:>=0.744")
    v["bar_high_n"], v["bar_high_diff"] = n(hi["items"]), sd(hi["diff"])
    v["bar_tm_minus_expert"] = sd(br("expert", "tm")["diff"])
    v["bar_tm_below_expert"] = ci(neg(br("expert", "tm")["diff"]))
    v["claude_bare_below"] = ci(dv("claude_bare", "reader")["diff"])
    for g in ("letter", "literary_religious", "scholarly", "administrative", "royal"):
        v[f"genre_{g}"] = p(rt("reader", subset=f"genre:{g}")["chrf"])
    old = r("older_expert", "stats")
    v["older_n"], v["older_expert"] = n(old["items"]), ci(old["chrf"])
    lo, top = rt("reader", subset="similarity:<0.378"), rt("reader", subset="similarity:>=0.744")
    v["band1_rt"], v["band4_rt"] = p(lo["chrf"]), p(top["chrf"])
    s = {x["split"]: x for x in splits}
    v["split_frozen"] = p(s["frozen"]["chrf"])
    v["split_test_n"] = n(s["frozen"]["test"])
    v["split_pool_n"] = n(s["frozen"]["test"] + s["frozen"]["train"])
    for kind in ("units", "documents", "clusters"):
        pts = [x["chrf"]["point"] for x in splits if x["split"].startswith(kind + "-")]
        v[f"split_{kind}"] = f"{sum(pts) / len(pts):.2f}"
        v[f"split_{kind}_range"] = f"{min(pts):.2f}–{max(pts):.2f}"
    v["split_units_minus_frozen"] = f"{float(v['split_units']) - s['frozen']['chrf']['point']:+.2f}"
    v["split_inflation"] = f"{float(v['split_units']) - s['frozen']['chrf']['point']:.0f}"
    v["split_units_minus_clusters"] = f"{float(v['split_units']) - float(v['split_clusters']):+.2f}"
    v["split_clusters_minus_frozen"] = f"{float(v['split_clusters']) - s['frozen']['chrf']['point']:+.2f}"
    for key, val in ablation.get("values", {}).items():
        v[f"abl_{key}"] = val
    doi = os.environ.get("PAPER_DOI")
    v["doi_link"] = f"([doi:{doi}](https://doi.org/{doi}))" if doi else "(link to be added)"
    v["weights_tag"] = "v1.0.0"
    v["weights_url"] = "https://github.com/xttglobal/akkadian-reader/releases/tag/v1.0.0"
    pool = [json.loads(x) for x in gzip.open(ROOT / "data/pool.jsonl.gz", "rt", encoding="utf-8")]
    v["pool_n"] = n(len(pool))
    inputs = [json.loads(x) for s in ("dev_eval", "reserved_test", "bar")
              for x in gzip.open(ROOT / f"eval/data/inputs-{s}.jsonl.gz", "rt", encoding="utf-8")]
    v["eval_inputs_n"] = n(len(inputs))
    v["withdrawn_flagged_n"] = n(sum(1 for r in inputs if r.get("withdrawn_parallels")))
    v["rebuild_n"] = n(sum(1 for r in inputs if r.get("rebuilds")))
    shares = {}
    for r_ in pool:
        shares[r_.get("period")] = shares.get(r_.get("period"), 0) + 1
    for key, period in (("na", "Neo-Assyrian"), ("ob", "Old Babylonian"), ("oa", "Old Assyrian")):
        v[f"pool_share_{key}"] = f"{100 * shares.get(period, 0) / len(pool):.1f}%"
    return v


def table_counts(r: R) -> str:
    rows = [("Primary", "primary", "overall"), ("Broad", "broad", "overall"), ("Novel (in primary)", "primary", "novel")]
    out = ["| Set | Development | Reserved test | Expert pairs |", "|:--|--:|--:|--:|"]
    for name, st, sub in rows:
        out.append(f"| {name} | {n(r('dev_eval', 'reader', set_=st, subset=sub)['items'])} | "
                   f"{n(r('reserved_test', 'reader', set_=st, subset=sub)['items'])} | "
                   f"{n(r('bar', 'reader', set_=st, subset=sub)['items'])} |")
    return "\n".join(out)


def table_systems(r: R) -> str:
    out = ["| System | Passages | chrF++ | Reader − system | Novel: reader − system |", "|:--|--:|:--|:--|:--|",
           "| *Development, primary* | | | | |"]
    dv = lambda s, a=None, **k: r("dev_eval", s, a, **k)  # noqa: E731
    for s, name in (("tm", "Translation memory"), ("cnn", "Adapted Akkademia CNN"),
                    ("byt5_here", "ByT5-base, fine-tuned here")):
        c, cn = dv(s, "reader"), dv(s, "reader", subset="novel")
        out.append(f"| {name} | {n(c['items'])} | {ci(c['chrf'])} | {sd(c['diff'])} | {sd(cn['diff'])} |")
    c, cn = dv("reader"), dv("reader", subset="novel")
    out.append(f"| **Akkadian Reader** | {n(c['items'])} | **{ci(c['chrf'])}** | | |")
    out.append("| *Development, Claude sample* | | | | |")
    w = dv("claude_wide", "reader")
    out.append(f"| Akkadian Reader | {n(w['items'])} | {w['against_point']:.2f} | | |")
    for s, name in (("claude_bare", "Claude Opus 5.5, transliteration only"),
                    ("claude_context", "Claude Opus 5.5, 1,536-token context"),
                    ("claude_wide", "Claude Opus 5.5, the reader's input")):
        c, cn = dv(s, "reader"), dv(s, "reader", subset="novel")
        out.append(f"| {name} | {n(c['items'])} | {ci(c['chrf'])} | {sd(c['diff'])} | {sd(cn['diff'])} |")
    out.append("| *Reserved test, primary* | | | | |")
    rt = lambda s, a=None, **k: r("reserved_test", s, a, **k)  # noqa: E731
    c, cn = rt("tm", "reader"), rt("tm", "reader", subset="novel")
    out.append(f"| Translation memory | {n(c['items'])} | {ci(c['chrf'])} | {sd(c['diff'])} | {sd(cn['diff'])} |")
    c = rt("reader")
    out.append(f"| **Akkadian Reader** | {n(c['items'])} | **{ci(c['chrf'])}** | | |")
    return "\n".join(out)


def table_bands(r: R) -> str:
    out = ["| Band | Development<br>passages | <br>TM | <br>Reader | Reserved test<br>passages | <br>TM | <br>Reader |",
           "|:--|--:|:--|:--|--:|:--|:--|"]
    for b, num, label in BINS:
        cells = []
        for split in ("dev_eval", "reserved_test"):
            rd, tm = r(split, "reader", subset=f"similarity:{b}"), r(split, "tm", "reader", subset=f"similarity:{b}")
            cells += [n(rd["items"]), p(tm["chrf"]), ci(rd["chrf"])]
        out.append(f"| {num}: {label} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def table_human(r: R) -> str:
    out = ["| Human translation scored against the edition | Items | Human | Reader − human |",
           "|:--|--:|:--|:--|"]
    old = r("older_expert", "stats")
    out.append(f"| Older expert (Waterman, *RCAE*), whole letters | {n(old['items'])} | {ci(old['chrf'])} | |")
    c = r("bar", "expert", "reader")
    out.append(f"| Independent modern translation | {n(c['items'])} | {ci(c['chrf'])} | **{sd(c['diff'])}** |")
    for b, num, label in BINS[::-1]:
        try:
            c = r("bar", "expert", "reader", subset=f"similarity:{b}")
        except KeyError:
            continue
        out.append(f"| ↳ band {num} ({label}) | {n(c['items'])} | {p(c['chrf'])} | {sd(c['diff'])} |")
    return "\n".join(out)


def table_strata(r: R) -> str:
    from eval import checks as C  # noqa: PLC0415
    out = ["| Period or genre | Passages | TM | Reader | Reader − TM |", "|:--|--:|:--|:--|:--|"]
    groups = ([("period", name) for name, _ in C.PERIODS] + [("period", C.OTHER_PERIOD)] +
              [("genre", g) for g, _ in C.GENRES] + [("genre", "other"), ("genre", "unknown")])
    label = {"literary_religious": "literary and religious"}
    for i, (kind, g) in enumerate(groups):
        if i == len(C.PERIODS) + 1:
            out.append("| *Genre* | | | | |")
        if i == 0:
            out.append("| *Period* | | | | |")
        try:
            rd = r("reserved_test", "reader", subset=f"{kind}:{g}")
            tm = r("reserved_test", "tm", "reader", subset=f"{kind}:{g}")
        except KeyError:
            continue
        out.append(f"| {label.get(g, g)} | {n(rd['items'])} | {p(tm['chrf'])} | {ci(rd['chrf'])} | {sd(tm['diff'])} |")
    return "\n".join(out)


def table_splits(splits: list[dict]) -> str:
    out = ["| Split (seed) | Test | chrF++ | Exact dup. | Near dup. | Top-1 own doc. / cluster | ≥ 0.744 | "
           "chrF++ < 0.378 / ≥ 0.744 | Without dup. |", "|:--|--:|:--|--:|--:|--:|--:|:--|:--|"]
    names = {"frozen": "Cluster-disjoint (frozen)", "units": "Random passages", "documents": "Random documents",
             "clusters": "Random clusters"}
    for x in splits:
        kind, _, seed = x["split"].partition("-")
        pct = lambda f: f"{100 * f:.1f}%"  # noqa: E731
        out.append(f"| {names[kind]}{f' ({seed})' if seed else ''} | {n(x['test'])} | {ci(x['chrf'])} | "
                   f"{pct(x['exact'])} | {pct(x['near'])} | {pct(x['top1_same_document'])} / "
                   f"{pct(x['top1_same_cluster'])} | {pct(x['share_high'])} | {x['chrf_low']:.1f} / "
                   f"{x['chrf_high']:.1f} | {ci(x['chrf_without_duplicates'])} |")
    return "\n".join(out)


def table_splits_compact(splits: list[dict]) -> str:
    """Table 2 for the printed paper: the columns that carry the argument."""
    out = ["| Split (seed) | Test | chrF++ | Exact /<br>near dup. | Top-1 from own<br>doc. / cluster | Without<br>dup. |",
           "|:--|--:|:--|--:|--:|--:|"]
    names = {"frozen": "Cluster-disjoint (frozen)", "units": "Random passages", "documents": "Random documents",
             "clusters": "Random clusters"}
    pct = lambda f: f"{100 * f:.1f}%"  # noqa: E731
    for x in splits:
        kind, _, seed = x["split"].partition("-")
        out.append(f"| {names[kind]}{f' ({seed})' if seed else ''} | {n(x['test'])} | {ci(x['chrf'])} | "
                   f"{pct(x['exact'])} / {pct(x['near'])} | {pct(x['top1_same_document'])} / "
                   f"{pct(x['top1_same_cluster'])} | {x['chrf_without_duplicates']['point']:.2f} |")
    return "\n".join(out)


# ---------------------------------------------------------------- LaTeX

TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
               "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex(s: str) -> str:
    return "".join(TEX_SPECIAL.get(ch, ch) for ch in str(s))


def tex_cell(s: str) -> str:
    s = s.strip()
    indent = s.startswith("↳")
    if indent:
        s = s[1:].strip()
    s = tex(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"\*(.+?)\*", r"\\emph{\1}", s)
    return (r"\quad " if indent else "") + s


def md_table_to_tex(md: str, size: str = r"\small", wrap_first: bool = False) -> str:
    """A markdown pipe table as a booktabs tabular. A row whose only filled cell is the first and is in
    italics becomes a group heading across the table."""
    lines = [ln for ln in md.strip().splitlines() if ln.startswith("|")]
    split = lambda ln: [c for c in ln.strip().strip("|").split("|")]  # noqa: E731
    head, spec, body = split(lines[0]), split(lines[1]), [split(ln) for ln in lines[2:]]
    cols = ["r" if c.strip().endswith(":") and not c.strip().startswith(":") else "l" for c in spec]
    if wrap_first:
        cols[0] = r">{\raggedright\arraybackslash}X"
    env = "tabularx" if wrap_first else "tabular"
    width = r"{\linewidth}" if wrap_first else ""
    def head_cell(c: str) -> str:
        parts = [tex_cell(x) for x in c.split("<br>")]
        if len(parts) == 1:
            return parts[0]
        return r"\begin{tabular}[b]{@{}l@{}}" + r" \\ ".join(parts) + r"\end{tabular}"

    out = [r"{" + size, rf"\begin{{{env}}}{width}{{@{{}}{''.join(cols)}@{{}}}}", r"\toprule",
           " & ".join(head_cell(c) for c in head) + r" \\", r"\midrule"]
    for row in body:
        first = row[0].strip()
        if first.startswith("*") and not first.startswith("**") and all(not c.strip() for c in row[1:]):
            out.append(rf"\multicolumn{{{len(cols)}}}{{@{{}}l}}{{{tex_cell(first)}}} \\")
        else:
            out.append(" & ".join(tex_cell(c) for c in row) + r" \\")
    out += [r"\bottomrule", rf"\end{{{env}}}", "}"]
    return "\n".join(out)


def ablation_tex(table: str) -> str:
    md, _, note = table.partition("\n\n")
    note = re.sub(r"<[^>]+>", "", note).strip()
    return md_table_to_tex(md, r"\footnotesize", wrap_first=True) + (
        "\n\n{\\footnotesize " + tex(note) + "\\par}" if note else "")


def examples_tex(examples: list[dict]) -> str:
    out = []
    for i, e in enumerate(examples, 1):
        meta = ", ".join(x for x in (e["period"] or "Undated", e["genre"] or "genre not given") if x)
        band = f"band {e['band']}" + (", novel" if e["novel"] else "")
        out += [rf"\subsection*{{{i}.\ {tex(e['text'])}}}", rf"{{\small {tex(meta)}; {band}.\par}}",
                r"\smallskip", r"{\small\noindent", r"\begin{tabularx}{\linewidth}{@{}>{\itshape}l X@{}}",
                "Transliteration & " + r" \newline ".join(tex(x) for x in e["lines"]) + r" \\[2pt]",
                f"Edition & {tex(e['edition'])}" + r" \\[2pt]",
                f"Reader & {tex(e['reader'])}" + r" \\", r"\end{tabularx}", "}", ""]
    return "\n".join(out)


def render_tex(text: str, v: dict, tables: dict) -> str:
    def num(m):
        if m.group(1) not in v:
            raise KeyError(f"template uses unknown number {{{{{m.group(1)}}}}}")
        return tex(v[m.group(1)])

    def tab(m):
        if m.group(1) not in tables:
            raise KeyError(f"template uses unknown table {m.group(1)}")
        return tables[m.group(1)]

    text = re.sub(r"\{\{(\w+)\}\}", num, text)
    text = re.sub(r"^%%TABLE:(\w+)%%$", tab, text, flags=re.M)
    # Charis SIL sets + and − with wide side bearings: close a sign up to its number, and chrF++'s pluses.
    body = text.index(r"\begin{document}")
    head, rest = text[:body], text[body:]
    rest = rest.replace("chrF++", r"\chrf{}")
    rest = re.sub(r"(?<![\w)])([+−])(?=\d)", r"\\sign{\1}", rest)
    return head + rest


def render(text: str, v: dict, tables: dict) -> str:
    def num(m):
        if m.group(1) not in v:
            raise KeyError(f"template uses unknown number {{{{{m.group(1)}}}}}")
        return v[m.group(1)]

    def tab(m):
        if m.group(1) not in tables:
            raise KeyError(f"template uses unknown table {m.group(1)}")
        return tables[m.group(1)]

    text = re.sub(r"<!-- TABLE:(\w+) -->", tab, text)
    return re.sub(r"\{\{(\w+)\}\}", num, text)


def table_bands_short(r: R) -> str:
    out = ["| Band | Nearest training passage | Test passages | chrF++ |", "| --- | --- | ---: | --- |"]
    for b, num, label in BINS:
        c = r("reserved_test", "reader", subset=f"similarity:{b}")
        out.append(f"| {num} | {label} | {n(c['items'])} | {ci(c['chrf'])} |")
    return "\n".join(out)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--template", type=Path, default=HERE / "paper.tex")
    ap.add_argument("--out", type=Path, default=HERE / "build" / "paper.tex")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    checks, splits, ablation, examples = load()
    r = R(checks)
    v = values(r, splits, ablation)
    a.out.parent.mkdir(exist_ok=True)
    if a.template.suffix == ".tex":
        tables = {"counts": md_table_to_tex(table_counts(r)),
                  "splits": md_table_to_tex(table_splits_compact(splits), r"\footnotesize"),
                  "human": md_table_to_tex(table_human(r), r"\small", wrap_first=True),
                  "systems": md_table_to_tex(table_systems(r), r"\footnotesize", wrap_first=True),
                  "bands": md_table_to_tex(table_bands(r), r"\footnotesize"),
                  "strata": md_table_to_tex(table_strata(r), r"\small", wrap_first=True),
                  "ablation": ablation_tex(ablation["table"]), "examples": examples_tex(examples)}
        a.out.write_text(render_tex(a.template.read_text(), v, tables))
    else:
        tables = {"bands_short": table_bands_short(r), "counts": table_counts(r), "systems": table_systems(r),
                  "bands": table_bands(r), "human": table_human(r), "strata": table_strata(r),
                  "splits": table_splits(splits), "ablation": ablation["table"]}
        a.out.write_text(render(a.template.read_text(), v, tables))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
