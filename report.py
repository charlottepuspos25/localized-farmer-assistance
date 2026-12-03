"""
report.py - builds the downloadable report as HTML (print it to PDF from the browser) or Markdown.

A report is a list of sections: (kind, content) where kind is one of
  "h1" / "h2" (text), "p" (text), "bullets" (list of text), "table" (DataFrame), "plot" (Plotly figure)
"""
import html as htmllib

import pandas as pd


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def render_md(sections) -> str:
    out = []
    for kind, content in sections:
        if kind == "h1":
            out.append(f"# {content}\n")
        elif kind == "h2":
            out.append(f"\n## {content}\n")
        elif kind == "p":
            out.append(content + "\n")
        elif kind == "bullets":
            out += [f"- {b}" for b in content] + [""]
        elif kind == "table":
            out.append(df_to_md(content) + "\n")
        # plots are only included in the HTML version
    return "\n".join(out)


def render_html(sections) -> str:
    parts = ["<html><head><meta charset='utf-8'><title>Farmer Assistance Report</title><style>"
             "body{font-family:Arial,sans-serif;max-width:980px;margin:2em auto;padding:0 1em;color:#222}"
             "table{border-collapse:collapse;width:100%;margin:1em 0;font-size:13px}"
             "th,td{border:1px solid #ccc;padding:5px 8px;text-align:left;vertical-align:top}th{background:#eef3ee}"
             "h1{color:#2e6b3a}h2{border-bottom:2px solid #cde0cf;padding-bottom:4px}"
             "@media print{h2{page-break-after:avoid}table{page-break-inside:auto}}</style></head><body>"]
    first_plot = True
    for kind, content in sections:
        if kind in ("h1", "h2"):
            parts.append(f"<{kind}>{htmllib.escape(content)}</{kind}>")
        elif kind == "p":
            parts.append(f"<p>{htmllib.escape(content)}</p>")
        elif kind == "bullets":
            parts.append("<ul>" + "".join(f"<li>{htmllib.escape(b)}</li>" for b in content) + "</ul>")
        elif kind == "table":
            parts.append(content.to_html(index=False, border=0, escape=True))
        elif kind == "plot":                       # interactive chart; needs internet once to load plotly.js
            parts.append(content.to_html(full_html=False, include_plotlyjs="cdn" if first_plot else False))
            first_plot = False
    parts.append("</body></html>")
    return "".join(parts)
