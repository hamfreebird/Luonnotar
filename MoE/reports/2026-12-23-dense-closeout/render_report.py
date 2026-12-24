#!/usr/bin/env python3
"""Render REPORT.md to a standalone, styled REPORT.html (no network needed)."""

from __future__ import annotations

import re
from pathlib import Path

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt


HERE = Path(__file__).resolve().parent
md_text = (HERE / "REPORT.md").read_text(encoding="utf-8")
md = MarkdownIt("commonmark", {"html": False, "linkify": True}).enable("table")
body_html = md.render(md_text)
soup = BeautifulSoup(body_html, "html.parser")

toc_items: list[str] = []
used: set[str] = set()
for heading in soup.find_all(["h2", "h3"]):
    text = heading.get_text(" ", strip=True)
    slug = re.sub(r"[^\w\u4e00-\u9fff]+", "-", text).strip("-") or "section"
    base = slug
    i = 2
    while slug in used:
        slug = f"{base}-{i}"
        i += 1
    used.add(slug)
    heading["id"] = slug
    level = heading.name
    toc_items.append(f'<li class="toc-{level}"><a href="#{slug}">{text}</a></li>')

toc = "\n".join(toc_items)
body = str(soup)

html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Muse Glimmer 1.5 / Luonnotar 研究收尾报告</title>
<style>
:root {{ --ink:#0f172a; --muted:#64748b; --line:#dbe2ea; --paper:#fbfaf7; --accent:#1d4ed8; --code:#f1f5f9; }}
* {{ box-sizing:border-box; }}
html {{ scroll-behavior:smooth; }}
body {{ margin:0; color:var(--ink); background:var(--paper); font-family:"Microsoft YaHei","Noto Sans CJK SC","Segoe UI",sans-serif; line-height:1.78; }}
.top {{ background:linear-gradient(135deg,#0f172a,#1e3a8a 58%,#0f766e); color:#fff; padding:44px 24px 38px; }}
.top .inner {{ max-width:1180px; margin:0 auto; }}
.eyebrow {{ letter-spacing:.12em; text-transform:uppercase; font-size:12px; opacity:.76; }}
h1 {{ font-size:clamp(25px,4vw,37px); line-height:1.28; margin:10px 0 14px; font-weight:750; }}
.meta {{ display:flex; flex-wrap:wrap; gap:10px 22px; font-size:14px; opacity:.9; }}
.badge {{ display:inline-block; padding:2px 10px; border:1px solid rgba(255,255,255,.42); border-radius:99px; }}
.layout {{ max-width:1180px; margin:0 auto; padding:26px 22px 70px; display:grid; grid-template-columns:290px minmax(0,1fr); gap:32px; align-items:start; }}
nav.toc {{ position:sticky; top:20px; background:#fff; border:1px solid var(--line); border-radius:12px; padding:16px 16px 12px; font-size:12.5px; max-height:calc(100vh - 40px); overflow:auto; }}
nav.toc .toc-title {{ font-weight:700; margin:0 0 8px; font-size:13px; }}
nav.toc ol {{ list-style:none; margin:0; padding:0; }}
nav.toc li {{ margin:3px 0; }}
nav.toc .toc-h3 {{ padding-left:12px; }}
nav.toc a {{ color:#334155; text-decoration:none; }}
nav.toc a:hover {{ color:var(--accent); text-decoration:underline; }}
main {{ background:#fff; border:1px solid var(--line); border-radius:14px; padding:30px 36px 50px; box-shadow:0 8px 24px rgba(15,23,42,.05); min-width:0; }}
h2 {{ margin:2.1em 0 .75em; padding-bottom:.32em; border-bottom:2px solid #e2e8f0; font-size:1.55em; line-height:1.35; }}
h3 {{ margin:1.55em 0 .6em; font-size:1.2em; color:#1e3a8a; }}
p {{ margin:.65em 0; }}
a {{ color:var(--accent); text-underline-offset:2px; }}
blockquote {{ border-left:4px solid #0f766e; background:#f0fdfa; padding:10px 18px; margin:16px 0; color:#134e4a; border-radius:0 8px 8px 0; }}
code {{ font-family:Consolas,"Cascadia Code",monospace; font-size:.9em; background:var(--code); padding:1px 5px; border-radius:4px; }}
pre {{ background:#0f172a; color:#e2e8f0; padding:14px 16px; border-radius:8px; overflow:auto; line-height:1.55; }}
pre code {{ background:transparent; padding:0; color:inherit; }}
table {{ border-collapse:collapse; width:100%; font-size:12.6px; margin:14px 0 20px; display:block; overflow-x:auto; white-space:normal; }}
th,td {{ border-bottom:1px solid #e2e8f0; padding:8px 9px; text-align:left; vertical-align:top; }}
th {{ background:#f1f5f9; font-weight:700; white-space:nowrap; }}
tr:nth-child(even) td {{ background:#fafcfd; }}
img {{ display:block; max-width:100%; height:auto; margin:18px auto 8px; border:1px solid #e2e8f0; border-radius:8px; }}
em {{ color:#475569; }}
hr {{ border:0; border-top:1px solid #e2e8f0; margin:26px 0; }}
.footer {{ margin-top:26px; color:var(--muted); font-size:12px; }}
@media(max-width:900px) {{ .layout {{ grid-template-columns:1fr; }} nav.toc {{ position:relative; max-height:280px; order:2; }} main {{ order:1; padding:22px 18px 34px; }} }}
@media print {{ body {{ background:#fff; }} .top {{ print-color-adjust:exact; -webkit-print-color-adjust:exact; }} .layout {{ display:block; max-width:none; padding:16px; }} nav.toc {{ display:none; }} main {{ border:0; box-shadow:none; padding:0; }} h2,h3 {{ break-after:avoid; }} img,table,pre {{ break-inside:avoid; }} }}
</style>
</head>
<body>
<header class="top"><div class="inner">
<div class="eyebrow">LUONNOTAR · RESEARCH CLOSEOUT · 2026-12-23</div>
<h1>Muse Glimmer 1.5 / Luonnotar 研究收尾报告</h1>
<div class="meta"><span>Arc A750 8GB · i5-12490F · Windows 11</span><span>模型：Muse Glimmer 1.5 30B INT4 Q4_K</span><span class="badge">16K 严格实测约 2.25 tok/s</span><span class="badge">原目标 5 tok/s：未达</span></div>
</div></header>
<div class="layout">
<nav class="toc"><p class="toc-title">目录</p><ol>{toc}</ol></nav>
<main>{body}
<div class="footer">本页由 REPORT.md 离线渲染。图表与数据均在 report/charts 与 report/data；外部资料快照在 report/sources。数字与限制以报告正文为准。</div>
</main>
</div>
</body>
</html>
"""

(HERE / "REPORT.html").write_text(html, encoding="utf-8")
print("Wrote", HERE / "REPORT.html", len(html), "chars;", len(toc_items), "TOC entries")
