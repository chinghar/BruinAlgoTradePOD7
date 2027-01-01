"""Readable PDF of paper.tex without a TeX installation: LaTeX subset -> HTML -> Chrome print. Usage: python paper3/build.py [FOLDER of another paper]
shortcut: knows only the commands this paper uses; with TeX installed, compile paper.tex itself instead."""
import html, io, re, subprocess, sys, tempfile
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
from matplotlib import pyplot as plt

HERE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent; CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
s = re.sub(r"(?<!\\)%.*", "", (HERE / "paper.tex").read_text()); head, body = s.split(r"\begin{document}"); body = body.split(r"\end{document}")[0]
SYM = {r"\gamma": "γ", r"\sigma": "σ", r"\Sigma": "Σ", r"\beta": "β", r"\lambda": "λ", r"\kappa": "κ", r"\le": "≤", r"\top": "⊤", r"\,": " ", r"\ ": " "}


def inline(m):
    x = m[1]
    for a, b in SYM.items():
        x = x.replace(a, b)
    x = re.sub(r"\\sqrt\{([^}]*)\}", r"√\1", x).replace("-", "−").replace("<", "&lt;").replace(">", "&gt;"); x = re.sub(r"([A-Za-zγσΣβ])(?![a-z;])", r"<i>\1</i>", x)
    return re.sub(r"\^\{([^}]*)\}", r"<sup>\1</sup>", re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", x))


def equation(m):
    global eq; eq += 1; x = re.sub(r"\s+", " ", re.sub(r"\\label\{[^}]*\}", "", m[1])).strip().replace(r"\top", r"\!T").replace(r"\le ", r"\leq "); f = plt.figure(figsize=(.1, .1)); f.text(0, 0, f"${x}$", fontsize=11.5); b = io.StringIO(); f.savefig(b, format="svg", bbox_inches="tight", pad_inches=.03, transparent=True); plt.close(f); v = b.getvalue(); return f'\n\n<div class="eq">{v[v.index("<svg"):]}<span>({eq})</span></div>\n\n'


def table(m):
    x, out = m[2], []
    for r in re.split(r"\\\\", x):
        rule = "mid" if r"\midrule" in r else "top" if r"\toprule" in r else "bottom" if r"\bottomrule" in r else ""; r = re.sub(r"\\(top|mid|bottom)rule", "", r).strip()
        if not r:
            out += [("", rule)]; continue
        c, k = [], 0
        for v in re.split(r"(?<!\\)&(?!\w+;)", r):
            v = v.strip(); n = 1; g = re.match(r"\\multicolumn\{(\d)\}\{(\w)\}\{(.*)\}$", v, re.S); al = cols[k] if (cols := m[1]) and k < len(m[1]) else "l"
            if g:
                n, al, v = int(g[1]), g[2], g[3]
            c.append(f'<td colspan="{n}" class="{al}">{v}</td>'); k += n
        out.append(("".join(c), rule))
    return "<table>" + "".join(f'<tr class="{q}">{c}</tr>' for c, q in out) + "</table>"


eq = 0; plt.rcParams["mathtext.fontset"] = "cm"; plt.rcParams["svg.fonttype"] = "path"
bibs = dict((k, l) for l, k in re.findall(r"\\bibitem\[([^]]*)\]\{([^}]*)\}", body)); auth = lambda k: re.match(r"(.*)\((\d+)\)", bibs[k])
labels, n = {}, {"section": 0, "subsection": 0, "table": 0, "figure": 0}; app = False
for m in re.finditer(r"\\(appendix)|\\(section|subsection)\{|\\begin\{(table|figure)\}|\\label\{([^}]*)\}", body):
    if m[1]:
        app, n["section"] = True, 0
    elif m[2]:
        n[m[2]] += 1; n["subsection"] = 0 if m[2] == "section" else n["subsection"]; now = (chr(64 + n["section"]) if app else str(n["section"])) + (f".{n['subsection']}" if m[2] == "subsection" else "")
    elif m[3]:
        n[m[3]] += 1; now = str(n[m[3]])
    else:
        labels[m[4]] = now
t = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", equation, body, flags=re.S); keep = []; t = re.sub(r'<div class="eq">.*?</div>', lambda m: keep.append(m[0]) or f"@@{len(keep) - 1}@@", t, flags=re.S)
t = t.replace(r"\$", "\ue000"); t = re.sub(r"\$([^$]*)\$", inline, t); t = re.sub(r"\\begin\{tabular\}\{(\w+)\}(.*?)\\end\{tabular\}", table, t, flags=re.S)
t = re.sub(r"\\citet\{([^}]*)\}", lambda m: "; ".join(f"{auth(k)[1]} ({auth(k)[2]})" for k in m[1].split(",")), t); t = re.sub(r"\\citep\{([^}]*)\}", lambda m: "(" + "; ".join(f"{auth(k)[1]}, {auth(k)[2]}" for k in m[1].split(",")) + ")", t); t = re.sub(r"\\ref\{([^}]*)\}", lambda m: labels[m[1]], t); t = re.sub(r"\\label\{[^}]*\}", "", t)
title = re.search(r"\\title\{(.*?)\\\\\s*\\large (.*?)\}\n", head, re.S); t = t.replace(r"\maketitle", f'<h1>{title[1]}</h1><p class="sub">{title[2]}</p><p class="by">{re.search(r"author.(.*?).$", head, re.M)[1]}<br>{re.search(r"date.(.*?).$", head, re.M)[1]}</p>')
c = {"s": 0, "u": 0, "table": 0, "figure": 0, "app": False}


def section(m):
    if m[1] == "appendix":
        c["app"], c["s"] = True, 0; return ""
    c["s"] += 1; c["u"] = 0; return f"\n\n<h2>{chr(64 + c['s']) if c['app'] else c['s']}&ensp;{m[2]}</h2>\n\n"


def sub(m):
    c["u"] += 1; return f"\n\n<h3>{chr(64 + c['s']) if c['app'] else c['s']}.{c['u']}&ensp;{m[1]}</h3>\n\n"


t = re.sub(r"\\section\*\{([^}]*)\}", r"\n\n<h2>\1</h2>\n\n", t); parts = re.split(r"(?=\\section\{|\\appendix)", t); t = "".join(re.sub(r"\\subsection\{([^}]*)\}", sub, re.sub(r"^\\(section|appendix)(?:\{([^}]*)\})?", section, p)) for p in parts)


def floating(m):
    k = m[1]; c[k] += 1; x = m[2]; cap = re.search(r"\\caption\{(.*?)\}\n", x, re.S); x = x.replace(cap[0], ""); q = f'<figcaption><b>{k.title()} {c[k]}.</b> {cap[1]}</figcaption>'; x = re.sub(r"\\includegraphics\[[^]]*\]\{(\w+)\.pdf\}", lambda g: (HERE / f"{g[1]}.svg").read_text().split("?>", 1)[1].split(">", 1)[1], x); x = re.sub(r"\\footnotesize\s+(?!\\begin|\n)(.*)$", r'<p class="note">\1</p>', x.replace("\\footnotesize\n", ""), flags=re.S); return f"\n\n<figure>{q + x if k == 'table' else x + q}</figure>\n\n"


t = re.sub(r"\\begin\{(table|figure)\}\[ht\](.*?)\\end\{\1\}", floating, t, flags=re.S); t = re.sub(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", r'<div class="abs"><b>Abstract</b><p>\1</p></div>', t, flags=re.S)
t = re.sub(r"\\begin\{thebibliography\}\{99\}", "\n\n<h2>References</h2>\n\n", t).replace(r"\end{thebibliography}", ""); t = re.sub(r"\\bibitem\[[^]]*\]\{[^}]*\}", "\n\n@bib ", t).replace(r"\newblock", "")
for k, h in (("itemize", "ul"), ("enumerate", "ol")):
    t = re.sub(rf"\\begin\{{{k}\}}(\[nosep\])?(.*?)\\end\{{{k}\}}", lambda m: f"\n\n<{h}>" + "".join(f"<li{' class=own' if i.startswith('[') else ''}>{re.sub(r'^.([^]]*).', r'<span>' + chr(92) + '1</span>', i) if i.startswith('[') else i}</li>" for i in (x.strip() for x in m[2].split(r"\item")[1:])) + f"</{h}>\n\n", t, flags=re.S)
t = re.sub(r"\\paragraph\{([^}]*)\}", r"\n\n<b>\1</b>&ensp;", t)
for _ in range(2):
    t = re.sub(r"\\emph\{([^{}]*)\}", r"<em>\1</em>", re.sub(r"\\textbf\{([^{}]*)\}", r"<b>\1</b>", re.sub(r"\\texttt\{([^{}]*)\}", r"<code>\1</code>", t)))
for a, b in {r"\%": "%", r"\&": "&amp;", r"\_": "_", "{,}": ",", "---": "—", "--": "–", "``": "“", "''": "”", r"\'o": "ó", r"\^a": "â", r"\'A": "Á", "~": " ", r"\centering": "", r"\smallskip": "", r"\medskip": "<br>", r"\bigskip": "", r"\noindent": "", r"\\": "<br>"}.items():
    t = t.replace(a, b)
left = sorted(set(re.findall(r"\\[A-Za-z]+", t))); assert not left, left
P = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]; t = "\n".join(p if re.match(r"<(h\d|ul|ol|figure|div|p\b)|@@", p) else f'<p class="ref">{p[5:]}</p>' if p.startswith("@bib") else f"<p>{p}</p>" for p in P); t = re.sub(r"@@(\d+)@@", lambda m: keep[int(m[1])], t).replace("\ue000", "$")
CSS = """@page{size:Letter;margin:1in}body{font:10.5pt/1.42 "Times New Roman",Times,serif;color:#111;margin:0}h1{font-size:20pt;text-align:center;margin:0 0 4pt}.sub{font-size:13pt;text-align:center;margin:0 0 10pt}.by{text-align:center;margin:0 0 16pt}h2{font-size:14pt;margin:18pt 0 6pt;break-after:avoid}h3{font-size:11.5pt;margin:12pt 0 4pt;break-after:avoid}p{margin:0 0 7pt;text-align:justify;hyphens:auto}.abs{margin:0 .4in 12pt}.abs>b{display:block;text-align:center;margin-bottom:4pt}ul,ol{margin:0 0 8pt;padding-left:20pt}li{margin-bottom:2pt}li.own{list-style:none}li.own span{margin-left:-16pt;margin-right:4pt}
figure{margin:12pt 0;break-inside:avoid;text-align:center}figcaption{margin:4pt 0;font-size:9.5pt}table{border-collapse:collapse;margin:4pt auto;font-size:9pt;line-height:1.3}td{padding:1.5pt 6pt}td.l{text-align:left}td.r{text-align:right;font-variant-numeric:tabular-nums}td.c{text-align:center}tr.top td{border-top:1.2pt solid #111}tr.mid td{border-top:.6pt solid #111}tr.bottom{height:0;border-top:1.2pt solid #111}.note{font-size:8.5pt;text-align:left;margin:2pt .2in}figure svg{width:100%;height:auto}.eq{display:flex;justify-content:center;align-items:center;position:relative;margin:8pt 0;break-inside:avoid}.eq span{position:absolute;right:0}.ref{padding-left:14pt;text-indent:-14pt;text-align:left}code{font-size:9pt}"""
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "paper.html"; f.write_text(f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>{title[1]}</title><style>{CSS}</style><body>{t}</body></html>'); subprocess.run([CHROME, "--headless", "--disable-gpu", f"--user-data-dir={d}/profile", "--no-pdf-header-footer", f"--print-to-pdf={HERE / 'paper.pdf'}", f.as_uri()], check=True, capture_output=True, timeout=90)
print("paper.pdf", (HERE / "paper.pdf").stat().st_size // 1024, "KB")
