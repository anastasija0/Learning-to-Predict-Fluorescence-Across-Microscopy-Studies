"""Writing the report's LaTeX: a lab-report article (summary box, findings, sections of booktabs tables and figures),
compiled with Tectonic when it is installed."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

_ESCAPE = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}",
           ">": r"\textgreater{}", "|": r"\textbar{}", "µ": r"\textmu{}", "≤": r"$\leq$", "≥": r"$\geq$",
           "−": "-", "–": "--", "—": "---", "→": r"$\rightarrow$", "±": r"$\pm$", "×": r"$\times$"}


def tex(s):
    """Text safe to put in LaTeX (special characters escaped)."""
    return "".join(_ESCAPE.get(c, c) for c in str(s))


def breakable(s):
    """Escaped text that may break after underscores and slashes (long run names and paths)."""
    return s.replace(r"\_", r"\_\allowbreak{}").replace("/", r"/\allowbreak{}")


def f3(v):
    return "--" if v is None else f"{v:.3f}"


def f4g(v):
    return "--" if v is None else f"{v:.4g}"


def signed(v):
    return "--" if v is None else f"{v:+.3f}"


def fmt_metric(metric):
    """The formatter of a metric's values: 3 decimals for SSIM, PCC and C_dist, 4 significant digits otherwise."""
    return f3 if metric in ("ssim", "pcc", "cd", "ssim_pcc", "base_ssim", "base_pcc") else f4g


PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=1.8cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{booktabs,longtable,array,graphicx,float,caption}
\usepackage[table]{xcolor}
\usepackage{tcolorbox}
\usepackage[hidelinks]{hyperref}
\definecolor{weak}{HTML}{C0392B}
\definecolor{muted}{HTML}{666666}
\definecolor{boxframe}{HTML}{257DE0}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\captionsetup{font=small,labelfont=bf}
\setcounter{tocdepth}{1}
"""


class Doc:
    """A LaTeX document assembled piece by piece."""

    def __init__(self, title, subtitle=""):
        self.parts = [PREAMBLE, r"\begin{document}",
                      r"{\raggedright\LARGE\bfseries " + breakable(tex(title)) + r"\par}\vspace{2pt}",
                      r"{\raggedright\color{muted}" + breakable(tex(subtitle)) + r"\par}\vspace{6pt}"]

    def add(self, latex):
        self.parts.append(latex)

    def section(self, title):
        self.add(r"\section{" + tex(title) + "}")

    def subsection(self, title):
        self.add(r"\subsection{" + tex(title) + "}")

    def text(self, s):
        self.add(tex(s) + r"\par")

    def note(self, s):
        self.add(r"{\small\color{muted}" + tex(s) + r"}\par")

    def items(self, lines):
        if lines:
            self.add(r"\begin{itemize}\setlength{\itemsep}{1pt}" + "".join(r"\item " + tex(x) for x in lines)
                     + r"\end{itemize}")

    def box(self, title, rows):
        """The summary box: rows of (label, value) as a two-column list."""
        body = "".join(rf"\textbf{{{tex(k)}}} & {tex(v)} \\" for k, v in rows)
        self.add(r"\begin{tcolorbox}[colframe=boxframe,colback=white,boxrule=0.6pt,arc=2pt,title="
                 + tex(title) + r",fonttitle=\bfseries]" + r"\small\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.27\linewidth}>{\raggedright\arraybackslash}p{0.66\linewidth}@{}}"
                 + body + r"\end{tabular}\end{tcolorbox}")

    def table(self, header, rows, fmt=None, best=None, weak=None, caption="", align=None, skip_best=(),
              long=None, size=r"\small", best_rows=None, groups=None):
        """A booktabs table. rows: lists of cells (str, number or None); fmt {column: formatter} for numbers;
        best {column: "max" | "min"}: that column's best value in bold (rows in skip_best left out of the contest);
        best_rows {row: "max" | "min"}: that row's best number in bold (a table whose columns are the entries);
        weak {column: threshold}: numbers below it in red; groups [(label, columns spanned)]: a header row above
        the header (an organelle over its SSIM and PCC). A table of more than 30 rows is a longtable."""
        fmt, best, weak, best_rows = fmt or {}, best or {}, weak or {}, best_rows or {}
        ncol = len(header)
        align = align or ("l" + "r" * (ncol - 1))
        winners = {}
        for c, how in best.items():
            vals = [r[c] for i, r in enumerate(rows) if i not in skip_best and isinstance(r[c], (int, float))]
            if len(vals) > 1:
                winners[c] = max(vals) if how == "max" else min(vals)
        row_winners = {}
        for i, how in best_rows.items():
            vals = [v for v in rows[i] if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if len(vals) > 1:
                row_winners[i] = max(vals) if how == "max" else min(vals)

        def same(a, b):
            return abs(a - b) <= 1e-12 * max(1.0, abs(a))

        def cell(i, c, v):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                s = fmt.get(c, f3)(v)
                if c in weak and v < weak[c]:
                    s = r"\textcolor{weak}{" + s + "}"
                if (c in winners and i not in skip_best and same(v, winners[c])) or (
                        i in row_winners and same(v, row_winners[i])):
                    s = r"\textbf{" + s + "}"
                return s
            return "--" if v is None else (v if isinstance(v, Raw) else tex(v))

        head = " & ".join(h if isinstance(h, Raw) else r"\textbf{" + tex(h) + "}" for h in header) + r" \\"
        if groups:
            cells, rules, col = [], [], 1
            for label, span in groups:
                if label:
                    cells.append(r"\multicolumn{" + str(span) + "}{c}{" + r"\textbf{" + tex(label) + "}}")
                    rules.append(rf"\cmidrule(lr){{{col}-{col + span - 1}}}")
                else:
                    cells.extend([""] * span)
                col += span
            head = " & ".join(cells) + r" \\" + "".join(rules) + head
        body = [" & ".join(cell(i, c, v) for c, v in enumerate(r)) + r" \\" for i, r in enumerate(rows)]
        long = len(rows) > 30 if long is None else long
        cap = r"\caption{" + tex(caption) + "}" if caption else ""
        if long:
            self.add("{" + size + r"\begin{longtable}{" + align + "}" + (cap + r"\\" if cap else "") + r"\toprule "
                     + head + r"\midrule\endfirsthead\toprule " + head + r"\midrule\endhead\bottomrule\endfoot "
                     + "\n".join(body) + r"\end{longtable}}")
        else:
            self.add(r"\begin{table}[H]\centering" + size + cap + r"\begin{tabular}{" + align + r"}\toprule "
                     + head + r"\midrule " + "\n".join(body) + r"\bottomrule\end{tabular}\end{table}")

    def figure(self, path, caption="", width=1.0):
        self.add(r"\begin{figure}[H]\centering\includegraphics[width=" + f"{width:.2f}" + r"\linewidth]{"
                 + str(path) + "}" + (r"\caption{" + tex(caption) + "}" if caption else "") + r"\end{figure}")

    def verbatim(self, lines):
        if lines:
            self.add(r"{\scriptsize\begin{verbatim}" + "\n" + "\n".join(lines) + "\n" + r"\end{verbatim}}")

    def newpage(self):
        self.add(r"\clearpage")

    def render(self):
        return "\n".join(self.parts + [r"\end{document}", ""])


class Raw(str):
    """A table cell or header already written in LaTeX."""


def find_tectonic():
    """The Tectonic binary: $TECTONIC, `tectonic` on the PATH, or tools/tectonic next to the repository (the RCP
    server's /mnt/lib/scratch/<user>/tools, which a pod sees as /scratch/<user>/tools). One we may not read (another
    user's folder) is skipped."""
    def usable(p):
        try:
            return p.is_file() and os.access(p, os.X_OK)
        except OSError:                                   # e.g. PermissionError on a folder of another user
            return False

    if os.environ.get("TECTONIC") and usable(Path(os.environ["TECTONIC"])):
        return Path(os.environ["TECTONIC"])
    found = shutil.which("tectonic")
    if found:
        return Path(found)
    repo = Path(__file__).resolve().parents[2]
    for cand in (repo.parent / "tools" / "tectonic", repo / "tools" / "tectonic"):
        if usable(cand):
            return cand
    return None


def compile_pdf(tex_path, log=print):
    """Compile tex_path into a PDF next to it with Tectonic; the PDF's path, or None (Tectonic missing or the compile
    failed: its output is in compile.log next to the .tex)."""
    tex_path = Path(tex_path)
    exe = find_tectonic()
    if exe is None:
        log("  no Tectonic found ($TECTONIC, PATH, ../tools/tectonic): wrote the .tex only")
        return None
    env = dict(os.environ)
    cache = exe.parent / "tectonic-cache"                 # its downloaded LaTeX packages, shared by server and pods
    if "TECTONIC_CACHE_DIR" not in env and cache.is_dir():
        env["TECTONIC_CACHE_DIR"] = str(cache)
    proc = subprocess.run([str(exe), "-X", "compile", tex_path.name], cwd=tex_path.parent, env=env,
                          capture_output=True, text=True)
    (tex_path.parent / "compile.log").write_text(proc.stdout + proc.stderr)
    pdf = tex_path.with_suffix(".pdf")
    if proc.returncode != 0 or not pdf.exists():
        log(f"  LaTeX failed (exit {proc.returncode}): see {tex_path.parent / 'compile.log'}")
        return None
    return pdf
