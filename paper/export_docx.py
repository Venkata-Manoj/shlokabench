"""Export ShlokaBench LaTeX manuscript (paper/main.tex) to an editable Word document (paper/main.docx).

Reads the current main.tex, paper/tables/*.tex, paper/figures/*.png, and paper/references.bib
dynamically so every section, table, figure, caption, footnote, prompt listing, and reference
matches the compiled paper without hardcoded text duplication.
"""

from __future__ import annotations

import pathlib
import re
from typing import List, Tuple

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


PAPER_DIR = pathlib.Path(__file__).resolve().parent


DIACRITIC_MAP = [
    (r"\\=\{a\}", "ā"),
    (r"\\=\{A\}", "Ā"),
    (r"\\=\{i\}", "ī"),
    (r"\\=\{I\}", "Ī"),
    (r"\\=\{u\}", "ū"),
    (r"\\=\{U\}", "Ū"),
    (r"\\d\{n\}", "ṇ"),
    (r"\\d\{N\}", "Ṇ"),
    (r"\\d\{r\}", "ṛ"),
    (r"\\d\{s\}", "ṣ"),
    (r"\\d\{t\}", "ṭ"),
    (r"\\d\{d\}", "ḍ"),
    (r"\\\.?\{n\}|\\\.n", "ṅ"),
    (r"\\'\{S\}|\\'S", "Ś"),
    (r"\\'\{s\}|\\'s", "ś"),
    (r"\\~\{n\}", "ñ"),
    (r"\\&", "&"),
    (r"\\%", "%"),
    (r"\\_", "_"),
    (r"\\times", "×"),
    (r"\\rightarrow", "→"),
    (r"\\to\b", "→"),
    (r"\\downarrow", "↓"),
    (r"\\uparrow", "↑"),
    (r"\\ge\b", "≥"),
    (r"\\le\b", "≤"),
    (r"\\sim\b", "~"),
    (r"\\kappa\b", "κ"),
    (r"\\Delta_\{([^}]*)\}", r"Δ(\1)"),
    (r"\\Delta\b", "Δ"),
    (r"\\alpha\b", "α"),
    (r"\\text\{([^}]*)\}", r"\1"),
    (r"\\allowbreak", ""),
    (r"\\hookrightarrow", "↳"),
    (r"---", "—"),
    (r"--", "–"),
    (r"``", "“"),
    (r"''", "”"),
]


def parse_bib(bib_path: pathlib.Path) -> dict[str, dict[str, str]]:
    """Parse paper/references.bib into {key: {author, title, year, venue}}."""
    raw = bib_path.read_text(encoding="utf-8")
    entries: dict[str, dict[str, str]] = {}
    for block in re.split(r"(?=@\w+\{)", raw):
        m = re.match(r"@(\w+)\{\s*([^,\s]+)\s*,(.*)\}\s*$", block.strip(), re.S)
        if not m:
            continue
        etype, key, body = m.group(1), m.group(2), m.group(3)
        fields: dict[str, str] = {"type": etype}
        for fm in re.finditer(r"(\w+)\s*=\s*(?:\{((?:[^{}]|\{[^{}]*\})*)\}|\"([^\"]*)\"|(\d+))", body, re.S):
            k = fm.group(1).lower()
            v = fm.group(2) if fm.group(2) is not None else (fm.group(3) if fm.group(3) is not None else fm.group(4))
            fields[k] = re.sub(r"\s+", " ", v.strip()).replace("{", "").replace("}", "")
        entries[key] = fields
    return entries


def format_cite_inline(keys_str: str, bib: dict[str, dict[str, str]]) -> str:
    """Format \\cite{k1,k2} into concise Author (Year) list."""
    out = []
    for k in [x.strip() for x in keys_str.split(",") if x.strip()]:
        entry = bib.get(k)
        if not entry:
            out.append(k)
            continue
        authors = [a.strip() for a in re.split(r"\s+and\s+", entry.get("author", "Unknown")) if a.strip()]
        first = authors[0].split(",")[0].strip() if "," in authors[0] else authors[0].split()[-1]
        if len(authors) == 2:
            second = authors[1].split(",")[0].strip() if "," in authors[1] else authors[1].split()[-1]
            lbl = f"{first} & {second}"
        elif len(authors) > 2:
            lbl = f"{first} et al."
        else:
            lbl = first
        yr = entry.get("year", "")
        out.append(f"{lbl}, {yr}".strip(", "))
    return "(" + "; ".join(out) + ")"


def strip_braced_cmd(text: str, cmd: str) -> str:
    """Iteratively unwrap \\cmd{inner} -> inner cleanly with balanced braces."""
    pat = re.compile(rf"\\{cmd}\{{")
    while True:
        m = pat.search(text)
        if not m:
            break
        start = m.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        inner = text[start : i - 1]
        text = text[: m.start()] + inner + text[i:]
    return text


def clean_latex(
    text: str,
    bib: dict[str, dict[str, str]] | None = None,
    ref_map: dict[str, str] | None = None,
) -> str:
    """Convert inline LaTeX text to readable Unicode prose."""
    if bib is not None:
        text = re.sub(r"\\cite[pt]?\{([^}]+)\}", lambda m: format_cite_inline(m.group(1), bib), text)
    if ref_map is not None:
        text = re.sub(r"\\ref\{([^}]+)\}", lambda m: ref_map.get(m.group(1), m.group(1)), text)
    for pat, rep in DIACRITIC_MAP:
        text = re.sub(pat, rep, text)
    for cmd in ["textbf", "textit", "texttt", "textsc", "emph", "url"]:
        text = strip_braced_cmd(text, cmd)
    text = text.replace("~", " ").replace("\\ ", " ").replace("\\", "")
    text = text.replace("$", "")
    text = re.sub(r"[{}]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def extract_balanced_arg(text: str, macro_pos: int) -> Tuple[str, int]:
    """Extract {...} immediately following a macro match end."""
    i = text.find("{", macro_pos)
    if i < 0:
        return "", macro_pos
    depth = 1
    j = i + 1
    while j < len(text) and depth > 0:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        j += 1
    return text[i + 1 : j - 1], j


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="333333"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="333333"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def split_latex_row(row_str: str) -> List[str]:
    """Split a tabular row on unescaped & while respecting \\multicolumn."""
    parts = re.split(r"(?<!\\)&", row_str)
    return [p.strip() for p in parts]


def parse_tabular_block(tab_block: str, bib, ref_map) -> Tuple[str, str, List[List[Tuple[str, int]]], str]:
    """Parse one \\begin{table*}...\\end{table*} block into caption, label, rows, footnote."""
    cap = ""
    cm = re.search(r"\\caption\b", tab_block)
    if cm:
        raw_cap, _ = extract_balanced_arg(tab_block, cm.end())
        cap = clean_latex(raw_cap, bib, ref_map)
    lm = re.search(r"\\label\{([^}]+)\}", tab_block)
    label = lm.group(1) if lm else ""

    note = ""
    nm = re.search(r"\\footnotesize\{(.*?)\}\s*\\end\{table", tab_block, re.S)
    if nm:
        note = clean_latex(nm.group(1), bib, ref_map)

    tm = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", tab_block, re.S)
    if not tm:
        return cap, label, [], note
    body = tm.group(1)
    # Remove booktabs rules & strip comments
    lines = [l for l in body.splitlines() if not l.lstrip().startswith("%")]
    joined = "\n".join(lines)
    raw_rows = re.split(r"\\\\(?:\[[^\]]*\])?", joined)
    rows: List[List[Tuple[str, int]]] = []
    for r in raw_rows:
        r = re.sub(r"\\(?:toprule|midrule|bottomrule|cmidrule(?:\([^)]*\))?\{[^}]*\}|quad)\s*", "", r).strip()
        if not r:
            continue
        cells: List[Tuple[str, int]] = []
        for cell_raw in split_latex_row(r):
            mc = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", cell_raw, re.S)
            if mc:
                span = int(mc.group(1))
                cells.append((clean_latex(mc.group(2), bib, ref_map), span))
            else:
                cells.append((clean_latex(cell_raw, bib, ref_map), 1))
        if any(c[0] for c in cells):
            rows.append(cells)
    return cap, label, rows, note


def add_formatted_table(doc: docx.Document, tab_num: int, cap: str, rows: List[List[Tuple[str, int]]], note: str) -> None:
    if cap:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        r0 = p.add_run(f"Table {tab_num}: ")
        r0.bold = True
        r0.font.size = Pt(9.5)
        r1 = p.add_run(cap)
        r1.font.size = Pt(9.5)

    if not rows:
        return
    max_cols = max(sum(span for _, span in row) for row in rows)
    table = doc.add_table(rows=len(rows), cols=max_cols)
    set_table_borders(table)

    for r_idx, row in enumerate(rows):
        c_idx = 0
        is_header = r_idx == 0 or (len(rows) > 1 and r_idx == 1 and any(sp > 1 for _, sp in rows[0]))
        is_subbanner = len(row) == 1 and row[0][1] > 1
        for text, span in row:
            if c_idx >= max_cols:
                break
            cell = table.cell(r_idx, c_idx)
            end_col = min(max_cols - 1, c_idx + span - 1)
            if end_col > c_idx:
                cell.merge(table.cell(r_idx, end_col))
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            run = p.add_run(text)
            run.font.size = Pt(8.5)
            if is_header:
                run.bold = True
                set_cell_shading(cell, "EEF2F7")
            elif is_subbanner:
                run.italic = True
                set_cell_shading(cell, "F7F9FC")
            c_idx += span

    if note:
        pn = doc.add_paragraph()
        pn.paragraph_format.space_before = Pt(2)
        pn.paragraph_format.space_after = Pt(6)
        rn = pn.add_run(note)
        rn.italic = True
        rn.font.size = Pt(8.5)


def build_ref_map(tex: str) -> dict[str, str]:
    """Pre-scan labels in main.tex + tables so \\ref{...} resolves to readable numbers."""
    ref_map: dict[str, str] = {}
    sec_num = 0
    sub_num = 0
    in_app = False
    app_idx = 0
    for line in tex.splitlines():
        s = line.strip()
        if s == r"\appendix":
            in_app = True
            continue
        if s.startswith(r"\section{"):
            if in_app:
                app_idx += 1
                cur_label = chr(ord("A") + app_idx - 1)
            else:
                sec_num += 1
                sub_num = 0
                cur_label = str(sec_num)
        elif s.startswith(r"\subsection{"):
            sub_num += 1
            cur_label = f"{sec_num}.{sub_num}"
        elif s.startswith(r"\label{"):
            lm = re.match(r"\\label\{([^}]+)\}", s)
            if lm and not lm.group(1).startswith(("tab:", "fig:")):
                ref_map[lm.group(1)] = cur_label

    # Scan tables in document order
    tab_counter = 0
    fig_counter = 0
    for line in tex.splitlines():
        s = line.strip()
        if r"\label{tab:" in s:
            for lm in re.finditer(r"\\label\{(tab:[^}]+)\}", s):
                tab_counter += 1
                ref_map[lm.group(1)] = str(tab_counter)
        elif s.startswith(r"\input{"):
            rel = re.search(r"\\input\{([^}]+)\}", s).group(1)
            tpath = PAPER_DIR / rel
            if tpath.exists():
                for lm in re.finditer(r"\\label\{(tab:[^}]+)\}", tpath.read_text(encoding="utf-8")):
                    tab_counter += 1
                    ref_map[lm.group(1)] = str(tab_counter)
        elif r"\label{fig:" in s:
            for lm in re.finditer(r"\\label\{(fig:[^}]+)\}", s):
                fig_counter += 1
                ref_map[lm.group(1)] = str(fig_counter)
    return ref_map


def build_docx() -> pathlib.Path:
    main_tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    bib = parse_bib(PAPER_DIR / "references.bib")
    ref_map = build_ref_map(main_tex)

    doc = docx.Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.9)
        sec.right_margin = Inches(0.9)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    # Title
    tm = re.search(r"\\title\{(.*?)\}", main_tex, re.S)
    title_txt = clean_latex(tm.group(1), bib, ref_map) if tm else "ShlokaBench"
    pt = doc.add_paragraph()
    pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pt.paragraph_format.space_after = Pt(4)
    rt = pt.add_run(title_txt)
    rt.bold = True
    rt.font.size = Pt(16)

    # Author
    am = re.search(r"\\author\{(.*?)\}\s*\\begin\{document\}", main_tex, re.S)
    if am:
        raw_auth = re.sub(r"%.*", "", am.group(1))
        lines = [clean_latex(l, bib, ref_map) for l in raw_auth.split(r"\\") if clean_latex(l, bib, ref_map)]
        pa = doc.add_paragraph()
        pa.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pa.paragraph_format.space_after = Pt(10)
        ra = pa.add_run("\n".join(lines))
        ra.font.size = Pt(10.5)

    # Abstract
    abm = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, re.S)
    if abm:
        h = doc.add_heading("Abstract", level=2)
        h.paragraph_format.space_before = Pt(4)
        p = doc.add_paragraph(clean_latex(abm.group(1), bib, ref_map))
        p.paragraph_format.space_after = Pt(8)

    # Body from after \end{abstract} to \end{document}
    body_start = abm.end() if abm else main_tex.find(r"\maketitle") + 10
    body_end = main_tex.rfind(r"\end{document}")
    body = main_tex[body_start:body_end]

    tab_counter = 0
    fig_counter = 0
    in_app = False
    sec_num = 0
    sub_num = 0
    app_idx = 0

    lines = body.splitlines()
    i = 0
    para_buf: List[str] = []

    def flush_para() -> None:
        nonlocal para_buf
        txt = clean_latex(" ".join(para_buf), bib, ref_map)
        para_buf = []
        if txt:
            p = doc.add_paragraph(txt)
            p.paragraph_format.space_after = Pt(5)

    while i < len(lines):
        line = lines[i]
        s = line.strip()

        if not s or s.startswith("%") or s in (r"\clearpage", r"\FloatBarrier"):
            flush_para()
            i += 1
            continue

        if s == r"\appendix":
            flush_para()
            in_app = True
            doc.add_page_break()
            i += 1
            continue

        if s.startswith(r"\bibliography{"):
            flush_para()
            doc.add_heading("References", level=1)
            for idx, (k, e) in enumerate(bib.items(), start=1):
                auth = e.get("author", "")
                yr = e.get("year", "")
                tit = e.get("title", "")
                venue = e.get("booktitle") or e.get("journal") or e.get("publisher") or e.get("howpublished") or ""
                ref_p = doc.add_paragraph(f"[{idx}] {auth} ({yr}). {tit}. {venue}.".replace("..", "."))
                ref_p.paragraph_format.space_after = Pt(2)
                for r in ref_p.runs:
                    r.font.size = Pt(9.5)
            i += 1
            continue

        if s.startswith(r"\label{"):
            i += 1
            continue

        if s.startswith(r"\section*{"):
            flush_para()
            title = clean_latex(s[len(r"\section*{") : -1], bib, ref_map)
            doc.add_heading(title, level=1)
            i += 1
            continue

        if s.startswith(r"\section{"):
            flush_para()
            title = clean_latex(s[len(r"\section{") : -1], bib, ref_map)
            if in_app:
                app_idx += 1
                prefix = f"Appendix {chr(ord('A') + app_idx - 1)}: "
            else:
                sec_num += 1
                sub_num = 0
                prefix = f"{sec_num}. "
            doc.add_heading(prefix + title, level=1)
            i += 1
            continue

        if s.startswith(r"\subsection{"):
            flush_para()
            sub_num += 1
            title = clean_latex(s[len(r"\subsection{") : -1], bib, ref_map)
            doc.add_heading(f"{sec_num}.{sub_num} {title}", level=2)
            i += 1
            continue

        if s.startswith(r"\paragraph{"):
            flush_para()
            arg, end_pos = extract_balanced_arg(s, len(r"\paragraph") - 1)
            rest = clean_latex(s[end_pos:], bib, ref_map)
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(3)
            r0 = p.add_run(clean_latex(arg, bib, ref_map) + " ")
            r0.bold = True
            if rest:
                p.add_run(rest)
            i += 1
            continue

        if s.startswith(r"\begin{itemize}") or s.startswith(r"\begin{enumerate}"):
            flush_para()
            is_num = s.startswith(r"\begin{enumerate}")
            end_tok = r"\end{enumerate}" if is_num else r"\end{itemize}"
            item_num = 0
            i += 1
            item_buf: List[str] = []
            while i < len(lines) and lines[i].strip() != end_tok:
                ls = lines[i].strip()
                if ls.startswith(r"\item"):
                    if item_buf:
                        item_num += 1
                        prefix = f"{item_num}. " if is_num else "• "
                        pi = doc.add_paragraph(prefix + clean_latex(" ".join(item_buf), bib, ref_map))
                        pi.paragraph_format.left_indent = Inches(0.25)
                        pi.paragraph_format.space_after = Pt(2.5)
                        item_buf = []
                    item_buf.append(ls[len(r"\item") :].strip())
                else:
                    item_buf.append(ls)
                i += 1
            if item_buf:
                item_num += 1
                prefix = f"{item_num}. " if is_num else "• "
                pi = doc.add_paragraph(prefix + clean_latex(" ".join(item_buf), bib, ref_map))
                pi.paragraph_format.left_indent = Inches(0.25)
                pi.paragraph_format.space_after = Pt(2.5)
            i += 1
            continue

        if s.startswith(r"\begin{lstlisting}"):
            flush_para()
            code_lines: List[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != r"\end{lstlisting}":
                code_lines.append(lines[i])
                i += 1
            pc = doc.add_paragraph()
            pc.paragraph_format.left_indent = Inches(0.2)
            pc.paragraph_format.space_before = Pt(2)
            pc.paragraph_format.space_after = Pt(4)
            rc = pc.add_run("\n".join(code_lines))
            rc.font.name = "Consolas"
            rc.font.size = Pt(8.5)
            rc.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
            i += 1
            continue

        if s.startswith(r"\begin{figure"):
            flush_para()
            fig_lines = [s]
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(r"\end{figure"):
                fig_lines.append(lines[i].strip())
                i += 1
            fig_blob = "\n".join(fig_lines)
            im = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", fig_blob)
            cm = re.search(r"\\caption\b", fig_blob)
            fig_cap = ""
            if cm:
                rcap, _ = extract_balanced_arg(fig_blob, cm.end())
                fig_cap = clean_latex(rcap, bib, ref_map)
            if im:
                fig_counter += 1
                rel_fig = im.group(1)
                png_path = PAPER_DIR / pathlib.Path(rel_fig).with_suffix(".png")
                if png_path.exists():
                    pi = doc.add_paragraph()
                    pi.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    pi.paragraph_format.space_before = Pt(6)
                    pi.paragraph_format.space_after = Pt(2)
                    pi.add_run().add_picture(str(png_path), width=Inches(6.2))
                pf = doc.add_paragraph()
                pf.paragraph_format.space_after = Pt(6)
                rf0 = pf.add_run(f"Figure {fig_counter}: ")
                rf0.bold = True
                rf0.font.size = Pt(9.5)
                rf1 = pf.add_run(fig_cap)
                rf1.font.size = Pt(9.5)
            i += 1
            continue

        if s.startswith(r"\begin{table"):
            flush_para()
            tbl_lines = [s]
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(r"\end{table"):
                tbl_lines.append(lines[i])
                i += 1
            if i < len(lines):
                tbl_lines.append(lines[i])
            tab_counter += 1
            cap, _, rows, note = parse_tabular_block("\n".join(tbl_lines), bib, ref_map)
            add_formatted_table(doc, tab_counter, cap, rows, note)
            i += 1
            continue

        if s.startswith(r"\input{tables/"):
            flush_para()
            rel = re.search(r"\\input\{([^}]+)\}", s).group(1)
            tpath = PAPER_DIR / rel
            if tpath.exists():
                tab_raw = tpath.read_text(encoding="utf-8")
                blocks = re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", tab_raw, re.S)
                for blk in blocks:
                    tab_counter += 1
                    cap, _, rows, note = parse_tabular_block(blk, bib, ref_map)
                    add_formatted_table(doc, tab_counter, cap, rows, note)
            i += 1
            continue

        para_buf.append(s)
        i += 1

    flush_para()
    out_path = PAPER_DIR / "main.docx"
    doc.save(out_path)
    print(f"Saved {out_path} ({out_path.stat().st_size} bytes, {tab_counter} tables, {fig_counter} figures)")
    return out_path


if __name__ == "__main__":
    build_docx()
