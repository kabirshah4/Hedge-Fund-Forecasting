"""Each built PDF must contain every table, figure and reference its source asks for, and no blank page. Usage: python tests/check_pdfs.py"""
import re, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "paper"
def src(p):
    s = re.sub(r"(?<!\\)%.*", "", p.read_text())
    def inc(m):
        q = R / (m[1] if m[1].endswith(".tex") else m[1] + ".tex"); return src(q) if q.exists() else ""
    return re.sub(r"\\input\{([^}]*)\}", inc, s)
bad = 0
for n in ("main", "anonymous", "appendix"):
    if not (R / f"{n}.pdf").exists() or not (R / f"{n}.tex").exists(): print("SKIP", n); continue
    s = src(R / f"{n}.tex"); t = subprocess.run(["pdftotext", str(R / f"{n}.pdf"), "-"], capture_output=True, text=True).stdout
    tex = {"tables": sum("\\caption" in b for b in re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", s, re.S)), "figures": len(re.findall(r"\\begin\{figure\*?\}", s)),
           "references": len({k.strip() for c in re.findall(r"\\cite\w*\{([^}]*)\}", s) for k in c.split(",")})}
    pdf = {"tables": len(set(re.findall(r"^\s*Table (\d+):", t, re.M))), "figures": len(set(re.findall(r"^\s*Figure (\d+):", t, re.M))),
           "references": len(set(re.findall(r"^\s*\[(\d+)\] [A-Z]", t, re.M)))}
    blank = [i + 1 for i, p in enumerate(t.split("\f")[:-1]) if len(p.split()) < 40]
    unres = len(re.findall(r'\u2047|\?\?|\[\?', t)); ok = tex == pdf and not blank and not unres; bad += not ok; print("PASS" if ok else "FAIL", n, "source", tex, "pdf", pdf, "blank pages", blank, "unresolved", unres)
sys.exit(bool(bad))
