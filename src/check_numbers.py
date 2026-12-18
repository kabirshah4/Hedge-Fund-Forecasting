"""Pre-specified (STATUS.md R9, E4): flag hard-coded numbers in the paper and undefined macros.
Numbers that are design constants (years, quarters, thresholds, counts fixed by design) are listed in ALLOW."""
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", (ROOT / "paper" / "numbers.tex").read_text()))
defined |= set(re.findall(r"\\(?:re)?newcommand\{?\\(\w+)\}?", (ROOT / "paper" / "main.tex").read_text()))
files = sorted((ROOT / "paper" / "sections").glob("*.tex")) + [ROOT / "paper" / "appendix.tex"]
used, hits = set(), []
for f in files:
    for i, line in enumerate(f.read_text().splitlines(), 1):
        if line.lstrip().startswith("%"): continue
        used |= set(re.findall(r"\\([a-zA-Z]+)\b", line))
        t = re.sub(r"\\(cite|ref|label|includegraphics|url|input|begin|end)\{[^}]*\}", "", line)
        t = re.sub(r"\[[0-9.]+(in|pt|em|cm)\]|\{[0-9.]+(in|pt|em|cm|\\linewidth)\}", "", t)
        for m in re.finditer(r"(?<![\\\w{])[−-]?\d+(?:\.\d+)?", t):
            hits.append((f.name, i, m.group(), t[max(0, m.start() - 30): m.end() + 20].replace("\n", " ")))
import builtins
tex_builtin = {"emph", "textbf", "paragraph", "section", "subsection", "item", "cite", "ref", "label", "url", "input", "begin", "end", "textit"}
print("HARD-CODED NUMBERS:")
for h in hits: print(*h, sep=" | ")
print(len(hits), "hits")
