"""Program of Thoughts (Chen et al., 2022) 보조: 숫자 선택지 판별, 코드 추출·실행, 출력값 → 선택지 매핑."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

_NUM = re.compile(r"-?\d[\d,]*\.?\d*(?:[eE]-?\d+)?|-?\.\d+")
_NUMERIC_OPT = re.compile(r"[\s$€£%\-+.,\d/a-zA-Z]{0,4}[\d][\d\s$€£%\-+.,/]*[a-zA-Z%]{0,12}")


def numbers(s: str) -> list[float]:
    out = []
    for m in _NUM.findall(s or ""):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def is_numeric_question(options: dict[str, str]) -> bool:
    opts = list(options.values())
    return bool(opts) and sum(bool(_NUMERIC_OPT.fullmatch(o.strip())) for o in opts) >= len(opts) * 0.6


def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    return blocks[-1] if blocks else None


def run_code(code: str, timeout: float = 10.0) -> str | None:
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "pot.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            r = subprocess.run([sys.executable, "-I", p], cwd=d, capture_output=True, text=True, timeout=timeout,
                               encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            return None
        return r.stdout if r.returncode == 0 else None


def match_option(stdout: str, options: dict[str, str], tol: float = 0.01):
    """출력의 마지막 숫자(들)를 선택지 숫자와 비교. (letter, rel_err) 또는 (None, None)."""
    vals = numbers((stdout or "").strip().splitlines()[-1] if (stdout or "").strip() else "")
    if not vals:
        return None, None
    best = []
    for k, o in options.items():
        ov = numbers(o)
        if not ov:
            continue
        n = min(len(ov), len(vals))
        errs = []
        for scale in (1, 100, 0.01):
            e = sum(abs(vals[-n:][i] * scale - ov[:n][i]) / max(abs(ov[:n][i]), 1e-9) for i in range(n)) / n
            errs.append(e + (0 if scale == 1 else 1e-6))
        best.append((min(errs), k))
    if not best:
        return None, None
    best.sort()
    err, k = best[0]
    if err > tol or (len(best) > 1 and best[1][0] <= err * 1.5 + 1e-9):
        return None, err
    return k, err
