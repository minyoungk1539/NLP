"""로그·오류 메시지에 로컬 절대경로를 남기지 않는다 (CLAUDE.md 4절: 코드·로그에 절대경로 금지).

- scrub(s): 프로젝트 루트 경로 → 상대 경로, 홈 디렉터리 → '~'
- install_excepthook(): 처리되지 않은 예외의 traceback도 scrub해서 출력 (rag 패키지를 import하면 자동 설치)
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_HOME = str(Path.home())


def scrub(s: str) -> str:
    s = s.replace(str(ROOT) + "/", "").replace(str(ROOT), ".")
    return s.replace(_HOME, "~") if _HOME not in ("", "/") else s


def _hook(t, v, tb) -> None:
    sys.stderr.write(scrub("".join(traceback.format_exception(t, v, tb))))


def install_excepthook() -> None:
    if sys.excepthook is sys.__excepthook__:
        sys.excepthook = _hook
