"""파일 도구: 워커와 단일 에이전트가 똑같이 쓴다. 읽기만 하고, 막을 것은 여기서 코드로 막는다."""
import os
import re
import threading
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.tools import tool

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")

READ_CHARS = 6000      # read_file 한 번에 돌려주는 최대 글자 수
MAX_FILE_BYTES = 1_000_000
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "dist", "build", ".claude",
             "models", "transcripts",        # 모델 파일, 실제 음성 기록
             "reference", HERE.name}         # 회의록과 외부 원문, 이 프로젝트 자신
TEXT_EXT = {".md", ".txt", ".py", ".pyw", ".js", ".jsx", ".ts", ".tsx", ".html", ".css", ".json", ".csv",
            ".toml", ".yml", ".yaml", ".ps1", ".ipynb", ".wiki", ".example", ".gitignore"}
NAMES = sorted((n.strip() for n in os.getenv("MASK_NAMES", "").split(",") if n.strip()), key=len, reverse=True)
# 이름 앞에 붙은 성 한 글자까지 함께 가린다
MASKS = [re.compile("(?:(?<![가-힣])[가-힣])?(?:" + "|".join(map(re.escape, NAMES)) + ")", re.I)] if NAMES else []
MASKS += [re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[\w-]{1,64}\.[\w.]{2,64}"), re.compile(r"sk-[\w-]{16,}"), re.compile(r"01\d-\d{3,4}-\d{4}")]


@lru_cache(maxsize=2048)
def mask(text: str) -> str:
    """이름, 이메일, 키, 전화번호를 가린다. 모델에게 가기 전에 부른다."""
    for m in MASKS:
        text = m.sub("○○", text)
    return text


def base_dir(kind: str) -> Path:
    if kind == "sample":
        return HERE / "data" / "sample_workspace"
    return Path(os.getenv("WORK_ROOT") or HERE.parent.parent).resolve()


def blocked(rel: Path) -> bool:
    if any(p in SKIP_DIRS or "private" in p.lower() for p in rel.parts):
        return True
    name = rel.name
    return (name.startswith(".env") and name != ".env.example") or name == "secrets.toml" or mask(name) != name


class Workspace:
    """허용한 폴더 안에서만 파일을 찾는다. 경로는 모두 base 기준 상대 경로로 쓴다."""

    def __init__(self, base: Path, roots: list[str]):
        self.base = base.resolve()
        self.roots = [(self.base / r).resolve() for r in roots]

    def resolve(self, path: str) -> Path | None:
        p = (self.base / path.strip().strip("/\\")).resolve()
        if not any(p == r or r in p.parents for r in self.roots):
            return None
        if blocked(p.relative_to(self.base)) or not p.exists():
            return None
        return p

    def rel(self, p: Path) -> str:
        return p.relative_to(self.base).as_posix()

    def walk(self, start: Path):
        for d, dirs, files in os.walk(start):
            dirs[:] = sorted(x for x in dirs if not blocked((Path(d) / x).relative_to(self.base)))
            for f in sorted(files):
                p = Path(d) / f
                if not blocked(p.relative_to(self.base)):
                    yield p

    def text(self, p: Path) -> str | None:
        """글 파일이면 이름을 가린 내용을, 아니면 None 을 준다."""
        if not p.is_file() or (p.suffix.lower() not in TEXT_EXT and p.name not in TEXT_EXT):
            return None
        if p.stat().st_size > MAX_FILE_BYTES:
            return None
        return mask(p.read_text(encoding="utf-8", errors="replace"))

    def listing(self, start: Path, limit: int = 150) -> str:
        """폴더마다 파일 이름과 크기를 적는다. 파일이 많은 폴더는 앞 12개만 보인다."""
        groups: dict[str, list[str]] = {}
        for p in self.walk(start):
            groups.setdefault(self.rel(p.parent), []).append(f"{p.name} ({p.stat().st_size:,}B)")
        lines = []
        for d, fs in groups.items():
            lines.append(f"[{d}] 파일 {len(fs)}개")
            lines += [f"  {f}" for f in fs[:12]]
            if len(fs) > 12:
                lines.append(f"  … 외 {len(fs) - 12}개")
        if len(lines) > limit:
            lines = lines[:limit] + [f"… 이하 {len(lines) - limit}줄 생략. 하위 폴더를 지정해 다시 부르세요"]
        return "\n".join(lines) or "(빈 폴더)"

    def overview(self) -> str:
        """코디네이터와 단일 에이전트가 처음 받는 지도. 파일 내용은 없다."""
        out = []
        for r in self.roots:
            out.append(f"## {self.rel(r)}")
            for p in sorted(r.iterdir()):
                if blocked(p.relative_to(self.base)):
                    continue
                if p.is_file():
                    out.append(f"- 파일 {p.name}")
                    continue
                fs = list(self.walk(p))
                tops = [f.name for f in fs if f.parent == p][:12]
                plans = [self.rel(f) for f in fs if f.name.lower() in
                         {"prd.md", "readme.md", "report.md", "plan.md", "todo.md", "work_units.md"}][:6]
                out.append(f"- 폴더 {self.rel(p)} (파일 {len(fs)}개) 바로 안: {', '.join(tops) or '없음'}"
                           + (f" / 계획·설명 문서: {', '.join(plans)}" if plans else ""))
        return "\n".join(out)

    def size(self) -> tuple[int, int]:
        """읽을 수 있는 글 파일 수와 전체 글자 수. 판별 질문의 근거로 쓴다."""
        texts = [t for r in self.roots for p in self.walk(r) if (t := self.text(p)) is not None]
        return len(texts), sum(map(len, texts))


def make_tools(ws: Workspace, budget: int):
    """도구 세 개와 호출 기록을 만든다. 세 도구가 예산 하나를 나눠 쓰고, 넘으면 실행하지 않는다."""
    trace, lock = [], threading.Lock()

    def call(name: str, arg: str, fn):
        with lock:
            if len(trace) >= budget:
                return f"호출 예산 {budget}번을 모두 썼습니다. 지금까지 읽은 것만으로 답을 내세요."
            entry = {"tool": name, "arg": mask(arg), "chars": 0}
            trace.append(entry)
        out = fn()
        entry["chars"] = len(out)
        return f"{out}\n\n(남은 호출 {budget - len(trace)}번)"

    @tool
    def list_files(path: str) -> str:
        """폴더 안의 파일 이름과 크기를 하위 폴더까지 보여 준다. path 예: 06.폴더/프로젝트"""
        def run():
            p = ws.resolve(path)
            return ws.listing(p) if p and p.is_dir() else f"폴더를 찾을 수 없습니다: {path}"
        return call("list_files", path, run)

    @tool
    def read_file(path: str, start: int = 0) -> str:
        """글 파일을 start 번째 글자부터 6,000자 읽는다. path 는 list_files 에 나온 폴더와 파일 이름을 이어 쓴다."""
        def run():
            p = ws.resolve(path)
            t = ws.text(p) if p else None
            if t is None:
                return f"읽을 수 없는 파일입니다: {path}"
            begin = max(0, start)
            more = f"\n… 전체 {len(t):,}자 중 {begin + READ_CHARS:,}자까지" if len(t) > begin + READ_CHARS else ""
            return t[begin:begin + READ_CHARS] + more
        return call("read_file", f"{path}" + (f" ({start}자부터)" if start else ""), run)

    @tool
    def search_text(path: str, keyword: str) -> str:
        """폴더 안의 글 파일에서 keyword 가 든 줄을 최대 30개 찾는다. 기능이 구현됐는지 넓게 확인할 때 쓴다."""
        def run():
            p = ws.resolve(path)
            if not p or not keyword.strip():
                return f"찾을 수 없는 경로이거나 검색어가 비었습니다: {path}"
            hits = []
            for f in ([p] if p.is_file() else ws.walk(p)):
                for n, line in enumerate((ws.text(f) or "").splitlines(), 1):
                    if keyword.lower() in line.lower():
                        hits.append(f"{ws.rel(f)}:{n}: {line.strip()[:200]}")
                        if len(hits) >= 30:
                            return "\n".join(hits)
            return "\n".join(hits) or "찾은 줄이 없습니다."
        return call("search_text", f"{path} «{keyword}»", run)

    return [list_files, read_file, search_text], trace
