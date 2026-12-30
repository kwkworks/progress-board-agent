"""팀과 단일 에이전트를 같은 입력으로 돌리고 지표를 잰다.
  python compare.py small medium large --repeat 2   실행하고 저장
  python compare.py --table                         저장된 기록으로 표만 다시 만든다"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from baseline import run_single
from files import HERE, Workspace, base_dir
from graph import run_team

RUNS = HERE / "output" / "runs"
INPUTS = json.loads((HERE / "data" / "inputs.json").read_text(encoding="utf-8"))


def measure(run: dict, expected: list[str]) -> dict:
    """LLM 을 부르지 않고 실행 기록만 센다."""
    ps = run["board"]["projects"]
    items = [i for p in ps for i in p["items"]]
    claims = [i for i in items if i["evidence_file"] or i["status"] == "끝남"]   # 근거를 댔거나 대야 하는 항목
    found = {p["path"] for p in ps if p["items"]}
    return {
        "찾은 프로젝트": f"{len(found & set(expected))}/{len(expected)}",
        "잘못 고른 프로젝트": len(found - set(expected)),
        "진행 항목 수": len(items),
        "근거 확인율(%)": round(100 * sum(not i["problems"] for i in claims) / len(claims)) if claims else 0,
        "처음 냈을 때 걸린 문제": sum(map(len, run["reviews"][0]["problems"].values())) if run["kind"] == "team" and run["reviews"]
        else sum(len(i["problems"]) for i in items),
        "최종 확인 안 됨": sum(bool(i["problems"]) for i in items),
        "도구 호출": run["tool_calls"],
        "토큰": run["tokens"],
        "걸린 시간(초)": round(run["seconds"]),
    }


def save(name: str, kind: str, n: int, run: dict):
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{name}_{kind}_{n}.json").write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")


def one(name: str, n: int):
    spec = INPUTS[name]
    team = run_team(spec["base"], spec["paths"], echo=lambda s: print(f"[{name} {n}] {s}", flush=True))
    save(name, "team", n, team)
    single = run_single(spec["base"], spec["paths"], budget=team["tool_calls"])    # 팀이 실제로 쓴 만큼
    save(name, "single", n, single)
    print(f"[{name} {n}] 단일 에이전트 끝 {single['error']}", flush=True)


def table() -> str:
    out = []
    for name, spec in INPUTS.items():
        runs = {k: [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS.glob(f"{name}_{k}_*.json"))]
                for k in ("team", "single")}
        if not runs["team"]:
            continue
        cols = [(k, m) for k in runs for m in (measure(r, spec["human_split"]) for r in runs[k])]
        head = [f"{'팀' if k == 'team' else '단일'} {sum(c[0] == k for c in cols[:j + 1])}회" for j, (k, _) in enumerate(cols)]
        out += [f"### {spec['title']}", "", "| 지표 | " + " | ".join(head) + " |", "| --- |" + " ---: |" * len(cols)]
        out += [f"| {key} | " + " | ".join(f"{m[key]:,}" if isinstance(m[key], int) else m[key] for _, m in cols) + " |"
                for key in cols[0][1]]
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    for name in a.names:
        s = INPUTS[name]
        files, chars = Workspace(base_dir(s["base"]), s["paths"]).size()
        print(f"{s['title']}: 읽을 수 있는 글 파일 {files}개, {chars:,}자")
    if not a.table:
        with ThreadPoolExecutor(3) as ex:      # 입력끼리만 동시에 돌린다. 같은 입력의 반복은 차례로 돈다
            list(ex.map(lambda x: [one(x, n) for n in range(1, a.repeat + 1)], a.names))
    (HERE / "output" / "compare.md").write_text(table(), encoding="utf-8")
    print(table())
