"""LLM 없이 파일 도구와 점검 코드를 확인한다. python check_files.py"""
import json
import time

import files
import graph
from files import HERE, Workspace, base_dir, make_tools, mask
from graph import check_item, score

ws = Workspace(base_dir("sample"), ["."])
assert ws.resolve("../../.env") is None, "허용한 폴더 밖은 열리면 안 된다"
assert files.blocked(files.Path("a/.env")) and files.blocked(files.Path("stretch-prompts-private/a.md"))
assert mask("a@b.co.kr 010-1234-5678") == "○○ ○○"

tools, trace = make_tools(ws, 2)
for _ in range(3):
    last = tools[0].invoke({"path": "할일앱"})
assert len(trace) == 2 and "모두 썼습니다" in last, "예산을 넘은 호출은 실행되면 안 된다"

item = {"name": "추가", "status": "끝남", "evidence_file": "할일앱/todo.py", "quote": "items.append(text)", "note": ""}
args = ("할일앱", "계획", "할일앱/PRD.md", ws)
assert check_item(item, *args) == []
for wrong in ({"quote": "지어낸 문장"}, {"evidence_file": "할일앱/없음.py"}, {"evidence_file": ""}, {"quote": ""},
              {"evidence_file": "독서기록봇/bot.py", "quote": "import csv"},
              {"evidence_file": "할일앱/PRD.md", "quote": "- 할 일을 추가할 수 있다."}):
    assert check_item({**item, **wrong}, *args), wrong
s = score({"items": [item, {**item, "quote": "지어낸 문장"}]}, *args)
assert (s["done"], s["total"], s["items"][1]["shown"]) == (1, 2, "확인 안 됨")

# 워커 한 명이 실패해도 다른 결과가 남고, 실패한 과제만 다시 맡기는지 본다
real = graph.create_agent


def broken(*a, **k):
    raise RuntimeError("일부러 낸 오류")


graph.create_agent = broken
task = {"name": "할일앱", "path": "할일앱", "criterion": "계획", "plan_doc": "할일앱/PRD.md", "brief": ""}
bot = {"name": "독서기록봇", "path": "독서기록봇", "criterion": "계획", "plan_doc": "", "brief": ""}
fail = graph.worker({"base": "sample", "t0": time.time(), "idx": 0, "task": task, "others": [], "round": 1,
                     "problems": [], "previous": None})["results"][0]
graph.create_agent = real
ok = {**fail, "idx": 1, "error": "", "report": {"items": [{**item, "evidence_file": "독서기록봇/bot.py", "quote": "import csv"}],
                                                 "next_steps": [], "unverified": ""}}
state = {"base": "sample", "tasks": [task, bot], "todo": [0, 1], "round": 1, "results": [fail, ok]}
first = graph.review(state)
assert "일부러 낸 오류" in fail["error"] and first["todo"] == [0] and first["round"] == 2
assert graph.review({**state, "todo": [0], "round": 2})["todo"] == [], "상한에 닿으면 멈춰야 한다"
print("점검 코드 확인 통과")

for name, spec in json.loads((HERE / "data" / "inputs.json").read_text(encoding="utf-8")).items():
    if base_dir(spec["base"]).exists() and all((base_dir(spec["base"]) / p).exists() for p in spec["paths"]):
        t = time.time()
        w = Workspace(base_dir(spec["base"]), spec["paths"])
        n, chars = w.size()
        print(f"{spec['title']}: 글 파일 {n}개, {chars:,}자 ({time.time() - t:.1f}초)")
