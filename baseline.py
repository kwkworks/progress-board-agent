"""비교 대상: 같은 도구, 코디네이터와 같은 큰 모델, 팀이 실제로 쓴 만큼의 호출 횟수를 준 에이전트 하나"""
import time

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import BaseModel

from files import Workspace, base_dir, make_tools
from graph import LEAD_MODEL, MAX_WORKERS, PLAN_PROMPT, RULES, Report, Task, chat, fix_criterion, make_board, score, tokens


class ProjectReport(Task, Report):
    """팀의 과제 칸과 워커 결과 칸을 합친 것. 혼자 나누고 혼자 채운다."""


class SingleReport(BaseModel):
    projects: list[ProjectReport]


SINGLE_PROMPT = ("너는 혼자 일하는 에이전트다. 폴더 지도에서 프로젝트를 고르고, 파일을 읽어 프로젝트마다 진행 항목표를 만든다.\n"
                 + "\n".join(PLAN_PROMPT.splitlines()[1:-1]) + "\n" + RULES)


def run_single(base: str, paths: list, budget: int) -> dict:
    t0 = time.time()
    ws = Workspace(base_dir(base), paths)
    tools, trace = make_tools(ws, budget)
    board, tasks, error = {"headline": "", "projects": [], "stray_numbers": []}, [], ""
    with get_usage_metadata_callback() as cb:
        try:
            agent = create_agent(chat(LEAD_MODEL), tools=tools, system_prompt=SINGLE_PROMPT.format(budget=budget),
                                 response_format=ToolStrategy(SingleReport),
                                 middleware=[ModelCallLimitMiddleware(run_limit=budget + 5)])
            out = agent.invoke({"messages": [{"role": "user", "content": ws.overview()}]})
            projects = []
            for p in out["structured_response"].model_dump()["projects"][:MAX_WORKERS]:
                p["path"] = p["path"].strip("/")
                p["criterion"], p["plan_doc"] = fix_criterion(p["criterion"], p["plan_doc"], ws)
                tasks.append({k: p[k] for k in ("name", "path", "criterion", "plan_doc", "brief")})
                projects.append({"name": p["name"], "path": p["path"], "criterion": p["criterion"], "plan_doc": p["plan_doc"],
                                 "next_steps": p["next_steps"], "unverified": p["unverified"], "failed": "",
                                 **score(p, p["path"], p["criterion"], p["plan_doc"], ws)})
            board = make_board(projects)
        except Exception as e:
            error = f"{type(e).__name__}: {str(e)[:200]}"
    return {"kind": "single", "base": base, "paths": paths, "budget": budget, "tasks": tasks, "board": board, "error": error,
            "trace": trace, "tool_calls": len(trace), "tokens": tokens(cb),
            "tokens_by_model": {m: u["total_tokens"] for m, u in cb.usage_metadata.items()},
            "seconds": round(time.time() - t0, 1)}
