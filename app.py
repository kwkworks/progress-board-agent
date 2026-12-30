"""데모 화면. 실행: streamlit run app.py"""
import json
import os

import altair as alt
import pandas as pd
import streamlit as st

from compare import INPUTS, RUNS
from files import base_dir
from graph import MAX_ROUNDS, TOOL_BUDGET, latest, stream_team

st.set_page_config(page_title="프로젝트 현황판", layout="wide")
MARK = {"끝남": "✅", "진행 중": "🟡", "안 함": "⬜", "확인 안 됨": "⚠️"}


def show_board(board: dict):
    st.header("현황판")
    st.write(board["headline"])
    if board["stray_numbers"]:
        st.warning(f"모델이 쓴 글에 확인되지 않은 진행도 숫자가 있습니다: {', '.join(board['stray_numbers'])}")
    for p in board["projects"]:
        with st.container(border=True):
            left, right = st.columns([2, 3])
            left.subheader(p["name"])
            left.progress(p["done"] / p["total"] if p["total"] else 0.0, text=f"{p['total']}개 중 {p['done']}개 끝남")
            left.caption(f"{p['path']} · 기준: {p['criterion']}")
            if p["failed"]:
                right.error(f"워커가 실패해 확인하지 못했습니다: {p['failed']}")
            right.write(p["summary"])
            if p["remaining"]:
                right.markdown("**남은 일**\n" + "\n".join(f"{n}. {x}" for n, x in enumerate(p["remaining"], 1)))
            with st.expander("항목과 근거 보기"):
                items_table(p["items"])


def items_table(items: list):
    st.dataframe(pd.DataFrame([{
        "상태": f"{MARK[i['shown']]} {i['shown']}", "항목": i["name"], "판단 이유": i["note"],
        "근거 파일": i["evidence_file"], "근거 문장": i["quote"]} for i in items]), hide_index=True, width="stretch")


def show_team(run: dict):
    st.header("팀이 일한 과정")
    st.subheader("코디네이터가 나눈 과제")
    st.table(pd.DataFrame([{"프로젝트": t["name"], "기준": t["criterion"], "지시": t["brief"]} for t in run["tasks"]],
                          index=range(1, len(run["tasks"]) + 1)))
    st.caption(f"제외한 것: {run['skipped']}")

    st.subheader("워커가 출발하고 돌아온 시간")
    bars = pd.DataFrame([{"워커": run["tasks"][r["idx"]]["name"], "시작": r["start"], "끝": r["end"],
                          "구분": "처음" if r["round"] == 1 else "다시 맡김"} for r in run["results"]])
    if len(bars):
        st.altair_chart(alt.Chart(bars).mark_bar(height=18, cornerRadius=3).encode(
            x=alt.X("시작:Q", title="실행 시작 후 지난 시간(초)"), x2="끝:Q",
            y=alt.Y("워커:N", title=None, sort=None, axis=alt.Axis(labelLimit=260)),
            color=alt.Color("구분:N", scale=alt.Scale(domain=["처음", "다시 맡김"], range=["#2a78d6", "#eb6834"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["워커", "구분", "시작", "끝"]).properties(height=alt.Step(34)), width="stretch")

    st.subheader("다시 맡긴 일")
    again = [r for r in run["reviews"] if r["problems"]]
    if not again:
        st.write("점검에서 문제가 나오지 않아 다시 맡긴 일이 없습니다.")
    for r in again:
        for i, probs in r["problems"].items():
            tail = "다시 맡김" if r["round"] < MAX_ROUNDS else "상한에 닿아 '확인 안 됨'으로 표시"
            st.markdown(f"**{run['tasks'][int(i)]['name']}** ({r['round']}번째 점검, {tail})\n"
                        + "\n".join(f"- {p}" for p in probs))

    st.subheader("워커마다 받은 과제와 돌려준 결과")
    last = latest(run["results"])
    for r in sorted(run["results"], key=lambda r: (r["idx"], r["round"])):
        name = run["tasks"][r["idx"]]["name"] + ("" if r["round"] == 1 else " (다시 맡김)")
        used = "현황판에 쓴 결과" if last[r["idx"]]["round"] == r["round"] else "다시 맡기기 전 결과"
        with st.expander(f"{name} · 도구 {len(r['trace'])}/{TOOL_BUDGET}번 · {r['tokens']:,}토큰 · "
                         f"{r['end'] - r['start']:.0f}초 · {used}"):
            a, b = st.columns(2)
            a.markdown("**받은 과제**")
            a.text(r["order"])
            b.markdown("**읽은 파일**")
            b.dataframe(pd.DataFrame(r["trace"]).rename(columns={"tool": "도구", "arg": "대상", "chars": "읽은 글자"}),
                        hide_index=True, width="stretch")
            st.markdown("**돌려준 결과**")
            if r["report"]:
                items_table([{**i, "shown": i["status"]} for i in r["report"]["items"]])
                st.write("확인하지 못한 점:", r["report"]["unverified"] or "없음")
            else:
                st.error(r["error"])


st.title("프로젝트 현황판")
st.write("작업 폴더를 넣으면 코디네이터가 프로젝트를 골라 워커에게 하나씩 맡기고, 근거가 확인된 진행도만 모아 보여 줍니다.")

if not os.getenv("OPENAI_API_KEY"):
    st.info("OPENAI_API_KEY가 없어 새로 실행할 수 없습니다. 저장된 기록은 볼 수 있습니다.")

ready = {k: v for k, v in INPUTS.items() if all((base_dir(v["base"]) / p).exists() for p in v["paths"])}
run_tab, saved_tab = st.tabs(["새로 실행", "저장된 기록"])

with run_tab:
    choice = st.selectbox("입력", [*ready, "custom"], index=[*ready].index("sample"),
                          format_func=lambda k: ready[k]["title"] if k in ready else "폴더 직접 적기")
    if choice == "custom":
        base = "work"
        st.caption("작업 폴더 기준의 상대 경로를 한 줄에 하나씩 적습니다. 키 파일과 private 폴더는 읽지 않습니다.")
        paths = [p.strip() for p in st.text_area("폴더", placeholder="해커톤/office-reset").splitlines() if p.strip()]
    else:
        base, paths = ready[choice]["base"], ready[choice]["paths"]
        st.caption("넣는 폴더: " + (", ".join(paths) if base == "work" else "data/sample_workspace"))
    if st.button("현황 확인하기", type="primary", disabled=not os.getenv("OPENAI_API_KEY")):
        root = base_dir(base)
        bad = [p for p in paths if not (root / p).resolve().is_relative_to(root) or not (root / p).is_dir()]
        if not paths or bad:
            st.error(f"폴더를 찾을 수 없습니다: {', '.join(bad) or '적은 폴더가 없음'}")
        else:
            st.session_state.pop("run", None)
            with st.status("에이전트 팀이 일하고 있습니다", expanded=True) as status:
                try:
                    for kind, value in stream_team(base, paths):
                        if kind == "log":
                            st.text(value)
                        else:
                            st.session_state.run = value
                    status.update(label="끝났습니다", state="complete", expanded=False)
                except Exception as e:
                    status.update(label="실행하지 못했습니다", state="error")
                    st.error(f"{type(e).__name__}: {str(e)[:300]}")
    if run := st.session_state.get("run"):
        st.caption(f"도구 {run['tool_calls']}번 · {run['tokens']:,}토큰 · {run['seconds']:.0f}초")
        show_board(run["board"])
        show_team(run)

with saved_tab:
    files = sorted(RUNS.glob("*.json"))
    if not files:
        st.write("저장된 기록이 없습니다.")
    else:
        def label(p):
            name, kind, n = p.stem.rsplit("_", 2)
            return f"{INPUTS[name]['title']} · {'팀' if kind == 'team' else '단일 에이전트'} {n}회"
        pick = st.selectbox("기록", files, format_func=label)
        old = json.loads(pick.read_text(encoding="utf-8"))
        st.caption(f"도구 {old['tool_calls']}번 · {old['tokens']:,}토큰 · {old['seconds']:.0f}초")
        show_board(old["board"])
        if old["kind"] == "team":
            show_team(old)
