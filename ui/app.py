"""Streamlit front end. Start everything with scripts/app.ps1 (API on :8000, UI on :8501)."""

import os

import httpx
import pandas as pd
import streamlit as st

API = os.environ.get("NBARAG_API", "http://127.0.0.1:8000")
MARKETS = ["", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov", "pts_reb", "pts_ast",
           "reb_ast", "pts_reb_ast", "stl_blk"]
DISCLAIMER = ("Research only. In testing the model showed no proven edge against closing "
              "lines; probabilities stay close to the bookmaker's. Bet only what you can lose.")

st.set_page_config(page_title="NBA betting research", page_icon="🏀", layout="wide")


def get(path: str, timeout: float = 120, **params) -> dict | None:
    try:
        r = httpx.get(f"{API}{path}", params={k: v for k, v in params.items() if v},
                      timeout=timeout)
    except httpx.HTTPError as e:
        st.error(f"API not reachable at {API} ({type(e).__name__}). Is scripts/app.ps1 running?")
        return None
    if r.status_code != 200:
        st.warning(r.json().get("detail", r.text))
        return None
    return r.json()


def pct(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df.assign(**{c: (100 * df[c]).round(1) for c in cols if c in df})


with st.sidebar:
    st.title("🏀 NBA research")
    day = st.date_input("Date (US Eastern)", pd.Timestamp.now("America/New_York").date())
    day = day.strftime("%Y-%m-%d")
    g = get("/games", date=day)
    if g:
        st.caption(f"{len(g['games'])} games")
        for x in g["games"]:
            score = (f" {x['away_score']}-{x['home_score']}" if x["away_score"] is not None
                     else "")
            st.write(f"{x['tipoff_et']} ET  {x['away']} @ {x['home']}{score}")
    st.caption(DISCLAIMER)

ask_tab, slate_tab, player_tab = st.tabs(["Ask", "Props", "Player"])

with ask_tab:
    st.caption("Ask about tonight's props, players, injuries or matchups. Answers cite "
               "[S] stats and [N] news sources.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for m in st.session_state.chat:
        with st.chat_message("user" if m["role"] == "user" else "assistant"):
            st.markdown(m["text"])
            if m.get("meta"):
                st.caption(m["meta"])
            if m.get("sources"):
                with st.expander("Sources"):
                    for s in m["sources"]:
                        link = f" [link]({s['url']})" if s.get("url") else ""
                        st.markdown(f"**[{s['ref']}]** {s['title']} ({s.get('date', '')}){link}")
    q = st.chat_input("e.g. Is Rudy Gobert under 1.5 blocks worth a look tonight?")
    if q:
        history = [{"role": m["role"], "text": m["text"]} for m in st.session_state.chat]
        st.session_state.chat.append({"role": "user", "text": q})
        with st.spinner("Researching (tools + Gemini)..."):
            try:
                r = httpx.post(f"{API}/ask", json={"question": q, "history": history},
                               timeout=300)
                a = r.json() if r.status_code == 200 else None
                err = None if a else r.json().get("detail", r.text)
            except httpx.HTTPError as e:
                a, err = None, f"API not reachable ({type(e).__name__})"
        if a:
            tools = ", ".join(s["tool"] for s in a["steps"]) or "none"
            st.session_state.chat.append({
                "role": "model", "sources": a["sources"], "text": a["answer"],
                "meta": f"{a['model']} · {a['seconds']} s · tools: {tools}"})
        else:
            st.session_state.chat.append({"role": "model", "text": f"⚠️ {err}"})
        st.rerun()
    if st.session_state.chat and st.button("Clear chat"):
        st.session_state.chat = []
        st.rerun()

with slate_tab:
    c1, c2, c3, c4 = st.columns(4)
    team = c1.text_input("Team", placeholder="e.g. Knicks or NYK")
    market = c2.selectbox("Market", MARKETS)
    min_edge = c3.slider("Min expected value %", -10.0, 10.0, -10.0, 0.5)
    c4.write("")
    go = c4.button("Load props", type="primary")
    if go:
        with st.spinner("Fetching current lines from ESPN (about 30 s if not cached)..."):
            s = get("/slate", timeout=300, date=day, team=team, market=market,
                    min_edge=min_edge / 100)
        if s:
            df = pct(pd.DataFrame(s["props"]), ["model_p", "book_p", "cal_p", "ev"])
            if s.get("note"):
                st.info(s["note"])
            st.caption(f"Lines fetched {s['lines_fetched_utc']} UTC · {len(df)} props. "
                       + s["how_to_read"] + " Percent columns are in %.")
            st.dataframe(df, use_container_width=True, hide_index=True, height=600)

with player_tab:
    name = st.text_input("Player", placeholder="e.g. Jalen Brunson")
    if name:
        p = get(f"/player/{name}")
        if p:
            st.subheader(f"{p['player']} · {p['team']} · {p['season']} ({p['season_games']} "
                         "games)")
            avg = pd.DataFrame({"season": p["season_avg"],
                                "last 10": next(v for k, v in p.items() if k.startswith("last_")
                                                and k.endswith("_avg"))}).T
            st.dataframe(avg, use_container_width=True)
            proj = p["next_game_projection"]
            if isinstance(proj, list):
                st.markdown("**Next game projection** (assumes he plays)")
                st.dataframe(pd.DataFrame(proj), use_container_width=True, hide_index=True)
            else:
                st.info(f"Projection: {proj}")
            st.markdown("**Recent games**")
            st.dataframe(pd.DataFrame(p["last_games"]), use_container_width=True,
                         hide_index=True)
            n = get("/news", q=f"{p['player']} injury status", player=p["player"], days=10, k=6)
            if n and isinstance(n["results"], list):
                st.markdown("**Latest news (10 days)**")
                for r in n["results"]:
                    st.markdown(f"- {r['date_et']} · *{r['type']}* · {r['title']}")
