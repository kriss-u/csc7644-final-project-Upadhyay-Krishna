"""Streamlit web UI for Debate Coach — all modes supported."""

from __future__ import annotations

import base64
import json
import queue
import threading
import uuid
from collections.abc import Generator
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import streamlit as st
from streamlit_javascript import st_javascript

from app.agents.position import PositionPair, generate_positions
from app.db.models import Evaluation as DBEvaluation
from app.db.models import Session as DBSession
from app.db.models import Turn as DBTurn
from app.db.session import SessionLocal
from app.agents.researcher import ResearchOutput, run_researcher
from app.core import orchestrator
from app.core.validator import ValidationError

# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Debate Coach",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --chat-composer-offset: 4.7rem;
    }

    .main .block-container {
        padding-bottom: 6rem;
    }

    /* ── Primary buttons use black ── */
    [data-testid="stBaseButton-primary"],
    button[kind="primary"] {
        background-color: #1a1a1a !important;
        border-color: #1a1a1a !important;
        color: #ffffff !important;
    }
    [data-testid="stBaseButton-primary"]:hover {
        background-color: #333 !important;
        border-color: #333 !important;
    }

    /* ── Green evaluate button (marker-based targeting) ── */
    div:has(#eval-btn-marker) + div button {
        background-color: #2E7D32 !important;
        border-color: #2E7D32 !important;
        color: #ffffff !important;
    }
    div:has(#eval-btn-marker) + div button:hover {
        background-color: #388E3C !important;
        border-color: #388E3C !important;
    }

    /* ── Position cards ── */
    .position-card {
        border: 2px solid;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 0.75rem;
        min-height: 100px;
    }
    .for-card     { border-color: #4CAF50; background: rgba(76,175,80,0.07); }
    .against-card { border-color: #ef5350; background: rgba(239,83,80,0.07); }

    /* ── Debate info banner ── */
    .debate-banner {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem 0.8rem;
        padding: 0.5rem 0.85rem;
        border-radius: 8px;
        border: 1px solid rgba(120,130,210,0.2);
        background: rgba(80,100,200,0.04);
        font-size: 0.9rem;
        margin-bottom: 0.6rem;
    }
    .banner-topic { font-weight: 600; }
    .banner-side-for {
        color: #4CAF50; font-weight: 600;
        background: rgba(76,175,80,0.1);
        padding: 1px 9px; border-radius: 10px;
        border: 1px solid rgba(76,175,80,0.3);
        font-size: 0.78rem; white-space: nowrap;
    }
    .banner-side-against {
        color: #ef5350; font-weight: 600;
        background: rgba(239,83,80,0.1);
        padding: 1px 9px; border-radius: 10px;
        border: 1px solid rgba(239,83,80,0.3);
        font-size: 0.78rem; white-space: nowrap;
    }
    .banner-mode { opacity: 0.6; font-size: 0.81rem; }

    /* ── Position detail inline below banner ── */
    .position-detail {
        display: flex;
        gap: 1.5rem;
        padding: 0.5rem 0.85rem 0.8rem;
        font-size: 0.84rem;
    }
    .position-detail-col { flex: 1; }
    .position-detail-label {
        font-weight: 600;
        font-size: 0.78rem;
        opacity: 0.6;
        margin-bottom: 2px;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .position-detail-text { opacity: 0.85; }

    /* ── Animated thinking indicator ── */
    @keyframes thinking-blink {
        0%, 100% { opacity: 1; }
        50%       { opacity: 0.2; }
    }
    .thinking-indicator {
        display: inline-flex;
        align-items: baseline;
        gap: 1px;
        font-style: italic;
        opacity: 0.65;
        font-size: 0.92rem;
        padding: 4px 0;
    }
    .thinking-dot {
        animation: thinking-blink 1.4s ease-in-out infinite;
    }
    .thinking-dot:nth-child(2) { animation-delay: 0.23s; }
    .thinking-dot:nth-child(3) { animation-delay: 0.46s; }

    /* ── Sticky chat composer ── */
    [data-testid="stChatInput"] {
        position: sticky;
        bottom: 0;
        z-index: 90;
        padding-top: 0.35rem;
        background: linear-gradient(
            180deg,
            rgba(255, 255, 255, 0) 0%,
            rgba(255, 255, 255, 0.95) 42%,
            rgba(255, 255, 255, 1) 100%
        );
    }

    /* ── Sidebar session list — flat text style ── */
    section[data-testid="stSidebar"] [data-testid="baseButton-secondary"],
    section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
        text-align: left !important;
        background: transparent !important;
        border: none !important;
        border-bottom: 1px solid rgba(150,150,150,0.12) !important;
        border-radius: 0 !important;
        padding: 0.45rem 0.3rem !important;
        color: inherit !important;
        white-space: pre-line !important;
        line-height: 1.5 !important;
        font-weight: normal !important;
        box-shadow: none !important;
        font-size: 0.88rem !important;
        width: 100% !important;
    }
    section[data-testid="stSidebar"] [data-testid="baseButton-secondary"]:hover,
    section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
        background: rgba(150,150,150,0.07) !important;
    }

    /* ── Avatar: prevent squishing ── */
    [data-testid="stChatMessageAvatarAssistant"] {
        min-width: 2.5rem !important;
        width: 2.5rem !important;
        height: 2.5rem !important;
        font-size: 1.35rem !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        overflow: visible !important;
    }

    /* ── Message action row ── */
    .msg-actions {
        display: flex;
        gap: 4px;
        margin-top: 4px;
    }

    /* ── Retry button — match copy-button iframe style ── */
    [data-testid="stChatMessage"] [data-testid="stBaseButton-secondary"] {
        background: none !important;
        border: 1px solid rgba(120,120,120,0.28) !important;
        border-radius: 5px !important;
        font-size: 11px !important;
        padding: 2px 7px !important;
        color: rgba(110,110,110,0.8) !important;
        min-height: unset !important;
        height: 28px !important;
        line-height: 1 !important;
        box-shadow: none !important;
        font-family: sans-serif !important;
    }
    [data-testid="stChatMessage"] [data-testid="stBaseButton-secondary"]:hover {
        background: rgba(120,120,120,0.1) !important;
        color: rgba(40,40,40,0.9) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session-state defaults ─────────────────────────────────────────────────────

_DEFAULTS: dict[str, Any] = {
    "stage": "setup",
    "topic": "",
    "mode": "conversational",
    "sub_mode": "coach",
    "starter": "user",
    "session_id": None,
    "position_pair": None,
    "chosen_position": None,
    "messages": [],
    "evaluation": None,
    "research": None,
    "opponent_opened": False,
    "view_session_id": None,
    "research_raw": None,
    "evaluating": False,
}

for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

_SESSIONS_PAGE_SIZE = 8


def _reset() -> None:
    for k, v in _DEFAULTS.items():
        st.session_state[k] = v


def _browser_tz() -> ZoneInfo | timezone:
    """Return the browser timezone cached in session state (set at app entry)."""
    return st.session_state.get("_browser_tz", timezone.utc)


def _to_local(dt: datetime, fmt: str) -> str:
    """Format a naive UTC datetime using the browser's local timezone."""
    if dt is None:
        return ""
    return dt.replace(tzinfo=timezone.utc).astimezone(_browser_tz()).strftime(fmt)


# ── Think-block stripper ───────────────────────────────────────────────────────


class _ThinkStripper:
    """Removes <think>…</think> blocks from streamed text chunks."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, text: str) -> str:
        output: list[str] = []
        remaining = self._buf + text
        self._buf = ""
        while remaining:
            tag = self._CLOSE if self._in_think else self._OPEN
            idx = remaining.find(tag)
            if idx == -1:
                partial = self._partial(remaining, tag)
                if partial:
                    if not self._in_think:
                        output.append(remaining[: -len(partial)])
                    self._buf = partial
                else:
                    if not self._in_think:
                        output.append(remaining)
                remaining = ""
            else:
                if not self._in_think:
                    output.append(remaining[:idx])
                self._in_think = not self._in_think
                remaining = remaining[idx + len(tag) :]
        return "".join(output)

    @staticmethod
    def _partial(text: str, tag: str) -> str:
        for n in range(min(len(tag) - 1, len(text)), 0, -1):
            if text.endswith(tag[:n]):
                return tag[:n]
        return ""


# ── Streaming helper ───────────────────────────────────────────────────────────

_STATUS_PREFIX = "__STATUS__:"
_SUM_START = "__SUM_START__"
_SUM_END = "__SUM_END__"
_SUM_CHUNK_PREFIX = "__SUM_CHUNK__:"


def _stream_gen(
    fn,
    *args,
    result_box: dict,
    skip_label: bool = True,
    placeholder=None,
    summarizer_ph=None,
    **kwargs,
) -> Generator[str, None, None]:
    """Run fn in a background thread and stream its on_chunk output.

    Strips <think> blocks and skips the first role-label chunk.
    __STATUS__: chunks update *placeholder*.
    __SUM_START__ / __SUM_CHUNK__: / __SUM_END__ chunks stream the summarizer
    output live into *summarizer_ph* without being yielded to the caller.
    """
    q: queue.Queue[str | None] = queue.Queue()
    stripper = _ThinkStripper()

    def _on_chunk(text: str) -> None:
        q.put(text)

    def _run() -> None:
        try:
            val = fn(*args, on_chunk=_on_chunk, plain_text=True, **kwargs)
            result_box["ok"] = val
        except Exception as exc:
            result_box["err"] = exc
        finally:
            q.put(None)

    threading.Thread(target=_run, daemon=True).start()

    first = True
    leading_done = False
    # Summarizer streaming state
    in_summarizer = False
    sum_text = ""
    sum_stripper = _ThinkStripper()

    while True:
        chunk = q.get()
        if chunk is None:
            break

        # ── Summarizer protocol ──────────────────────────────────────────────
        if chunk == _SUM_START:
            in_summarizer = True
            sum_text = ""
            sum_stripper = _ThinkStripper()
            if summarizer_ph is not None:
                summarizer_ph.markdown(
                    _summarizer_bubble_html(_thinking_html("Summarizing")),
                    unsafe_allow_html=True,
                )
            continue

        if chunk.startswith(_SUM_CHUNK_PREFIX):
            raw = chunk[len(_SUM_CHUNK_PREFIX):]
            cleaned_sum = sum_stripper.feed(raw)
            sum_text += cleaned_sum
            if summarizer_ph is not None and sum_text:
                summarizer_ph.markdown(
                    _summarizer_bubble_html(sum_text), unsafe_allow_html=True
                )
            continue

        if chunk == _SUM_END:
            in_summarizer = False
            # Leave content visible; st.rerun() will replace it with the db bubble
            continue

        # ── Status update ────────────────────────────────────────────────────
        if chunk.startswith(_STATUS_PREFIX):
            if placeholder is not None:
                status_text = chunk[len(_STATUS_PREFIX):]
                placeholder.markdown(
                    _thinking_html(status_text), unsafe_allow_html=True
                )
            continue

        # ── Agent response chunks ────────────────────────────────────────────
        if first and skip_label:
            first = False
            continue
        first = False
        cleaned = stripper.feed(chunk)
        if not leading_done:
            cleaned = cleaned.lstrip("\n")
            if not cleaned:
                continue
            leading_done = True
        if cleaned:
            yield cleaned


def _stream_with_indicator(
    gen: Generator[str, None, None],
    placeholder,
) -> Generator[str, None, None]:
    """Wrap a generator: clear *placeholder* on first yielded token."""
    first = True
    for chunk in gen:
        if first:
            placeholder.empty()
            first = False
        yield chunk


# ── Thinking indicator HTML ────────────────────────────────────────────────────


def _thinking_html(label: str = "Thinking") -> str:
    return (
        '<div class="thinking-indicator">'
        f"<span>{label}</span>"
        '<span class="thinking-dot">.</span>'
        '<span class="thinking-dot">.</span>'
        '<span class="thinking-dot">.</span>'
        "</div>"
    )


def _summarizer_bubble_html(text: str) -> str:
    """Inline summarizer bubble rendered into a placeholder during live streaming."""
    return (
        '<div style="display:flex;gap:0.75rem;padding:0.5rem 0;align-items:flex-start">'
        '<div style="font-size:1.35rem;min-width:2.5rem;text-align:center;line-height:2.5rem">📄</div>'
        '<div style="flex:1;min-width:0">'
        '<div style="font-weight:600;margin-bottom:4px">Summarizer</div>'
        f'<div style="opacity:0.85;font-size:0.92rem;line-height:1.55">{text}</div>'
        "</div>"
        "</div>"
    )


# ── Per-message copy button ────────────────────────────────────────────────────


def _copy_button(content: str, key: str) -> None:
    """Render a single-click JS copy-to-clipboard button via an iframe."""
    c_json = json.dumps(content).replace("</", "<\\/")
    html = (
        "<!DOCTYPE html>"
        "<html><head><style>"
        "body{margin:0;padding:0;background:transparent;}"
        "button{background:none;border:1px solid rgba(120,120,120,0.28);"
        "border-radius:5px;cursor:pointer;font-size:11px;padding:2px 7px;"
        "color:rgba(110,110,110,0.8);font-family:sans-serif;transition:all 0.15s;}"
        "button:hover{background:rgba(120,120,120,0.1);color:rgba(40,40,40,0.9);}"
        "</style></head><body>"
        f"<script>var _cpTxt={c_json};</script>"
        "<button onclick=\"(function(btn){"
        "var txt=_cpTxt;"
        "function fb(){var ta=document.createElement('textarea');"
        "ta.value=txt;ta.style.position='fixed';ta.style.left='-9999px';"
        "document.body.appendChild(ta);ta.select();"
        "document.execCommand('copy');document.body.removeChild(ta);"
        "btn.textContent='✓';setTimeout(function(){btn.textContent='📋';},1400);}"
        "if(navigator.clipboard){navigator.clipboard.writeText(txt).then(function(){"
        "btn.textContent='✓';setTimeout(function(){btn.textContent='📋';},1400);"
        "}).catch(fb);}else{fb();}"
        "})(this)\">📋</button>"
        "</body></html>"
    )
    src = "data:text/html;charset=utf-8;base64," + base64.b64encode(html.encode()).decode()
    st.iframe(src=src, height=28)


# ── Stage: setup ──────────────────────────────────────────────────────────────


def render_setup() -> None:
    st.title("Debate Coach")
    st.write("Practice your argumentation and debate skills with AI.")

    topic = st.text_input(
        "Debate Topic",
        placeholder="e.g. Universal Basic Income should be implemented",
    )

    mode = st.radio(
        "Session Mode",
        ["Conversational", "Research Report"],
        captions=[
            "Practice live debate with AI feedback",
            "Generate structured arguments for both sides",
        ],
    )

    sub_mode_val = "coach"
    starter_val = "user"
    if mode == "Conversational":
        sub_mode_choice = st.radio(
            "Practice Style",
            ["Coach", "Opponent"],
            captions=[
                "Present your argument and receive detailed feedback",
                "Debate in real-time against the AI",
            ],
        )
        sub_mode_val = sub_mode_choice.lower()

        if sub_mode_choice == "Opponent":
            starter_choice = st.radio(
                "Who opens the debate?",
                ["I will present first", "AI Opponent opens"],
            )
            starter_val = "llm" if starter_choice == "AI Opponent opens" else "user"

    if st.button("Start Session", type="primary"):
        if not topic.strip():
            st.error("Please enter a debate topic.")
            return

        st.session_state.topic = topic.strip()
        st.session_state.mode = (
            "report" if mode == "Research Report" else "conversational"
        )
        st.session_state.sub_mode = sub_mode_val
        st.session_state.starter = starter_val

        if st.session_state.mode == "report":
            sid = orchestrator.get_or_create_session(
                session_id=str(uuid.uuid4()),
                topic=st.session_state.topic,
                mode="report",
            )
            st.session_state.session_id = sid
            st.session_state.stage = "research"
        else:
            st.session_state.stage = "position_select"

        st.rerun()


# ── Stage: position_select ────────────────────────────────────────────────────


def render_position_select() -> None:
    topic = st.session_state.topic

    with st.sidebar:
        if st.button("← Back to setup", use_container_width=True):
            _reset()
            st.rerun()

    st.title("Choose Your Position")
    st.markdown(f"**Topic:** {topic}")

    if st.session_state.position_pair is None:
        with st.spinner("Generating positions…"):
            try:
                pair = generate_positions(topic)
            except Exception as exc:
                st.error(f"Failed to generate positions: {exc}")
                return
        st.session_state.position_pair = pair
        st.rerun()

    pair: PositionPair = st.session_state.position_pair

    col_for, col_against = st.columns(2, gap="large")

    with col_for:
        st.markdown(
            f'<div class="position-card for-card">'
            f'<h3 style="color:#4CAF50">FOR</h3>'
            f"<p>{pair.for_statement}</p>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button(
            "Argue FOR →", key="btn_for", type="primary", use_container_width=True
        ):
            _start_debate("for", pair)

    with col_against:
        st.markdown(
            f'<div class="position-card against-card">'
            f'<h3 style="color:#ef5350">AGAINST</h3>'
            f"<p>{pair.against_statement}</p>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button("Argue AGAINST →", key="btn_against", use_container_width=True):
            _start_debate("against", pair)


def _start_debate(chosen: str, pair: PositionPair) -> None:
    sub_mode = st.session_state.sub_mode
    topic = st.session_state.topic
    starter = st.session_state.starter

    sid = orchestrator.get_or_create_session(
        session_id=str(uuid.uuid4()),
        topic=topic,
        mode=sub_mode,
    )
    st.session_state.session_id = sid
    st.session_state.chosen_position = chosen

    position_text = pair.for_statement if chosen == "for" else pair.against_statement
    opp_text = pair.against_statement if chosen == "for" else pair.for_statement
    orchestrator.persist_position(sid, position_text)
    orchestrator.persist_opponent_position(sid, opp_text)
    orchestrator.persist_debate_meta(
        sid,
        chosen_side=chosen,
        for_statement=pair.for_statement,
        against_statement=pair.against_statement,
        starter=starter,
    )

    st.session_state.stage = "debate"
    st.rerun()


# ── Stage: debate ─────────────────────────────────────────────────────────────


def _render_debate_banner(
    topic: str,
    chosen: str,
    sub_mode: str,
    position_text: str,
    opp_text: str,
) -> None:
    """Render compact debate information in a top banner with inline positions."""
    side_label = "FOR" if chosen == "for" else "AGAINST"
    side_class = "banner-side-for" if chosen == "for" else "banner-side-against"
    mode_label = "Opponent" if sub_mode == "opponent" else "Coach"

    st.markdown(
        f'<div class="debate-banner">'
        f'<span class="banner-topic">{topic}</span>'
        f'<span class="{side_class}">{side_label}</span>'
        f'<span class="banner-mode">{mode_label} Mode</span>'
        f"</div>",
        unsafe_allow_html=True,
    )
    if sub_mode == "opponent":
        c1, c2 = st.columns(2)
        with c1:
            st.caption("**Your position**")
            st.caption(position_text)
        with c2:
            st.caption("**AI's position**")
            st.caption(opp_text)
    else:
        st.caption("**Your position**")
        st.caption(position_text)


def _render_session_sidebar_meta(
    topic: str,
    mode: str,
    chosen: str | None = None,
    user_position: str = "",
    ai_position: str = "",
) -> None:
    mode_label = (
        "Opponent"
        if mode == "opponent"
        else ("Coach" if mode == "coach" else mode.capitalize())
    )
    mode_color = (
        "#FF9800" if mode == "opponent"
        else ("#2196F3" if mode == "coach" else "#9C27B0")
    )
    with st.sidebar:
        st.markdown("### Session Detail")
        st.caption(topic)
        st.markdown(
            f'<span style="color:{mode_color};font-weight:600;font-size:0.85rem">'
            f"Mode: {mode_label}</span>",
            unsafe_allow_html=True,
        )
        if chosen in ("for", "against"):
            side_color = "#4CAF50" if chosen == "for" else "#ef5350"
            st.markdown(
                f'<span style="color:{side_color};font-weight:600;font-size:0.85rem">'
                f"Side: {chosen.upper()}</span>",
                unsafe_allow_html=True,
            )
        if user_position:
            st.markdown("**Your position:**")
            st.caption(user_position)
        if ai_position and mode == "opponent":
            st.markdown("**AI's position:**")
            st.caption(ai_position)
        st.markdown(
            "<hr style='margin:6px 0;opacity:0.15'>",
            unsafe_allow_html=True,
        )


def _render_message(msg: dict, idx: int, last_user_idx: int) -> None:
    """Render one message from history with copy / retry inside the bubble."""
    role = msg["role"]
    content = msg["content"]

    if role == "summarizer":
        with st.chat_message("assistant", avatar="📄"):
            st.markdown("**Summarizer**")
            st.write(content)
        return

    if role == "user":
        with st.chat_message("user"):
            st.write(content)
            is_last = idx == last_user_idx
            if is_last:
                col_copy, col_retry, _ = st.columns([1, 1, 8])
            else:
                col_copy, _ = st.columns([1, 9])
            with col_copy:
                _copy_button(content, key=f"cu_{idx}")
            if is_last:
                with col_retry:
                    if st.button("↩", key=f"retry_{idx}", help="Retry this message"):
                        orchestrator.rollback_last_user_turn(st.session_state.session_id)
                        st.session_state.messages = orchestrator.load_all_display_turns(
                            st.session_state.session_id
                        )
                        st.session_state["_retry_msg"] = content
                        st.rerun()
    else:
        avatar = "🤖" if role == "opponent" else "🎓"
        label = role.capitalize()
        with st.chat_message("assistant", avatar=avatar):
            st.markdown(f"**{label}**")
            st.write(content)
            _copy_button(content, key=f"ca_{idx}")


def render_debate() -> None:
    topic = st.session_state.topic
    sub_mode = st.session_state.sub_mode
    session_id = st.session_state.session_id
    pair: PositionPair = st.session_state.position_pair
    chosen = st.session_state.chosen_position

    position_text = pair.for_statement if chosen == "for" else pair.against_statement
    opp_text = pair.against_statement if chosen == "for" else pair.for_statement

    # ── Sidebar: session detail + evaluate button ──
    _render_session_sidebar_meta(
        topic, sub_mode, chosen,
        user_position=position_text,
        ai_position=opp_text,
    )
    with st.sidebar:
        if st.session_state.evaluating:
            st.button("Evaluating…", disabled=True, key="eval_sidebar")
        elif st.session_state.evaluation is None:
            st.markdown('<div id="eval-btn-marker"></div>', unsafe_allow_html=True)
            if st.button("Evaluate Session", key="eval_sidebar"):
                st.session_state.evaluating = True
                st.rerun()

    # ── Top banner ──
    _render_debate_banner(topic, chosen, sub_mode, position_text, opp_text)

    # ── If evaluating, show messages then stream evaluator response ──
    if st.session_state.evaluating:
        msgs = st.session_state.messages
        last_user_idx = next(
            (i for i in range(len(msgs) - 1, -1, -1) if msgs[i]["role"] == "user"), -1
        )
        for i, msg in enumerate(msgs):
            _render_message(msg, i, last_user_idx)

        rb_ev: dict = {}
        with st.chat_message("assistant", avatar="🎓"):
            st.markdown("**Evaluator**")
            _eval_thinking_ph = st.empty()
            _eval_thinking_ph.markdown(_thinking_html(), unsafe_allow_html=True)
            _eval_stream_ph = st.empty()

            # Stream raw LLM output — skip_label=False because handle_turn sends
            # no "Evaluator: " prefix chunk before run_evaluator, so first real
            # token must not be dropped.
            raw_chunks: list[str] = []
            for chunk in _stream_with_indicator(
                _stream_gen(
                    orchestrator.handle_turn,
                    session_id,
                    "/exit",
                    result_box=rb_ev,
                    skip_label=False,
                ),
                _eval_thinking_ph,
            ):
                raw_chunks.append(chunk)
                _eval_stream_ph.markdown("".join(raw_chunks))

            _eval_thinking_ph.empty()
            _eval_stream_ph.empty()

            if "err" in rb_ev:
                st.error(str(rb_ev["err"]))
                st.session_state.evaluating = False
                st.rerun()
                return

            turn_result = rb_ev.get("ok")
            if turn_result is not None and turn_result.evaluation is not None:
                ev = turn_result.evaluation
                _eval_scores = [
                    ("Clarity", ev.clarity),
                    ("Logical Consistency", ev.logical_consistency),
                    ("Evidence Quality", ev.evidence_quality),
                    ("Rebuttal Strength", ev.rebuttal_strength),
                ]
                _eval_cols = st.columns(4)
                for _col, (_name, _score) in zip(_eval_cols, _eval_scores):
                    _pct = _score / 5.0
                    _bar = "#4CAF50" if _pct >= 0.8 else ("#F5A623" if _pct >= 0.5 else "#888")
                    with _col:
                        st.metric(label=_name, value=f"{_score} / 5")
                        st.markdown(
                            f'<span style="color:{_bar};font-size:1.5rem">{"█" * _score}</span>'
                            f'<span style="color:#555;font-size:1.5rem">{"░" * (5 - _score)}</span>',
                            unsafe_allow_html=True,
                        )
                st.markdown("<hr style='margin:12px 0;opacity:0.15'>", unsafe_allow_html=True)
                st.write(ev.summary)

                st.session_state.evaluating = False
                st.session_state.evaluation = turn_result.evaluation
                st.session_state.stage = "evaluation"
                st.rerun()
            else:
                st.error("Evaluation returned no data. Please try again.")
                st.session_state.evaluating = False
        return

    # ── LLM opening (opponent mode, llm starts) ──
    if (
        sub_mode == "opponent"
        and st.session_state.starter == "llm"
        and not st.session_state.opponent_opened
    ):
        st.session_state.opponent_opened = True
        rb: dict = {}
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown("**Opponent**")
            _thinking_ph = st.empty()
            _thinking_ph.markdown(_thinking_html(), unsafe_allow_html=True)
            full_opening = st.write_stream(
                _stream_with_indicator(
                    _stream_gen(
                        orchestrator.generate_opponent_opening,
                        session_id,
                        result_box=rb,
                        skip_label=True,
                    ),
                    _thinking_ph,
                )
            )
            _thinking_ph.empty()
        opening_text = str(rb.get("ok") or full_opening or "").strip()
        st.session_state.messages.append({"role": "opponent", "content": opening_text})
        if "err" in rb:
            st.error(str(rb["err"]))
        st.rerun()
        return

    # ── Message history ──
    msgs = st.session_state.messages
    last_user_idx = next(
        (i for i in range(len(msgs) - 1, -1, -1) if msgs[i]["role"] == "user"), -1
    )
    for i, msg in enumerate(msgs):
        _render_message(msg, i, last_user_idx)

    # ── Handle retry or fresh input ──
    retry_input: str | None = st.session_state.get("_retry_msg")
    if retry_input:
        del st.session_state["_retry_msg"]
        user_input: str | None = retry_input
    else:
        user_input = st.chat_input("Your argument…")

    if not user_input:
        return

    if user_input.strip() in ("/exit", "/quit"):
        st.session_state.evaluating = True
        st.rerun()
        return

    # ── Display new user message ──
    # st.iframe (data-URI) doesn't corrupt Streamlit's container stack the way
    # components.html() did, so we can show the copy button here safely.
    with st.chat_message("user"):
        st.write(user_input)
        col_copy, _ = st.columns([1, 9])
        with col_copy:
            _copy_button(user_input, key="cu_live")

    # ── Stream agent response ──
    agent_role = "opponent" if sub_mode == "opponent" else "coach"
    avatar = "🤖" if sub_mode == "opponent" else "🎓"
    label = agent_role.capitalize()

    # Placeholder above the agent bubble — filled with live summarizer output
    # if compression fires during this turn (replaced by proper bubble on rerun).
    _summarizer_live_ph = st.empty()

    rb2: dict = {}
    full_response = ""
    with st.chat_message("assistant", avatar=avatar):
        st.markdown(f"**{label}**")
        _thinking_ph2 = st.empty()
        _thinking_ph2.markdown(_thinking_html(), unsafe_allow_html=True)
        try:
            full_response = st.write_stream(
                _stream_with_indicator(
                    _stream_gen(
                        orchestrator.handle_turn,
                        session_id,
                        user_input,
                        result_box=rb2,
                        skip_label=True,
                        placeholder=_thinking_ph2,
                        summarizer_ph=_summarizer_live_ph,
                    ),
                    _thinking_ph2,
                )
            )
        except ValidationError as exc:
            _thinking_ph2.empty()
            st.error(str(exc))
            st.session_state.messages = orchestrator.load_all_display_turns(session_id)
            return
        _thinking_ph2.empty()

        # Show copy button once streaming is done (rb2 is populated at this point)
        if "err" not in rb2:
            _tr = rb2.get("ok")
            _preview = (
                (_tr.opponent if sub_mode == "opponent" else _tr.coach)
                if _tr is not None
                else str(full_response or "").strip()
            )
            _copy_button(_preview, key="ca_live")

    # Clear the live summarizer placeholder — the proper db bubble renders on rerun.
    _summarizer_live_ph.empty()

    # Reload all turns from DB — picks up the new user+agent rows and any
    # summarizer turns created by compression during handle_turn, while keeping
    # archived turns visible so the full conversation is never hidden.
    st.session_state.messages = orchestrator.load_all_display_turns(session_id)

    if "err" in rb2:
        st.error(str(rb2["err"]))
        return

    turn_result = rb2.get("ok")
    if turn_result is not None and turn_result.evaluation is not None:
        st.session_state.evaluation = turn_result.evaluation
        st.session_state.stage = "evaluation"

    st.rerun()


def _run_evaluation(session_id: uuid.UUID) -> None:
    st.session_state.evaluating = False
    with st.spinner("Evaluating your session… this may take a moment."):
        try:
            result = orchestrator.handle_turn(
                session_id=session_id,
                user_input="/exit",
                on_chunk=None,
                plain_text=True,
            )
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")
            return
    if result.evaluation is not None:
        st.session_state.evaluation = result.evaluation
        st.session_state.stage = "evaluation"
        st.rerun()
    else:
        st.error("Evaluation returned no data. Please try again.")


# ── Stage: research ───────────────────────────────────────────────────────────


def render_research() -> None:
    topic = st.session_state.topic
    session_id = st.session_state.session_id

    st.title("Research Report")
    st.markdown(f"**Topic:** {topic}")

    if st.session_state.research is None:
        chunk_q: queue.Queue[str | None] = queue.Queue()
        rb: dict = {}

        def _on_chunk(text: str) -> None:
            chunk_q.put(text)

        def _run() -> None:
            try:
                positions = generate_positions(topic, on_chunk=_on_chunk)
                _on_chunk("\n\n")
                output = run_researcher(
                    topic, positions=positions, on_chunk=_on_chunk, plain_text=True
                )
                rb["ok"] = output
            except Exception as exc:
                rb["err"] = exc
            finally:
                chunk_q.put(None)

        threading.Thread(target=_run, daemon=True).start()

        def _chunk_gen():
            while True:
                item = chunk_q.get()
                if item is None:
                    return
                yield item

        with st.expander("Analyzing topic…", expanded=True):
            raw_text = st.write_stream(_chunk_gen())

        if "err" in rb:
            st.error(str(rb["err"]))
            return

        output: ResearchOutput = rb["ok"]
        orchestrator.persist_research(session_id, output)
        st.session_state.research = output
        st.session_state.research_raw = raw_text if isinstance(raw_text, str) else ""
        st.rerun()

    if st.session_state.research_raw:
        with st.expander("Raw analysis", expanded=False):
            st.write(st.session_state.research_raw)

    output: ResearchOutput = st.session_state.research
    side_colors = ["#4CAF50", "#ef5350"]
    cols = st.columns(2, gap="large")

    for idx, (side, col) in enumerate(zip(output.sides, cols)):
        color = side_colors[idx % 2]
        with col:
            st.markdown(
                f'<h3 style="color:{color}">{side.side}</h3>',
                unsafe_allow_html=True,
            )
            for i, arg in enumerate(side.arguments, 1):
                with st.expander(f"{i}. {arg.claim}", expanded=True):
                    st.write(arg.reasoning)


# ── Stage: evaluation ─────────────────────────────────────────────────────────


def render_evaluation() -> None:
    ev = st.session_state.evaluation

    st.title("Session Evaluation")

    if ev is None:
        st.error("No evaluation data available.")
        return

    scores = [
        ("Clarity", ev.clarity),
        ("Logical Consistency", ev.logical_consistency),
        ("Evidence Quality", ev.evidence_quality),
        ("Rebuttal Strength", ev.rebuttal_strength),
    ]

    cols = st.columns(4)
    for col, (name, score) in zip(cols, scores):
        pct = score / 5.0
        bar_color = "#4CAF50" if pct >= 0.8 else ("#F5A623" if pct >= 0.5 else "#888")
        with col:
            st.metric(label=name, value=f"{score} / 5")
            filled = "█" * score
            empty = "░" * (5 - score)
            st.markdown(
                f'<span style="color:{bar_color};font-size:1.5rem">{filled}</span>'
                f'<span style="color:#555;font-size:1.5rem">{empty}</span>',
                unsafe_allow_html=True,
            )

    st.markdown(
        "<hr style='margin:12px 0;opacity:0.15'>",
        unsafe_allow_html=True,
    )
    st.subheader("Summary")
    st.write(ev.summary)

    st.markdown(
        "<hr style='margin:12px 0;opacity:0.15'>",
        unsafe_allow_html=True,
    )
    if st.button("Start New Session", type="primary"):
        _reset()
        st.rerun()


# ── Stage: view_session ───────────────────────────────────────────────────────


def render_view_session() -> None:
    session_id = st.session_state.view_session_id
    if session_id is None:
        st.session_state.stage = "setup"
        st.rerun()
        return

    try:
        with SessionLocal() as db:
            sess = db.get(DBSession, session_id)
            if sess is None:
                st.error("Session not found.")
                return

            topic = sess.topic
            mode = sess.mode
            created_at = sess.created_at

            turns = (
                db.query(DBTurn)
                .filter(
                    DBTurn.session_id == session_id,
                    DBTurn.role.in_(
                        ["user", "coach", "opponent", "researcher", "summarizer"]
                    ),
                )
                .order_by(DBTurn.created_at)
                .all()
            )
            turns_data = [(t.role, t.content, t.created_at) for t in turns]

            ev = (
                db.query(DBEvaluation)
                .filter(DBEvaluation.session_id == session_id)
                .first()
            )
            eval_data = (
                {
                    "clarity": ev.clarity,
                    "logical_consistency": ev.logical_consistency,
                    "evidence_quality": ev.evidence_quality,
                    "rebuttal_strength": ev.rebuttal_strength,
                    "summary": ev.summary,
                }
                if ev
                else None
            )
    except Exception as exc:
        st.error(f"Failed to load session: {exc}")
        return

    _mode_labels = {"coach": "Coach", "opponent": "Opponent", "report": "Research"}
    _mode_colors = {"Coach": "#2196F3", "Opponent": "#FF9800", "Research": "#9C27B0"}
    mode_label = _mode_labels.get(mode, mode.capitalize())
    mode_color = _mode_colors.get(mode_label, "inherit")
    date_str = _to_local(created_at, "%B %d, %Y")

    view_meta = orchestrator.load_debate_meta(session_id)
    view_chosen = view_meta.get("chosen_side") if view_meta else None
    view_user_pos = ""
    view_ai_pos = ""
    if view_meta and view_chosen:
        if view_chosen == "for":
            view_user_pos = view_meta.get("for_statement", "")
            view_ai_pos = view_meta.get("against_statement", "")
        else:
            view_user_pos = view_meta.get("against_statement", "")
            view_ai_pos = view_meta.get("for_statement", "")

    _render_session_sidebar_meta(
        topic, mode,
        chosen=view_chosen,
        user_position=view_user_pos,
        ai_position=view_ai_pos,
    )

    side_html = ""
    if view_chosen in ("for", "against"):
        _sc = "#4CAF50" if view_chosen == "for" else "#ef5350"
        side_html = (
            f' · <span style="color:{_sc};font-weight:600">'
            f"{view_chosen.upper()}</span>"
        )

    st.title(topic)
    st.markdown(
        f'<span style="color:{mode_color};font-weight:600">{mode_label}</span>'
        f"{side_html}"
        f'<span style="opacity:0.55"> · {date_str}</span>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "<hr style='margin:12px 0;opacity:0.15'>",
        unsafe_allow_html=True,
    )

    if mode == "report":
        researcher_content = next(
            (c for r, c, _ in turns_data if r == "researcher"), None
        )
        if researcher_content:
            try:
                output = ResearchOutput.model_validate_json(researcher_content)
                side_colors = ["#4CAF50", "#ef5350"]
                cols = st.columns(2, gap="large")
                for idx, (side, col) in enumerate(zip(output.sides, cols)):
                    color = side_colors[idx % 2]
                    with col:
                        st.markdown(
                            f'<h3 style="color:{color}">{side.side}</h3>',
                            unsafe_allow_html=True,
                        )
                        for i, arg in enumerate(side.arguments, 1):
                            with st.expander(f"{i}. {arg.claim}", expanded=True):
                                st.write(arg.reasoning)
            except Exception:
                st.write(researcher_content)
        else:
            st.info("No research content found for this session.")
    else:
        for vi, (role, content, turn_ts) in enumerate(turns_data):
            ts_str = _to_local(turn_ts, "%I:%M %p") if turn_ts else ""
            if role == "summarizer":
                with st.chat_message("assistant", avatar="📄"):
                    st.markdown("**Summarizer**")
                    st.write(content)
            elif role == "user":
                with st.chat_message("user"):
                    st.write(content)
                    _cp, _ts, _ = st.columns([1, 3, 6])
                    with _cp:
                        _copy_button(content, key=f"vcu_{vi}")
                    with _ts:
                        if ts_str:
                            st.caption(ts_str)
            else:
                avatar = "🤖" if role == "opponent" else "🎓"
                with st.chat_message("assistant", avatar=avatar):
                    st.markdown(f"**{role.capitalize()}**")
                    st.write(content)
                    _cp, _ts, _ = st.columns([1, 3, 6])
                    with _cp:
                        _copy_button(content, key=f"vca_{vi}")
                    with _ts:
                        if ts_str:
                            st.caption(ts_str)

        if not turns_data:
            st.info("No conversation turns found for this session.")

        if eval_data is None and mode in ("coach", "opponent"):
            c_resume, c_eval = st.columns(2)
            with c_resume:
                if st.button(
                    "Continue Debate",
                    type="primary",
                    use_container_width=True,
                    key="view_continue",
                ):
                    if _try_resume_session(session_id):
                        st.rerun()
                    else:
                        st.error("Session metadata missing — cannot resume.")
            with c_eval:
                st.markdown('<div id="eval-btn-marker"></div>', unsafe_allow_html=True)
                if st.button(
                    "Evaluate Session", use_container_width=True, key="view_evaluate"
                ):
                    _run_evaluation(session_id)

        if eval_data:
            st.markdown(
                "<hr style='margin:12px 0;opacity:0.15'>",
                unsafe_allow_html=True,
            )
            st.subheader("Evaluation")
            scores = [
                ("Clarity", eval_data["clarity"]),
                ("Logical Consistency", eval_data["logical_consistency"]),
                ("Evidence Quality", eval_data["evidence_quality"]),
                ("Rebuttal Strength", eval_data["rebuttal_strength"]),
            ]
            cols = st.columns(4)
            for col, (name, score) in zip(cols, scores):
                pct = score / 5.0
                bar_color = (
                    "#4CAF50" if pct >= 0.8 else ("#F5A623" if pct >= 0.5 else "#888")
                )
                with col:
                    st.metric(label=name, value=f"{score} / 5")
                    filled = "█" * score
                    empty = "░" * (5 - score)
                    st.markdown(
                        f'<span style="color:{bar_color};font-size:1.5rem">{filled}</span>'
                        f'<span style="color:#555;font-size:1.5rem">{empty}</span>',
                        unsafe_allow_html=True,
                    )
            st.markdown(
                "<hr style='margin:12px 0;opacity:0.15'>",
                unsafe_allow_html=True,
            )
            st.write(eval_data["summary"])


# ── Session resumption ────────────────────────────────────────────────────────


def _try_resume_session(session_id: uuid.UUID) -> bool:
    """Restore an in-progress conversational session into st.session_state."""
    try:
        with SessionLocal() as db:
            sess = db.get(DBSession, session_id)
            if sess is None or sess.mode not in ("coach", "opponent"):
                return False
            already_evaluated = (
                db.query(DBEvaluation)
                .filter(DBEvaluation.session_id == session_id)
                .first()
            ) is not None
            if already_evaluated:
                return False
            sess_id = sess.id
            sess_topic = sess.topic
            sess_mode = sess.mode
    except Exception:
        return False

    meta = orchestrator.load_debate_meta(session_id)
    if meta is None:
        return False

    turns = orchestrator.load_all_display_turns(session_id)

    _reset()
    st.session_state.stage = "debate"
    st.session_state.session_id = sess_id
    st.session_state.topic = sess_topic
    st.session_state.sub_mode = sess_mode
    st.session_state.mode = "conversational"
    st.session_state.chosen_position = meta["chosen_side"]
    st.session_state.starter = meta.get("starter", "user")
    st.session_state.opponent_opened = True
    st.session_state.position_pair = PositionPair(
        for_statement=meta["for_statement"],
        against_statement=meta["against_statement"],
    )
    st.session_state.messages = turns
    return True


# ── Persistent sessions sidebar ───────────────────────────────────────────────


def _render_sessions_sidebar() -> None:
    if "_sessions_page" not in st.session_state:
        st.session_state["_sessions_page"] = 0

    with st.sidebar:
        st.markdown("## Debate Coach")
        if st.session_state.stage != "setup":
            if st.button("← New Session", use_container_width=True, type="primary"):
                _reset()
                st.rerun()
        st.markdown(
            "<hr style='margin:6px 0;opacity:0.15'>",
            unsafe_allow_html=True,
        )
        st.markdown("#### Recent Sessions")

        page = st.session_state["_sessions_page"]
        sessions_data: list[dict] = []
        evaluated_ids: set = set()
        resumable_ids: set = set()
        session_metas: dict = {}
        total_count = 0
        try:
            with SessionLocal() as db:
                total_count = db.query(DBSession).count()
                rows = (
                    db.query(DBSession)
                    .order_by(DBSession.created_at.desc())
                    .limit(_SESSIONS_PAGE_SIZE)
                    .offset(page * _SESSIONS_PAGE_SIZE)
                    .all()
                )
                sids = [r.id for r in rows]
                if sids:
                    evaluated_ids = {
                        ev.session_id
                        for ev in db.query(DBEvaluation)
                        .filter(DBEvaluation.session_id.in_(sids))
                        .all()
                    }
                    meta_rows = (
                        db.query(DBTurn.session_id, DBTurn.content)
                        .filter(
                            DBTurn.session_id.in_(sids),
                            DBTurn.role == "session_meta",
                        )
                        .order_by(DBTurn.created_at.desc())
                        .all()
                    )
                    seen: set = set()
                    for _mr in meta_rows:
                        resumable_ids.add(_mr.session_id)
                        if _mr.session_id not in seen:
                            seen.add(_mr.session_id)
                            try:
                                session_metas[_mr.session_id] = json.loads(_mr.content)
                            except Exception:
                                pass
                sessions_data = [
                    {
                        "id": r.id,
                        "topic": r.topic,
                        "mode": r.mode,
                        "created_at": r.created_at,
                    }
                    for r in rows
                ]
        except Exception:
            sessions_data = []

        _mode_labels = {
            "coach": "Coach",
            "opponent": "Opponent",
            "report": "Research",
        }
        _mode_colors = {
            "Coach": "#2196F3",
            "Opponent": "#FF9800",
            "Research": "#9C27B0",
        }

        if sessions_data:
            with st.container(height=340, border=False):
                for sess in sessions_data:
                    label = _mode_labels.get(sess["mode"], sess["mode"].capitalize())
                    label_color = _mode_colors.get(label, "inherit")
                    date_str = _to_local(sess["created_at"], "%b %d")
                    topic_short = (
                        sess["topic"]
                        if len(sess["topic"]) <= 36
                        else sess["topic"][:33] + "…"
                    )
                    is_active = (
                        sess["id"] not in evaluated_ids
                        and sess["id"] in resumable_ids
                        and sess["mode"] in ("coach", "opponent")
                    )
                    status_dot = (
                        "<span style='color:#4CAF50;font-size:0.65rem'>●</span> "
                        if is_active
                        else ""
                    )
                    status_suffix = " · <em>In progress</em>" if is_active else ""

                    meta = session_metas.get(sess["id"])
                    chosen_side = meta.get("chosen_side") if meta else None
                    side_html = ""
                    position_html = ""
                    if chosen_side in ("for", "against"):
                        side_color = "#4CAF50" if chosen_side == "for" else "#ef5350"
                        side_html = (
                            f" · <span style='color:{side_color};font-weight:600'>"
                            f"{chosen_side.upper()}</span>"
                        )
                        stmt_key = "for_statement" if chosen_side == "for" else "against_statement"
                        stmt = (meta or {}).get(stmt_key, "")
                        if stmt:
                            stmt_short = stmt if len(stmt) <= 72 else stmt[:69] + "…"
                            position_html = (
                                f"<div style='font-size:0.73rem;opacity:0.55;"
                                f"margin-top:1px;padding-bottom:2px;"
                                f"font-style:italic;line-height:1.35'>"
                                f"{stmt_short}</div>"
                            )

                    col_text, col_btn = st.columns([5, 1], gap="small")
                    with col_text:
                        st.markdown(
                            f"<div style='font-size:0.88rem;font-weight:500;"
                            f"line-height:1.3;padding-top:4px'>"
                            f"{status_dot}{topic_short}</div>"
                            f"<div style='font-size:0.75rem;margin-top:1px'>"
                            f"<span style='color:{label_color};font-weight:600'>{label}</span>"
                            f"{side_html}"
                            f"<span style='opacity:0.5'> · {date_str}{status_suffix}</span></div>"
                            f"{position_html}",
                            unsafe_allow_html=True,
                        )
                    with col_btn:
                        btn_icon = "↩" if is_active else "→"
                        btn_help = "Resume session" if is_active else f"View: {topic_short}"
                        if st.button(
                            btn_icon,
                            key=f"sess_{sess['id']}",
                            help=btn_help,
                            use_container_width=True,
                        ):
                            if is_active and _try_resume_session(sess["id"]):
                                pass
                            else:
                                st.session_state.view_session_id = sess["id"]
                                st.session_state.stage = "view_session"
                            st.rerun()
                    st.markdown(
                        "<hr style='margin:2px 0;opacity:0.12'>",
                        unsafe_allow_html=True,
                    )

            total_pages = max(1, (total_count + _SESSIONS_PAGE_SIZE - 1) // _SESSIONS_PAGE_SIZE)
            if total_pages > 1:
                pg_c1, pg_c2, pg_c3 = st.columns([1, 2, 1])
                with pg_c1:
                    if page > 0 and st.button("←", key="pg_prev", use_container_width=True):
                        st.session_state["_sessions_page"] = page - 1
                        st.rerun()
                with pg_c2:
                    st.markdown(
                        f"<div style='text-align:center;font-size:0.75rem;"
                        f"opacity:0.55;padding-top:6px'>{page + 1} / {total_pages}</div>",
                        unsafe_allow_html=True,
                    )
                with pg_c3:
                    if page < total_pages - 1 and st.button("→", key="pg_next", use_container_width=True):
                        st.session_state["_sessions_page"] = page + 1
                        st.rerun()
        else:
            st.caption("No sessions yet.")
        st.markdown(
            "<hr style='margin:6px 0;opacity:0.15'>",
            unsafe_allow_html=True,
        )


# ── Router ─────────────────────────────────────────────────────────────────────

_RENDERERS = {
    "setup": render_setup,
    "position_select": render_position_select,
    "debate": render_debate,
    "research": render_research,
    "evaluation": render_evaluation,
    "view_session": render_view_session,
}

_tz_raw = st_javascript("Intl.DateTimeFormat().resolvedOptions().timeZone")
if isinstance(_tz_raw, str) and _tz_raw:
    try:
        st.session_state["_browser_tz"] = ZoneInfo(_tz_raw)
    except ZoneInfoNotFoundError:
        st.session_state["_browser_tz"] = timezone.utc

_render_sessions_sidebar()
_RENDERERS.get(st.session_state.stage, render_setup)()
