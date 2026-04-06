"""
app.py — Snake RL Streamlit Dashboard
Run with: streamlit run app.py
"""

import os
import time
import sys
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# Make sure imports resolve from project root
sys.path.insert(0, os.path.dirname(__file__))

from snake_env import SnakeEnv
from agent import DQNAgent
from trainer import make_agent, make_env, run_one_episode, save_model, load_model, MODEL_PATH

# ─────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Snake RL — DQN Trainer",
    page_icon="🐍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  Inject custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark theme overrides */
.stApp {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
}

/* Hero header */
.hero-header {
    background: linear-gradient(135deg, #1a2332 0%, #0f1923 100%);
    border: 1px solid #30363d;
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 20px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
}

.hero-title {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #39d353, #58a6ff, #bc8cff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}

.hero-subtitle {
    color: #8b949e;
    font-size: 0.9rem;
    margin: 4px 0 0 0;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #161b22, #1c2128);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 18px 22px;
    text-align: center;
    transition: transform 0.2s, border-color 0.2s;
}

.metric-card:hover {
    transform: translateY(-2px);
    border-color: #58a6ff;
}

.metric-value {
    font-size: 2.2rem;
    font-weight: 700;
    color: #39d353;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1;
    margin-bottom: 4px;
}

.metric-label {
    font-size: 0.75rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* Game canvas section */
.game-section {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
}

/* Status badge */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.05em;
}

.status-running {
    background: rgba(57, 211, 83, 0.15);
    color: #39d353;
    border: 1px solid rgba(57, 211, 83, 0.3);
}

.status-idle {
    background: rgba(139, 148, 158, 0.15);
    color: #8b949e;
    border: 1px solid rgba(139, 148, 158, 0.3);
}

.status-paused {
    background: rgba(210, 153, 34, 0.15);
    color: #d29922;
    border: 1px solid rgba(210, 153, 34, 0.3);
}

/* Sidebar styling */
.sidebar-section {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 14px;
    margin-bottom: 12px;
}

/* Streamlit element tweaks */
div[data-testid="stButton"] button {
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: all 0.2s !important;
}

div[data-testid="stButton"] button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.3) !important;
}

</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  Session state initialisation
# ─────────────────────────────────────────────
def init_session():
    defaults = {
        "agent": None,
        "env": None,
        "running": False,
        "paused": False,
        "episode": 0,
        "scores": [],
        "losses": [],
        "best_score": 0,
        "last_grid": None,
        "last_score": 0,
        "last_epsilon": 1.0,
        "last_loss": 0.0,
        "grid_size": 30,
        "lr": 1e-3,
        "epsilon_decay": 0.995,
        "speed": 50,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ─────────────────────────────────────────────
#  Helper: build agent + env
# ─────────────────────────────────────────────
def ensure_agent_env():
    if st.session_state.agent is None:
        st.session_state.agent = make_agent(
            lr=st.session_state.lr,
            epsilon_decay=st.session_state.epsilon_decay,
        )
    if st.session_state.env is None:
        st.session_state.env = make_env(st.session_state.grid_size)


# ─────────────────────────────────────────────
#  Helper: render grid as SVG
# ─────────────────────────────────────────────
def render_grid_svg(grid: list, cell_px: int = 22) -> str:
    if grid is None:
        return ""
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    w = cols * cell_px
    h = rows * cell_px

    COLORS = {
        "empty": "#0d1117",
        "body":  "#1f6feb",
        "head":  "#39d353",
        "food":  "#f78166",
    }
    RADIUS = {
        "empty": 0,
        "body":  3,
        "head":  5,
        "food":  cell_px // 2,
    }

    rects = []
    # Background
    rects.append(f'<rect width="{w}" height="{h}" fill="#0d1117" rx="8"/>')

    # Grid lines
    for r in range(rows + 1):
        y = r * cell_px
        rects.append(f'<line x1="0" y1="{y}" x2="{w}" y2="{y}" stroke="#161b22" stroke-width="0.5"/>')
    for c in range(cols + 1):
        x = c * cell_px
        rects.append(f'<line x1="{x}" y1="0" x2="{x}" y2="{h}" stroke="#161b22" stroke-width="0.5"/>')

    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            x = c * cell_px
            y = r * cell_px
            color = COLORS.get(cell, COLORS["empty"])
            rx = RADIUS.get(cell, 0)
            pad = 2 if cell != "empty" else 0
            if cell == "food":
                # Circle for food
                cx = x + cell_px // 2
                cy = y + cell_px // 2
                rad = cell_px // 2 - 3
                rects.append(f'<circle cx="{cx}" cy="{cy}" r="{rad}" fill="{color}"/>')
                # Shine
                rects.append(f'<circle cx="{cx - rad//4}" cy="{cy - rad//4}" r="{max(1, rad//4)}" fill="rgba(255,255,255,0.3)"/>')
            elif cell != "empty":
                rects.append(
                    f'<rect x="{x+pad}" y="{y+pad}" width="{cell_px-2*pad}" height="{cell_px-2*pad}" '
                    f'fill="{color}" rx="{rx}"/>'
                )
                if cell == "head":
                    # Eyes
                    ex1 = x + cell_px // 3
                    ex2 = x + 2 * cell_px // 3
                    ey = y + cell_px // 3
                    rects.append(f'<circle cx="{ex1}" cy="{ey}" r="2" fill="white"/>')
                    rects.append(f'<circle cx="{ex2}" cy="{ey}" r="2" fill="white"/>')

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="border-radius:8px;">'
    svg += "".join(rects)
    svg += "</svg>"
    return svg


# ─────────────────────────────────────────────
#  Helper: Plotly charts
# ─────────────────────────────────────────────
def make_score_chart(scores: list) -> go.Figure:
    episodes = list(range(1, len(scores) + 1))
    window = 20
    rolling = []
    for i in range(len(scores)):
        start = max(0, i - window + 1)
        rolling.append(sum(scores[start:i+1]) / (i - start + 1))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=episodes, y=scores,
        mode="lines",
        name="Score",
        line=dict(color="rgba(57,211,83,0.35)", width=1),
        fill="tozeroy",
        fillcolor="rgba(57,211,83,0.05)",
    ))
    fig.add_trace(go.Scatter(
        x=episodes, y=rolling,
        mode="lines",
        name=f"MA-{window}",
        line=dict(color="#39d353", width=2.5),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#8b949e", family="Inter"),
        margin=dict(l=0, r=0, t=10, b=0),
        height=220,
        showlegend=True,
        legend=dict(
            bgcolor="rgba(22,27,34,0.8)",
            bordercolor="#30363d",
            borderwidth=1,
            font=dict(size=11),
        ),
        xaxis=dict(
            gridcolor="#21262d",
            title=dict(text="Episode", font=dict(size=11)),
            showline=False,
        ),
        yaxis=dict(
            gridcolor="#21262d",
            title=dict(text="Score", font=dict(size=11)),
            showline=False,
        ),
    )
    return fig


def make_loss_chart(losses: list) -> go.Figure:
    episodes = list(range(1, len(losses) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=episodes, y=losses,
        mode="lines",
        name="Loss",
        line=dict(color="#58a6ff", width=2),
        fill="tozeroy",
        fillcolor="rgba(88,166,255,0.07)",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#8b949e", family="Inter"),
        margin=dict(l=0, r=0, t=10, b=0),
        height=180,
        showlegend=False,
        xaxis=dict(gridcolor="#21262d", title=dict(text="Episode", font=dict(size=11)), showline=False),
        yaxis=dict(gridcolor="#21262d", title=dict(text="Loss", font=dict(size=11)), showline=False),
    )
    return fig


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 10px 0 20px;">
        <span style="font-size:2.5rem;">🐍</span>
        <h2 style="color:#e6edf3; margin:4px 0; font-size:1.1rem; font-weight:700;">Snake RL</h2>
        <p style="color:#8b949e; font-size:0.78rem; margin:0;">Deep Q-Network Trainer</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ⚙️ Hyperparameters")

    lr_val = st.select_slider(
        "Learning Rate",
        options=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
        value=1e-3,
        format_func=lambda x: f"{x:.0e}",
        disabled=st.session_state.running,
    )

    ed_val = st.select_slider(
        "Epsilon Decay",
        options=[0.98, 0.985, 0.99, 0.995, 0.999],
        value=0.995,
        disabled=st.session_state.running,
    )

    gs_val = st.select_slider(
        "Grid Size",
        options=[10, 12, 15, 20],
        value=15,
        disabled=st.session_state.running,
    )

    sp_val = st.slider(
        "Steps/frame (speed)",
        min_value=1, max_value=200, value=50,
        help="Higher = faster training, fewer renders",
    )

    st.session_state.lr = lr_val
    st.session_state.epsilon_decay = ed_val
    st.session_state.grid_size = gs_val
    st.session_state.speed = sp_val

    st.markdown("---")
    st.markdown("### 🎮 Controls")

    col_a, col_b = st.columns(2)
    with col_a:
        start_btn = st.button("▶ Start",  use_container_width=True, type="primary",
                              disabled=st.session_state.running and not st.session_state.paused)
    with col_b:
        pause_btn = st.button("⏸ Pause",  use_container_width=True,
                              disabled=not st.session_state.running or st.session_state.paused)

    resume_btn = st.button("⏩ Resume", use_container_width=True,
                           disabled=not st.session_state.paused)
    reset_btn  = st.button("🔄 Reset",  use_container_width=True)

    st.markdown("---")
    st.markdown("### 💾 Model")
    save_btn = st.button("💾 Save Model", use_container_width=True,
                         disabled=st.session_state.agent is None)
    load_btn = st.button("📂 Load Model", use_container_width=True)

    if os.path.exists(MODEL_PATH):
        mtime = os.path.getmtime(MODEL_PATH)
        st.caption(f"Last save: {time.strftime('%H:%M:%S', time.localtime(mtime))}")

    st.markdown("---")
    # Status indicator
    if st.session_state.running and not st.session_state.paused:
        st.markdown('<span class="status-badge status-running">● TRAINING</span>', unsafe_allow_html=True)
    elif st.session_state.paused:
        st.markdown('<span class="status-badge status-paused">⏸ PAUSED</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge status-idle">○ IDLE</span>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  Button logic
# ─────────────────────────────────────────────
if reset_btn:
    st.session_state.agent        = None
    st.session_state.env          = None
    st.session_state.running      = False
    st.session_state.paused       = False
    st.session_state.episode      = 0
    st.session_state.scores       = []
    st.session_state.losses       = []
    st.session_state.best_score   = 0
    st.session_state.last_grid    = None
    st.session_state.last_score   = 0
    st.session_state.last_epsilon = 1.0
    st.session_state.last_loss    = 0.0
    st.rerun()

if save_btn and st.session_state.agent:
    save_model(st.session_state.agent)
    st.sidebar.success("Model saved!")

if load_btn:
    ensure_agent_env()
    if load_model(st.session_state.agent):
        st.sidebar.success("Model loaded!")
    else:
        st.sidebar.warning("No saved model found.")

if pause_btn:
    st.session_state.paused = True

if resume_btn:
    st.session_state.paused = False
    st.session_state.running = True

if start_btn:
    ensure_agent_env()
    st.session_state.running = True
    st.session_state.paused  = False


# ─────────────────────────────────────────────
#  MAIN LAYOUT
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <span style="font-size:3rem;">🐍</span>
    <div>
        <p class="hero-title">Snake — Deep Q-Network</p>
        <p class="hero-subtitle">Reinforcement Learning · PyTorch · Double DQN · Experience Replay</p>
    </div>
</div>
""", unsafe_allow_html=True)

# Metric row
m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" id="ep-counter">{st.session_state.episode}</div>
        <div class="metric-label">Episode</div>
    </div>""", unsafe_allow_html=True)
with m2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color:#f78166">{st.session_state.last_score}</div>
        <div class="metric-label">Last Score</div>
    </div>""", unsafe_allow_html=True)
with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color:#bc8cff">{st.session_state.best_score}</div>
        <div class="metric-label">Best Score</div>
    </div>""", unsafe_allow_html=True)
with m4:
    mean = round(sum(st.session_state.scores[-100:]) / max(len(st.session_state.scores[-100:]), 1), 2)
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color:#58a6ff">{mean}</div>
        <div class="metric-label">Mean (last 100)</div>
    </div>""", unsafe_allow_html=True)
with m5:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color:#d29922; font-size:1.6rem">{st.session_state.last_epsilon:.3f}</div>
        <div class="metric-label">Epsilon ε</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Two-column layout: game | charts
left_col, right_col = st.columns([1, 1.3], gap="large")

with left_col:
    st.markdown("#### 🎮 Live Game")
    game_placeholder = st.empty()

    # Show idle state or last known grid
    if st.session_state.last_grid:
        svg = render_grid_svg(st.session_state.last_grid, cell_px=22)
        game_placeholder.markdown(svg, unsafe_allow_html=True)
    else:
        game_placeholder.markdown("""
        <div style="background:#0d1117; border:1px solid #30363d; border-radius:12px;
                    display:flex; align-items:center; justify-content:center;
                    height:340px; color:#8b949e; font-size:0.9rem; flex-direction:column; gap:8px;">
            <span style="font-size:2.5rem;">🐍</span>
            <span>Press <strong style="color:#e6edf3;">▶ Start</strong> to begin training</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### 📉 Training Loss")
    loss_chart_placeholder = st.empty()
    if st.session_state.losses:
        loss_chart_placeholder.plotly_chart(make_loss_chart(st.session_state.losses),
                                            use_container_width=True, config={"displayModeBar": False})

with right_col:
    st.markdown("#### 📈 Score History")
    score_chart_placeholder = st.empty()
    if st.session_state.scores:
        score_chart_placeholder.plotly_chart(make_score_chart(st.session_state.scores),
                                             use_container_width=True, config={"displayModeBar": False})
    else:
        score_chart_placeholder.markdown("""
        <div style="background:#0d1117; border:1px solid #30363d; border-radius:12px;
                    display:flex; align-items:center; justify-content:center;
                    height:230px; color:#8b949e; font-size:0.85rem;">
            Score history will appear here after training starts.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📋 Episode Log")
    log_placeholder = st.empty()
    if st.session_state.scores:
        df = pd.DataFrame({
            "Episode": list(range(1, len(st.session_state.scores)+1)),
            "Score":   st.session_state.scores,
            "Loss":    [round(l, 5) for l in st.session_state.losses],
        }).tail(20).sort_values("Episode", ascending=False)
        log_placeholder.dataframe(df, use_container_width=True, hide_index=True, height=260)
    else:
        log_placeholder.markdown("""
        <div style="background:#0d1117; border:1px solid #30363d; border-radius:12px;
                    display:flex; align-items:center; justify-content:center;
                    height:100px; color:#8b949e; font-size:0.85rem;">
            Episode log will appear here.
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  TRAINING LOOP  (runs when running=True)
# ─────────────────────────────────────────────
if st.session_state.running and not st.session_state.paused:
    agent = st.session_state.agent
    env   = st.session_state.env

    # Run a single episode then rerun
    ep_num = st.session_state.episode + 1
    scores = st.session_state.scores
    losses = st.session_state.losses
    best   = st.session_state.best_score
    speed  = st.session_state.speed

    step_count = 0
    gen = run_one_episode(env, agent, ep_num, best, scores, losses)

    try:
        while True:
            snapshot = next(gen)
            step_count += 1
            # Only re-render every `speed` steps to control update frequency
            if step_count % max(1, speed) == 0:
                # Update game grid
                svg = render_grid_svg(snapshot["grid"], cell_px=22)
                game_placeholder.markdown(svg, unsafe_allow_html=True)
                st.session_state.last_grid    = snapshot["grid"]
                st.session_state.last_score   = snapshot["score"]
                st.session_state.last_epsilon = snapshot["epsilon"]

    except StopIteration as e:
        result = e.value

    # Commit episode result
    st.session_state.episode     = ep_num
    st.session_state.best_score  = result.best_score
    st.session_state.last_score  = result.score
    st.session_state.last_epsilon= result.epsilon
    st.session_state.last_loss   = result.loss
    st.session_state.last_grid   = result.grid

    # Rerun to update the UI for next episode
    st.rerun()
