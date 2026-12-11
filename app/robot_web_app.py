# global libraries
from __future__ import annotations
import threading
import numpy as np
import dash
from dash import dcc, html, Input, Output, State
from dash.exceptions import PreventUpdate
import plotly.graph_objects as go

# local libraries
import config as cfg
from graph import se2
from graph import robot_web as rw
from experiments import BASELINES, DEFAULTS
# from experiments import BASELINES

# FLOAT64 = dict(information_mantissa_bits=52, information_exponent_bits=11, information_exponent_bias=1023,
#                precision_mantissa_bits  =52, precision_exponent_bits  =11, precision_exponent_bias  =1023)
# FLOAT32 = dict(information_mantissa_bits=23, information_exponent_bits=8,  information_exponent_bias=127,
#                precision_mantissa_bits  =23, precision_exponent_bits  =8,  precision_exponent_bias  =127)
# FLOAT16 = dict(information_mantissa_bits=10, information_exponent_bits=5,  information_exponent_bias=15,
#                precision_mantissa_bits  =10, precision_exponent_bits  =5,  precision_exponent_bias  =15)

# BASELINES = {
#     "float64 (always send)":  dict(number_representation="float",   event_driven=False, **FLOAT64),
#     "float64 (event-driven)": dict(number_representation="float",   event_driven=True,  **FLOAT64),
#     "float32 (event-driven)": dict(number_representation="float",   event_driven=True,  **FLOAT32),
#     "float16 (event-driven)": dict(number_representation="float",   event_driven=True,  **FLOAT16),
#     "entropy (event-driven)": dict(number_representation="entropy", event_driven=True),
# }

############### PALETTE ####################

SURFACE   = "#fcfcfb"
PANEL     = "#f2f1ec"
INK       = "#0b0b0b"
INK_MUTED = "#52514e"
GRID      = "#dedcd6"
TRUTH     = "#9d9b93"
ROBOT_HUES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
            "#e87ba4", "#008300", "#4a3aa7", "#b4700a"]

############### SIMULATION STATE ####################

def _xy(pose):
    x, y, _ = se2.to_xytheta(pose)
    return x, y

def _ellipse(variable, sigmas=2.0, points=28):
    covariance = np.asarray(variable.variance)[:2, :2]
    try:
        values, vectors = np.linalg.eigh(covariance)
    except np.linalg.LinAlgError:
        return None
    values = np.clip(values, 1e-9, None)
    angle  = np.linspace(0, 2 * np.pi, points)
    circle = np.vstack([np.cos(angle), np.sin(angle)])
    ring   = vectors @ (np.sqrt(values)[:, None] * sigmas * circle)
    origin = np.array(_xy(variable.pose))[:, None]
    return ring + origin

class Session:
    """ Holds the live web plus the history the charts read. Rebuilt whenever settings change.

        The web is advanced on a worker thread. Dash callbacks only ever read `snapshot`, which is
        replaced wholesale after each step, so a slow step never blocks the UI and the timer
        callbacks never queue up behind the solver. """

    def __init__(self):
        self._lock     = threading.Lock()
        self._running  = threading.Event()      # set while the worker should keep stepping
        self._shutdown = False
        self.snapshot  = None
        self.history   = []
        self.max_steps = 40
        self.rebuild(cfg.num_robots, cfg.num_landmarks, 40, cfg.seed, "ours (whitened, allocated)")

        self._worker = threading.Thread(target=self._loop, name="robot-web-sim", daemon=True)
        self._worker.start()

    ### lifecycle
    def _loop(self):
        while not self._shutdown:
            if not self._running.wait(timeout=0.25):
                continue
            if not self.step():
                self._running.clear()           # trajectory finished, park until reset

    def play(self):               self._running.set()
    def pause(self):              self._running.clear()
    def is_running(self) -> bool: return self._running.is_set()

    def rebuild(self, robots, landmarks, steps, seed, baseline):
        self._running.clear()
        with self._lock:
            cfg.num_robots, cfg.num_landmarks = int(robots), int(landmarks)
            for key, value in {**DEFAULTS, **BASELINES[baseline]}.items():
                setattr(cfg, key, value)
            cfg.seed       = int(seed)
            cfg.rng        = np.random.default_rng(cfg.seed)
            self.max_steps = int(steps)
            self.web       = rw.build_robot_web(num_steps=int(steps))
            self.history   = []
            self._snapshot()

    ### stepping
    def step(self) -> bool:
        with self._lock:
            if self.web.step_index >= self.max_steps - 1:
                return False
            if not self.web.advance():
                return False
            self.web.measure()
            self.web.run()

            graph = self.web.graph
            graph.count_link_bits()
            previous = self.history[-1]["radio_bits"] if self.history else 0
            self.history.append(dict(
                step       = self.web.step_index,
                ate_t      = rw.translation_ate(graph),
                ate_r      = rw.rotation_ate(graph),
                radio_bits = graph.radio_bits_sent,
                local_bits = graph.local_bits_sent,
                total_bits = graph.radio_bits_sent + graph.local_bits_sent,
                per_step   = (graph.radio_bits_sent - previous) / max(cfg.num_robots, 1),
            ))
            self._snapshot()
            return True

    ### snapshot
    def _snapshot(self):
        """ Freeze everything the figures need into plain arrays. Called under the lock. """
        graph  = self.web.graph
        robots = sorted({v.robot_id for v in graph.variables if not v.is_landmark})

        tracks = {}
        for robot_id in robots:
            poses = sorted([v for v in graph.variables
                            if v.robot_id == robot_id and not v.is_landmark],
                            key=lambda v: v.time_index)
            head_x, head_y, heading = se2.to_xytheta(poses[-1].pose)
            tracks[robot_id] = dict(
                estimate = np.array([_xy(v.pose)    for v in poses]),
                truth    = np.array([_xy(v.gt_pose) for v in poses]),
                head     = (head_x, head_y, heading),
                ellipse  = _ellipse(self.web.latest[robot_id], sigmas=cfg.num_sigmas),
            )

        newest = max(v.time_index for v in graph.variables if not v.is_landmark)
        link_x, link_y = [], []
        for factor in graph.pairwise_factors:
            if factor.model != "range_bearing":
                continue
            a, b = factor.neighbours
            if max(a.time_index, b.time_index) < newest:
                continue
            (ax, ay), (bx, by) = _xy(a.pose), _xy(b.pose)
            link_x += [ax, bx, None]; link_y += [ay, by, None]

        landmarks = [v for v in graph.variables if v.is_landmark]

        self.snapshot = dict(
            robots     = robots,
            tracks     = tracks,
            link_x     = link_x,
            link_y     = link_y,
            landmarks  = np.array([_xy(v.gt_pose) for v in landmarks]) if landmarks else None,
            step_index = self.web.step_index,
            history    = list(self.history),
            latest     = self.history[-1] if self.history else None,
        )

session = Session()

############### FIGURES ####################

def scene_figure(snapshot, show_truth=True, show_links=True, show_uncertainty=False):
    figure = go.Figure()

    if show_links and snapshot["link_x"]:
            figure.add_trace(go.Scatter(x=snapshot["link_x"], y=snapshot["link_y"], mode="lines", name="observations",
                                        line=dict(color=INK_MUTED, width=1),
                                        opacity=0.35, hoverinfo="skip"))

    if show_uncertainty:
        xs, ys = [], []
        for robot_id in snapshot["robots"]:
            ring = snapshot["tracks"][robot_id]["ellipse"]
            if ring is None:
                continue
            xs += list(ring[0]) + [None]; ys += list(ring[1]) + [None]
        if xs:
            figure.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="2σ uncertainty",
                                        line=dict(color=INK_MUTED, width=1, dash="dot"),
                                        opacity=0.6, hoverinfo="skip"))

    for n, robot_id in enumerate(snapshot["robots"]):
        track   = snapshot["tracks"][robot_id]
        estimate = track["estimate"]
        colour   = ROBOT_HUES[n % len(ROBOT_HUES)]

        if show_truth:
            truth =  track["truth"]
            figure.add_trace(go.Scatter(
                x=truth[:, 0], y=truth[:, 1], mode="lines",
                name="ground truth" if n == 0 else None,
                showlegend=(n == 0), legendgroup="truth",
                line=dict(color=TRUTH, width=1.5, dash="dash"), hoverinfo="skip"))

        figure.add_trace(go.Scatter(
            x=estimate[:, 0], y=estimate[:, 1], mode="lines",
            name=f"robot {robot_id}", legendgroup=f"r{robot_id}",
            line=dict(color=colour, width=2.5),
            hovertemplate=f"robot {robot_id}<br>x %{{x:.1f}}<br>y %{{y:.1f}}<extra></extra>"))

        head_x, head_y, heading = track["head"]
        arrow = 22.0
        figure.add_trace(go.Scatter(
            x=[head_x, head_x + arrow * np.cos(heading)],
            y=[head_y, head_y + arrow * np.sin(heading)],
            mode="lines", showlegend=False, legendgroup=f"r{robot_id}",
            line=dict(color=colour, width=2.5), hoverinfo="skip"))
        figure.add_trace(go.Scatter(
            x=[head_x], y=[head_y], mode="markers", showlegend=False,
            legendgroup=f"r{robot_id}",
            marker=dict(color=colour, size=13, line=dict(color=SURFACE, width=2)),
            hovertemplate=f"robot {robot_id} (now)<extra></extra>"))

    points = snapshot["landmarks"]
    if points is not None:
        figure.add_trace(go.Scatter(
            x=points[:, 0], y=points[:, 1], mode="markers", name="landmarks",
            marker=dict(color=INK, size=15, symbol="triangle-up",
                        line=dict(color=SURFACE, width=1.5)),
            hovertemplate="landmark<extra></extra>"))

    figure.update_layout(
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        margin=dict(l=8, r=8, t=8, b=8), height=620,
        uirevision="scene",                       # keeps pan/zoom across updates
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=INK_MUTED, size=11),
                    orientation="h", yanchor="bottom", y=1.01, x=0),
        hoverlabel=dict(bgcolor=SURFACE, font=dict(color=INK)))
    figure.update_xaxes(gridcolor=GRID, zeroline=False, color=INK_MUTED,
                        constrain="domain")
    figure.update_yaxes(gridcolor=GRID, zeroline=False, color=INK_MUTED,
                        scaleanchor="x", scaleratio=1)
    return figure

def history_figure(snapshot):
    history = snapshot["history"]
    figure  = go.Figure()
    if history:
        steps = [h["step"] for h in history]
        figure.add_trace(go.Scatter(x=steps, y=[h["ate_t"] for h in history],
                                    mode="lines", name="ATE_t",
                                    line=dict(color=ROBOT_HUES[0], width=2.5),
                                    hovertemplate="step %{x}<br>ATE_t %{y:.2f}<extra></extra>"))
        figure.add_trace(go.Scatter(x=steps, y=[h["per_step"] / 1000 for h in history],
                                    mode="lines", name="kbits / robot / step",
                                    line=dict(color=ROBOT_HUES[3], width=2.5),
                                    yaxis="y2",
                                    hovertemplate="step %{x}<br>%{y:.1f} kbits<extra></extra>"))
    figure.update_layout(
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=210,
        margin=dict(l=8, r=8, t=28, b=8), uirevision="history",
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=INK_MUTED, size=11),
                    orientation="h", yanchor="bottom", y=1.02, x=0),
        yaxis=dict(title="ATE_t", gridcolor=GRID, color=INK_MUTED),
        yaxis2=dict(title="kbits", overlaying="y", side="right",
                    showgrid=False, color=INK_MUTED),
        xaxis=dict(title="step", gridcolor=GRID, color=INK_MUTED),
        hoverlabel=dict(bgcolor=SURFACE, font=dict(color=INK)))
    return figure

############### LAYOUT ####################

LABEL = dict(color=INK_MUTED, fontSize="12px", fontFamily="system-ui, sans-serif",
            marginBottom="4px", display="block")
CARD  = dict(backgroundColor=PANEL, borderRadius="10px", padding="12px 14px",
            marginBottom="10px")

def _metric(label, id_):
    return html.Div([
        html.Span(label, style=dict(color=INK_MUTED, fontSize="11px",
                                    fontFamily="system-ui, sans-serif")),
        html.Div("—", id=id_, style=dict(color=INK, fontSize="21px", fontWeight="600",
                                        fontFamily="system-ui, sans-serif"))],
        style=dict(flex="1 1 44%", padding="6px 0"))

def layout():
    return html.Div([
        html.Div([
            html.H2("Robot web", style=dict(color=INK, margin="0 0 2px 0",
                                            fontFamily="system-ui, sans-serif")),
            html.Div("Decentralised GBP localisation — live",
                    style=dict(color=INK_MUTED, fontSize="13px",
                                fontFamily="system-ui, sans-serif"))],
            style=dict(marginBottom="14px")),

        html.Div([
            html.Div([
                dcc.Graph(id="scene", figure=scene_figure(session.snapshot),
                        config={"displaylogo": False}),
                dcc.Graph(id="history", figure=history_figure(session.snapshot),
                        config={"displaylogo": False})],
                style=dict(flex="1 1 auto", minWidth="0")),

            html.Div([
                html.Div([
                    html.Button("▶ Play", id="play", n_clicks=0,
                                style=dict(flex="1", padding="9px", borderRadius="8px",
                                            border="none", background=INK, color=SURFACE,
                                            cursor="pointer", fontSize="13px")),
                    html.Button("Step", id="step", n_clicks=0,
                                style=dict(flex="1", padding="9px", borderRadius="8px",
                                            border=f"1px solid {GRID}", background=SURFACE,
                                            color=INK, cursor="pointer", fontSize="13px")),
                    html.Button("Reset", id="reset", n_clicks=0,
                                style=dict(flex="1", padding="9px", borderRadius="8px",
                                            border=f"1px solid {GRID}", background=SURFACE,
                                            color=INK, cursor="pointer", fontSize="13px"))],
                    style=dict(display="flex", gap="6px", marginBottom="12px")),

                html.Div([
                    html.Div([_metric("step",        "m-step"),   _metric("ATE_t",           "m-ate-t"),
                              _metric("ATE_R (deg)", "m-ate-r"),  _metric("inter-robot kb",  "m-radio"),
                              _metric("total kb",    "m-total"),  _metric("bits/robot/step", "m-per")],
                            style=dict(display="flex", flexWrap="wrap"))],
                    style=CARD),

                html.Div(id="pace", style=dict(color=INK_MUTED, fontSize="11px", fontFamily="system-ui, sans-serif")),

                html.Div([
                    html.Label("coding scheme (applies on reset)", style=LABEL),
                    dcc.Dropdown(id="baseline", value="ours",
                                options=[{"label": k, "value": k} for k in BASELINES],
                                clearable=False, style=dict(fontSize="13px")),

                    html.Div(style=dict(height="10px")),
                    html.Label("Random seed (applies on reset)", style=LABEL),
                    dcc.Input(id="seed", type="number", value=cfg.seed, step=1, debounce=True,
                                style=dict(width="100%", fontSize="13px", padding="6px", borderRadius="6px", border=f"1px solid {GRID}")),

                    html.Div(style=dict(height="10px")),
                    html.Label("robots", style=LABEL),
                    dcc.Slider(id="robots", min=2, max=16, step=1, value=cfg.num_robots,
                                marks={i: str(i) for i in range(2, 17)}),
                    html.Label("landmarks", style=LABEL),
                    dcc.Slider(id="landmarks", min=0, max=6, step=1, value=cfg.num_landmarks,
                                marks={i: str(i) for i in range(0, 7)}),
                    html.Label("communication range", style=LABEL),
                    dcc.Slider(id="comms", min=50, max=400, step=25,
                                value=cfg.communication_range,
                                marks={i: str(i) for i in range(50, 401, 50)})],
                    style=CARD),

                html.Div([
                    html.Label("show", style=LABEL),
                    dcc.Checklist(id="toggles",
                                options=[{"label": " ground truth", "value": "truth"},
                                            {"label": " observations", "value": "links"},
                                            {"label": " uncertainty",  "value": "unc"}],
                                value=["truth", "links"],
                                style=dict(color=INK_MUTED, fontSize="13px",
                                            fontFamily="system-ui, sans-serif")),

                    html.Div(style=dict(height="8px")),
                    html.Label("damping (live)", style=LABEL),
                    dcc.Slider(id="damping", min=0.0, max=0.8, step=0.1,
                                value=cfg.message_damping,
                                marks={0: "0", 0.2: "0.2", 0.4: "0.4", 0.6: "0.6", 0.8: "0.8"}),

                    html.Div(style=dict(height="8px")),
                    html.Label("message tolerance (bits)", style=LABEL),
                    dcc.Input(id="msg-tol", type="number", value=cfg.msg_tolerance, 
                              min=0.0001, step=0.0001, debounce=True,
                              style=dict(width="100%", fontSize="13px", padding="6px", borderRadius="6px", border=f"1px solid {GRID}")),

                    html.Div(style=dict(height="8px")),
                    html.Label("solver window (poses kept active)", style=LABEL),
                    dcc.Slider(id="window", min=2, max=12, step=1, value=cfg.active_window,
                                marks={i: str(i) for i in range(2, 13, 2)}),
                    html.Label("GBP iterations per step", style=LABEL),
                    dcc.Slider(id="iterations", min=1, max=8, step=1, value=cfg.gbp_iterations_per_step,
                                marks={i: str(i) for i in range(1, 9)})],
                    style=CARD)],
                style=dict(width="330px", flex="0 0 330px", marginLeft="16px"))],
            style=dict(display="flex", alignItems="flex-start")),

        dcc.Interval(id="ticker", interval=400),
    ], style=dict(background=SURFACE, minHeight="100vh", padding="20px 24px",
                fontFamily="system-ui, sans-serif"))

############### CALLBACKS ####################

def register(app):
    @app.callback(
                Output("play", "children"),
                Input("play", "n_clicks"),
                prevent_initial_call=True)
    def toggle_play(_):
        if session.is_running():
            session.pause()
            return "▶ Play"
        session.play()
        return "⏸ Pause"

    @app.callback(Output("step", "n_clicks"),
                  Input("step", "n_clicks"), prevent_initial_call=True)
    def single_step(n_clicks):
        if not session.is_running():
            session.step()
        return n_clicks

    @app.callback(Output("reset", "n_clicks"),
                  Input("reset", "n_clicks"),
                  State("baseline", "value"), State("robots", "value"),
                  State("landmarks", "value"), State("seed", "value"), prevent_initial_call=True)
    def reset(n_clicks, baseline, robots, landmarks, seed):
        seed = cfg.seed if seed is None else int(seed)
        session.rebuild(robots, landmarks, session.max_steps, seed, baseline)
        return n_clicks

    @app.callback(Output("scene", "figure"),      Output("history", "figure"),
                  Output("m-step", "children"),   Output("m-ate-t", "children"),
                  Output("m-ate-r", "children"),  Output("m-radio", "children"),
                  Output("m-total", "children"),
                  Output("m-per", "children"),    Output("pace", "children"),
                  Input("ticker", "n_intervals"), Input("toggles", "value"),
                  Input("msg-tol", "value"),      Input("damping", "value"),
                  Input("comms", "value"),        Input("window", "value"),
                  Input("iterations", "value"))
    def render(_tick, toggles, msg_tol, damping, comms, window, iterations):
        # live knobs: read by the worker on its next step, no rebuild needed
        cfg.message_damping         = float(damping)
        cfg.communication_range     = float(comms)
        cfg.active_window           = int(window)
        cfg.gbp_iterations_per_step = int(iterations)
        cfg.msg_tolerance           = float(msg_tol)

        snapshot = session.snapshot
        if snapshot is None:
            raise PreventUpdate

        latest = snapshot["latest"]
        return (scene_figure(snapshot, "truth" in toggles, "links" in toggles, "unc" in toggles),
                history_figure(snapshot),
                str(snapshot["step_index"]),
                f"           {latest['ate_t'] :.2f}"            if latest else "—",
                f"{np.rad2deg(latest['ate_r']):.2f}"            if latest else "—",
                f"           {latest['radio_bits']/1000:.1f}"   if latest else "—",
                f"           {latest['total_bits']/1000:.1f}"   if latest else "—",
                f"           {latest['per_step']:.0f}"          if latest else "—",
                "running" if session.is_running() else "paused")


def build_app():
    app        = dash.Dash(__name__, suppress_callback_exceptions=True)
    app.title  = "Robot web"
    app.layout = layout()
    register(app)
    return app

if __name__ == "__main__":
    build_app().run(debug=True, port=8051)
