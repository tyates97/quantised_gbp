# global libraries
import dash_cytoscape as cyto
from dash import html, dcc

# relative libraries
import config as cfg

def page_layout(graph):
    elements = graph.to_elements()          # convert graph to dash-cytoscape elements

    # define base stylesheet for factor graph
    base_stylesheet = [
        {"selector":"node[type='unc']",     "style":{"z-index-compare":"manual", "z-index":0, "background-color":"#baebff", "shape":"ellipse", "opacity":0.25, "width":"data(width)", "height":"data(height)"}},
        {"selector":"edge",                 "style":{"z-index-compare":"manual", "z-index":1, "line-color":      "#000000", "width":"3"}}, 
        {"selector":"node[kind='pairwise']","style":{"z-index-compare":"manual", "z-index":2, "background-color":"#444444", "shape":"round-rectangle", "label":"data(id)"}},
        {"selector":"node[kind='prior']",   "style":{"z-index-compare":"manual", "z-index":3, "background-color":"#F59F9F", "shape":"round-rectangle", "label":"data(id)"}},
        {"selector":"node[type='var']",     "style":{"z-index-compare":"manual", "z-index":4, "background-color":"#70db8f", "shape":"ellipse",         "label":"data(id)"}},
        {"selector":"node[type='gt']",      "style":{"z-index-compare":"manual", "z-index":5, "background-color":"#1a7f37", "shape":"star",    "opacity": 1,   "width":"14px",        "height":"14px"}}
    ]

    # add conditional colouring if grid
    if cfg.graph_type == "grid":# and cfg.state_dim == 1:
        base_stylesheet.append({"selector":"node[type='var']", "style":{"background-color":f"mapData(val, 0, {cfg.grid_error_scale}, green, red)"}})

    return html.Div([
        # Title
        html.H2("Low-precision GBP"),
        dcc.Markdown(
            "This app visualises a **factor graph** to test distributed quantisation strategies in GBP. "
            "Define the topology with the Graph Inputs below."
        ),
        
        html.Div([
            ############# Inputs ##############
            html.Div([
                html.H4("Graph Inputs", style={"textAlign":"center","margin":"0 0 8px"}),
                
                html.Label("Graph Type"),
                dcc.Dropdown( id="graph-type", options=[{"label": "Ring", "value": "ring"},
                                                        {"label": "Grid", "value": "grid"},
                                                        {"label": "Pose Graph", "value": "pose"},], value=cfg.graph_type, clearable=False, style={"marginBottom":"6px"}),

                html.Div([
                    html.Label("Number of Variables"),
                    dcc.Input(id="num-variables",      type="number", value=cfg.num_variables),

                    html.Label("Number of Priors"),
                    dcc.Input(id="num-priors",         type="number", value=cfg.num_priors),

                    html.Label("Number of Dimensions"),
                    dcc.Input(id="state-dim",          type="number", value=cfg.state_dim),

                    html.Label("Random Seed"),
                    dcc.Input(id="random-seed",        type="number", value=cfg.seed),

                    html.Label("Loopy Graph"),
                    dcc.Checklist(id="loopy-graph",    options=[{"label":"", "value":"implement"}], value=["implement" if cfg.loopy        else ""], inputStyle={"marginRight":"6px"}),

                    html.Label("Linear Factors"),
                    dcc.Checklist(id="linear-factors", options=[{"label":"", "value":"implement"}], value=["implement" if cfg.linear_factors else ""], inputStyle={"marginRight":"6px"}),

                    html.Label("Lie Groups"),
                    dcc.Checklist(id="lie-groups",     options=[{"label":"", "value":"implement", "disabled": cfg.state_dim != 3}], value=["implement" if cfg.lie_groups and cfg.state_dim==3 else ""], inputStyle={"marginRight":"6px"}),

                ], style={"display":"grid", "gridTemplateColumns":"140px 60px", "alignItems":"center", "rowGap":"4px", "marginBottom":"6px"}
                ),

                # html.Label("Distortion Metric"),
                # dcc.Dropdown(id="distortion-metric", options=[{"label": "KL Divergence", "value": "kl_divergence"},
                #                                         {"label": "Fisher Information", "value": "fisher_information"},], value=cfg.distortion_metric, clearable=False, style={"marginBottom":"6px"}),
            
            ], style={"flex": "0 0 160px", "minWidth":"140px", "margin":"0 12px"}),

            ######### Strategies ###########
            html.Div([
                html.H4("Encoding Strategies",     style={"textAlign":"center","margin":"0 0 8px"}),
                html.Label("Number representation"),
                dcc.Dropdown( id="number-representation", options=[{"label": "Float", "value": "float"},
                                                                   {"label": "Entropy", "value": "entropy"},
                                                                   {"label": "Fang-Li", "value": "fang-li"},
                                                                   {"label": "Fang-Li (whitened)", "value": "fang-li-whitened"},
                                                                   {"label": "Fang-Li (whitened, allocated)", "value": "fang-li-allocated"},], value=cfg.number_representation, clearable=False, style={"marginBottom":"6px"}),
                
                html.Div(id="prediction-distribution-container", children=[
                    html.Label("Prediction Distribution"),
                    dcc.Dropdown( id="prediction-distribution", options=[{"label": "Gaussian",  "value": "gaussian"},
                                                                         {"label": "Laplacian", "value": "laplacian"},
                                                                         {"label": "Cauchy",    "value": "cauchy"},], value=cfg.prediction_distribution, clearable=False),
                ], style={"display":"block" if cfg.number_representation == "entropy" else "none", "marginBottom":"6px"}),

                html.Div(id="bit-allocation-container", children=[
                    html.Label("Bit Allocation Strategy"),
                    dcc.Dropdown( id="bit-allocation", options=[{"label": "Exhaustive", "value": "exhaustive"},
                                                                {"label": "Scalar Search", "value": "scalar_search"},
                                                                {"label": "Water Filling", "value": "water_filling"},
                                                                {"label": "Greedy",     "value": "greedy"},
                                                                ], value=cfg.bit_allocation_strategy, clearable=False),
                ], style={"display":"block" if cfg.number_representation == "entropy" else "none", "marginBottom":"6px"}),
                
                html.Div(id = "event-driven-container", children=[
                    html.Label("Event-driven"),
                    dcc.Checklist(id="event-driven",options=[{"label":"", "value":"implement"}], value=["implement" if cfg.event_driven else ""], inputStyle={"marginRight":"6px"}),
                ], style={"display":"flex" if cfg.number_representation == "float" else "none", "marginTop":"6px"}
                ),
                
                html.Div(id="bit-budget-container", children=[
                    html.Label("η budget:"),
                    dcc.Input(id="information-bit-budget", type="number", value=cfg.information_bit_budget, min=1, max=64, step=1),
                    html.Span("bits"),
                    html.Label("Λ budget:"),
                    dcc.Input(id="precision-bit-budget",   type="number", value=cfg.precision_bit_budget,   min=1, max=64, step=1),
                    html.Span("bits"),
                ], style={"display":"grid", "gridTemplateColumns":"80px 60px 40px", "alignItems":"center", "rowGap":"4px", "columnGap":"3px" if cfg.number_representation == "float" else "none"}),

                html.Div(id="eta-encoding",    children = f"μ encoding: s1e{cfg.information_exponent_bits}m{cfg.information_mantissa_bits}", style={"display":"block" if cfg.number_representation == "float" else "none", "marginTop":"4px"}),
                html.Div(id="lambda-encoding", children = f"Λ encoding: s1e{cfg.precision_exponent_bits}m{cfg.precision_mantissa_bits}",     style={"display":"block" if cfg.number_representation == "float" else "none", "marginTop":"2px"}),

            ], style={"flex": "0 0 160px", "minWidth":"140px", "margin":"0px 20px"}),

            ############## Buttons ##############
            html.Div([
                html.H4("Buttons", style={"textAlign":"center","margin":"0 0 8px"}),
                html.Button("Build new graph", id="build-new-graph", n_clicks=0, style={"display":"block","margin":"10px auto 0"}),
                html.Div([
                    html.Button("Step GBP",    id="step-gbp",        n_clicks=0, style={"display":"inline-block","margin":"10px 5px 0"}),
                    html.Button("Stop",        id="stop-gbp",        n_clicks=0, style={"display":"inline-block","margin":"10px 5px 0"}),
                ], style={}),
                html.Button("Run GBP to convergence", id="run-gbp", n_clicks=0, style={"display":"block","margin":"10px auto 0"}),
            
                html.Div(id="threshold-container", children=[
                    html.Label("msg Δ tolerance:"),
                    dcc.Input(id="msg-tolerance",        type="number", value=cfg.msg_tolerance, step=0.000001, style={"width":"100%"}),
                    html.Span("bits"),
                ], style={"display":"grid", "gridTemplateColumns":"80px 40px 20px", "alignItems":"center", "columnGap":"10px", "rowGap":"4px"}),

            ], style={"flex": "0 0 10px", "minWidth":"140px"}),

            ############## Metrics ##############
            html.Div([
                # Title 
                html.H4("Metrics", style={"textAlign":"center","margin":"0 0 8px"}),
                html.Div([
                    html.Div(id="iteration-counter", children = f"Iteration: {graph.iterations_run + 0}"),  # A visible text box that shows progress.  
                ], style={"display":"flex", "justifyContent":"space-between", "marginBottom":"8px"}),

                # Backend
                dcc.Store(id="gbp-store"),                                                                  # Hidden box  to hold run state (running, done, total) in a JSON
                dcc.Interval(id="gbp-interval", interval=cfg.time_per_iteration, disabled=True),            # A timer that ticks every 500ms. When disabled=False, it emits n_intervals = 1,2,3
                
                # Table
                html.Table([
                    html.Thead(html.Tr([html.Th(""),       html.Th("Ours", style={"padding": "0 12px"}),                                html.Th("Standard GBP")])),
                    html.Tbody([
                        html.Tr([html.Td("Messages sent"), html.Td(html.Span(id="message-counter", children=f"{graph.messages_sent}")), html.Td(html.Span(id="standard-message-counter", children=f"{graph.standard_messages_sent}"))]),
                        html.Tr([html.Td("Bits sent"),     html.Td(html.Span(id="bits-counter",    children=f"{graph.bits_sent}")),     html.Td(html.Span(id="standard-bits-counter",    children=f"{graph.standard_bits_sent}"))]),
                        html.Tr([html.Td("Factor energy"), html.Td(html.Span(id="energy-counter",  children=f"{graph.energy:.1f}")),    html.Td(html.Span(id="standard-energy-counter",  children=f"{graph.standard_energy:.1f}")), html.Td(html.Span(id="gt-energy-counter",  children=f"{graph.gt_energy:.1f} (GT)"))]),
                    ])
                ], style={"borderCollapse":"collapse", "textAlign":"center", "fontFamily":"inherit"}),
            ], style={"flex": "0 0 260px", "minWidth":"220px", "margin":"0 12px", "padding":"8px", "backgroundColor":"#ffffff", "borderRadius":"6px", "boxShadow":"0 1px 2px rgba(0,0,0,0.08)"}),
            
            ############## Visualisation ###############
            html.Div([
                html.H4("Visualisation", style={"textAlign":"center","margin":"0 0 8px"}),
                dcc.Checklist(id="show-gt",     options=[{"label":" Show ground truth",     "value":"show"}], value=["show" if cfg.show_gt     else ""], inputStyle={"marginRight":"6px"},style={"marginTop":"6px"}),
                dcc.Checklist(id="show-unc",    options=[{"label":" Show uncertainties",    "value":"show"}], value=["show" if cfg.show_unc    else ""], inputStyle={"marginRight":"6px"},style={"marginTop":"6px"}),
                dcc.Checklist(id="show-pw",     options=[{"label":" Show pairwise factors", "value":"show"}], value=["show" if cfg.show_pw     else ""], inputStyle={"marginRight":"6px"},style={"marginTop":"6px"}),
                dcc.Checklist(id="show-prior",  options=[{"label":" Show prior factors",    "value":"show"}], value=["show" if cfg.show_priors else ""], inputStyle={"marginRight":"6px"},style={"marginTop":"6px"}),
                dcc.Checklist(id="show-labels", options=[{"label":" Show labels",           "value":"show"}], value=["show" if cfg.show_labels else ""], inputStyle={"marginRight":"6px"},style={"marginTop":"6px"}),
            ], style={"flex": "0 0 160px", "minWidth":"180px", "margin":"0 12px"}),
            
            ], style={"display":"flex", "justifyContent":"center", "gap":"24px", "alignItems":"flex-start", "flexWrap":"wrap", "backgroundColor":"#e8f4ff", "padding": "16px", "borderRadius": "12px", "boxShadow":"0 1px 3px rgba(0,0,0,.12)", "position":"sticky","top":"0","zIndex":1000, "backdropFilter":"blur(6px)"}),

        # Draw Factor Graph
        html.Div([
            cyto.Cytoscape(
                id="graph",
                elements=elements,
                layout={"name":"preset"},  # 'preset' layout uses node positions defined in elements
                style={"width":"100%","height":"800px"},
                stylesheet=base_stylesheet
            ),
        ], style = {"boxSizing":   "border-box", "width":"100%"}
        ),

        # Node info + Plots (side-by-side under the graph)
        html.Div([
            html.Div("Click a node, factor or edge to see details.",
                id = "element-info",
                style={"whiteSpace":"pre", "fontFamily":"monospace", "backgroundColor":"#e8f4ff", "padding":"12px", "borderRadius":"10px", "border":"1px solid #d6e9ff", "flex":"1 1 auto", "minWidth":"0"}
            ),
            # Uncomment to see plots

        ], style={"display":"flex", "flexDirection":"row", "gap":"12px", "marginTop":"12px", "alignItems":"flex-start"}),

        html.Div([
                html.H4("Plots", style={"textAlign":"center","margin":"0 0 8px"}),
                html.Div(id="variable-prediction-container", children="Select an edge to see predictive plots", style={"textAlign":"center","color":"#888888", "fontStyle":"italic"}),
                html.Div(id="factor-prediction-container",   children="",                   style={"textAlign":"center","color":"#888888", "fontStyle":"italic"}),
            ], style={"backgroundColor":"#e3e3e3", "padding": "16px", "borderRadius": "12px", "boxShadow":"0 1px 3px rgba(0,0,0,.12)", "flex": "0 0 760px", "minWidth": "760px", "maxWidth": "760px", "overflowY": "auto", "margin": "12px auto 0"}
        ),
    ])
