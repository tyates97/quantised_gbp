# global libraries
import json
# import graph
import dash
import plotly.graph_objects as go
import numpy                as np
from   dash             import Input, Output, State, html, dcc
from   dash.exceptions  import PreventUpdate

# local libraries
import graph.se2               as se2
import graph.methods           as gm
import config                  as cfg
import quantisation.triangular as t
from   quantisation                import message_packing as mp
from   quantisation.bit_allocation import calculate_float_bit_allocations
# from quantisation.event_driven_messaging import get_kl_divergence_scalar

_MAX_BITS_PER_MESSAGE = cfg.information_bit_budget + cfg.precision_bit_budget    # eta (≤32 bits) + lambda (≤32 bits) at 64-bit float

############################## HELPERS ###############################

def _edge_highlight_rules(updated_edges):
    """Per-edge stylesheet rules. Interpolates black/width-3 (0 bits) → blue/width-6 (64 bits)."""
    stops = [
        (0.0,  (0,   0,   0)),      # black
        (1.0,  (139, 62,  49)),      # brown?
        (16.0, (255, 0,   0)),      # red
        (32.0, (255, 165, 0)),      # orange
        (_MAX_BITS_PER_MESSAGE, (255, 255, 0)),  # yellow
    ]

    def _interpolate_colour(bits):
        bits = min(max(bits, 0.0), _MAX_BITS_PER_MESSAGE)

        for (x0, c0), (x1, c1) in zip(stops, stops[1:]):
            if bits <= x1:
                if x1 == x0:
                    return f"rgb({c1[0]},{c1[1]},{c1[2]})"
                t = (bits - x0) / (x1 - x0)
                r = round(c0[0] + t * (c1[0] - c0[0]))
                g = round(c0[1] + t * (c1[1] - c0[1]))
                b = round(c0[2] + t * (c1[2] - c0[2]))
                return f"rgb({r},{g},{b})"

        return "rgb(255,255,0)"
    
    rules = []
    for edge_id, bits in updated_edges:
        colour = _interpolate_colour(bits)
        t      = min(max(bits / _MAX_BITS_PER_MESSAGE, 0.0), 1.0)
        width  = 3 + 3 * t                 # 3 → 6
        rules.append({
            "selector": f"edge[id='{edge_id}']", 
            "style": {"line-color": colour, "width": str(width)}})
    return rules

def _vector_block(bitstrings: list[str]) -> str:
    """ Lay out per-dimension cell strings as a column vector. """
    bitstrings = [b if b else "·" for b in bitstrings]                # replace empties with a dot
    width = max(len(c) for c in bitstrings)                           # find the widest string
    return "\n".join(f"[ {c.rjust(width)} ]" for c in bitstrings)     # pad each string to the same width and join with newlines

def _matrix_block(matrix: list[list[str]]) -> str:
    """ Lay out a list of row-lists of cell strins as a dims x dims grid. """
    matrix = [[cell if cell else "·" for cell in row] for row in matrix]  # replace empties with a dot
    width = max(len(cell) for row in matrix for cell in row)            # find the widest string
    return "\n".join("[ " + " ".join(cell.rjust(width) for cell in row) + " ]" for row in matrix)

def _tril_grid(flat_values, dims: int, blank: str = "·") -> list[list[str]]:
    """ Convert a flat list of values into a dims x dims lower-triangular grid. """
    grid = [[blank]*dims for _ in range(dims)]
    for value, (row, col) in zip(flat_values, t.tril_indices(dims)):
        grid[row][col] = value
    return grid

def _describe_edge(e) -> str:
    """ Render both directions of an edge's latest message as vectors/matrices of bits,
        alongside the decoded values they represent. """
    dims = cfg.state_dim

    def block(mu_values, mu_bits, lam_values, lam_bits, var_bits_sent, target_label):
        mu_values_str  = _vector_block([f"{v: .4f}" for v in mu_values])
        mu_bits_str    = _vector_block(mu_bits)
        lam_values_str = _matrix_block([[f"{v: .4f}" for v in row] for row in lam_values])
        lam_bits_str   = _matrix_block(_tril_grid(lam_bits, dims))
        return(
            f" -> {target_label}:\n"
            f"    μ (values): \n{mu_values_str}  \n  \n"
            f"    μ (bits):   \n{mu_bits_str}    \n  \n"
            f"    Λ (values): \n{lam_values_str} \n  \n"
            f"    Λ (bits):   \n{lam_bits_str}   \n  \n"
            f"    message size: {var_bits_sent} bits \n"
        )

    to_var_bits_sent    = mp.count_bits(e.new_mu_bits_to_var)    + mp.count_bits(e.new_lambda_bits_to_var)
    to_factor_bits_sent = mp.count_bits(e.new_mu_bits_to_factor) + mp.count_bits(e.new_lambda_bits_to_factor)

    return(
        f"Edge {e.id}\n" + "=" * 40 + "\n\n"
        + block(e.old_mu_to_var,    e.new_mu_bits_to_var,    e.old_lambda_to_var,    e.new_lambda_bits_to_var,    to_var_bits_sent,    f"Variable {e.var_neighbour.id}")
        + "-" * 40 + "\n"
        + block(e.old_mu_to_factor, e.new_mu_bits_to_factor, e.old_lambda_to_factor, e.new_lambda_bits_to_factor, to_factor_bits_sent, f"Factor {e.factor_neighbour.id}")
    )

def _describe_belief(mean, variance, information, precision) -> str:
    """ Render belief as vectors and matrices. """
    mean_str        = _vector_block([f"{v: .4f}" for v in mean])
    information_str = _vector_block([f"{v: .4f}" for v in information])
    variance_str    = _matrix_block([[f"{v: .4f}" for v in row] for row in variance])
    precision_str   = _matrix_block([[f"{v: .4f}" for v in row] for row in precision])

    return(
        f" mean:        \n{mean_str}       \n \n"
        f" variance:    \n{variance_str}   \n \n"
        f" information: \n{information_str}\n \n"
        f" precision:   \n{precision_str}  \n \n"
    )

def _describe_pose(pose) -> str:
    """ Render an SE(2) base pose. In SE(2), the belief mean is a tangent-space offset from this. """
    x, y, theta = se2.to_xytheta(pose)
    return f" pose (x, y, θ): \n [{x: .4f}, {y: .4f}, {np.rad2deg(theta): .2f}°] \n  \n"


############################## CALLBACKS ###############################

def register_callbacks(app, graph):


    @app.callback(
        Output("lie-groups", "options"),
        Output("lie-groups", "value"),
        Input( "state-dim",  "value"),
        prevent_initial_call=True
    )
    def toggle_lie_groups(state_dim):
        enabled = (state_dim == 3)
        options = [{"label": "", "value": "implement", "disabled": not enabled}]
        # value   = ["implement"] if (enabled and "implement" in (current_value or [])) else []
        return options, []


    ''' Update app '''
    # callback: read all pattern-matched inputs and rebuild graph
    @app.callback(
        Output("graph",                    "elements"),
        Output("graph",                    "stylesheet", allow_duplicate=True),
        Output("iteration-counter",        "children",   allow_duplicate=True),
        Output("message-counter",          "children",   allow_duplicate=True),
        Output("bits-counter",             "children",   allow_duplicate=True),
        Output("energy-counter",           "children"),       # returns the initial energy in the graph
        Output("gt-energy-counter",        "children"),       # returns the ground truth energy in the graph
        Output("standard-message-counter", "children"),
        Output("standard-bits-counter",    "children"),
        Output("gbp-interval",             "disabled",   allow_duplicate=True),
        Output("gbp-store",                "data",       allow_duplicate=True),
        Input ("build-new-graph",          "n_clicks"),      
        State ("num-variables",            "value"),
        State ("num-priors",               "value"),
        State ("random-seed",              "value"),
        State ("graph",                    "stylesheet"),
        State ("state-dim",                "value"),
        State ("loopy-graph",              "value"),
        State ("graph-type",               "value"),
        State ("linear-factors",           "value"),
        State ("lie-groups",               "value"),
        prevent_initial_call=True,
    )
    # note ids are a list of dicts with "index" and "type" keys
    def build_new_graph(_click, num_variables, num_priors, random_seed, current_stylesheet, state_dim, loopy_graph, graph_type, linear_factors, lie_groups):
        nonlocal graph
        cfg.seed           = random_seed                              # deterministic rebuild
        cfg.rng            = np.random.default_rng(seed=cfg.seed)     # update RNG with new seed
        cfg.state_dim      = state_dim
        cfg.graph_type     = graph_type
        cfg.loopy          = bool("implement" in loopy_graph)
        cfg.linear_factors = bool("implement" in linear_factors)
        cfg.lie_groups     = bool("implement" in lie_groups) if cfg.state_dim== 3 else False

        if graph_type == "pose":
            graph         = gm.build_pose_graph(num_variables, num_priors)
        else:
            adj           = gm.build_circular_adjacency(num_variables) if graph_type == "ring" else gm.build_grid_adjacency(num_variables)
            prior_mask    = gm.build_prior_mask(num_variables, num_priors)
            graph         = gm.get_graph_from_adj(adj, prior_mask)
        
        # bookkeeping
        graph.calculate_energy()
        graph.compute_ground_truth()
        graph.messages_sent          = 0
        graph.bits_sent              = 0
        graph.iterations_run         = 0
        graph.standard_messages_sent = 0
        graph.standard_bits_sent     = 0


        # update number representation based on new graph stats
        if cfg.number_representation == "float":
            # temporarily disable event-driven messaging while we update number representation
            saved_event_driven = cfg.event_driven
            cfg.event_driven = False
            
            graph.calculate_value_bounds()
            cfg.information_exponent_bits, cfg.information_exponent_bias, cfg.information_mantissa_bits = calculate_float_bit_allocations(cfg.min_information_val, cfg.max_information_val, cfg.information_bit_budget)
            cfg.precision_exponent_bits,   cfg.precision_exponent_bias,   cfg.precision_mantissa_bits   = calculate_float_bit_allocations(cfg.min_precision_val,   cfg.max_precision_val,   cfg.precision_bit_budget)
            cfg.event_driven = saved_event_driven

        iteration_text         = "Iteration: 0"
        energy_text            = f"{graph.energy:.1f}"
        gt_energy_text         = f"{graph.gt_energy:.1f}"
        messages_text          = f"{graph.messages_sent}"
        bits_text              = f"{graph.bits_sent}"
        standard_messages_text = f"{graph.standard_messages_sent}"
        standard_bits_text     = f"{graph.standard_bits_sent}"

        # remove existing rules
        base = []
        for rule in current_stylesheet:
            if "selector" in rule and rule["selector"].startswith("edge") and "line-color" in rule["style"]:
                continue    # remove existing edge highlight rules
            if "selector" in rule and rule["selector"]=="node[type='var']" and "background-colour" in rule["style"]:
                continue    # remove existing variable node colour rules
            base.append(rule)
        
        # add the variable color for current topology
        if cfg.graph_type == "grid": #and cfg.state_dim == 1:
            base.append({
                "selector": "node[type='var']",
                "style": {"background-color": f"mapData(val, 0, {cfg.grid_error_scale}, green, red)"}
            })
        else:
            base.append({
                "selector": "node[type='var']",
                "style": {"background-color": "#70db8f"}
            })

        # ensure black is default edge colour
        base.append({"selector": "edge", "style": {"line-color":"#000000"}})
        stopped_store = {"running": False, "done": 0, "total": 0, "start": 0, "updated_edges": []}
        return graph.to_elements(), base, iteration_text, messages_text, bits_text, energy_text, gt_energy_text, standard_messages_text, standard_bits_text, True, stopped_store
    

    # callback: read all pattern-matched inputs and rebuild graph
    @app.callback(
        Output("gbp-store",         "data"),           # reset/run state
        Output("gbp-interval",      "disabled"),       # start/stop ticking
        Input ("step-gbp",          "n_clicks"),
        Input ("run-gbp",           "n_clicks"),
        Input ("stop-gbp",          "n_clicks"),
        State ("gbp-store",         "data"),
        prevent_initial_call=True,
    )
    # note ids are a list of dicts with "index" and "type" keys
    def start_stop_gbp_timer(_step_click, _run_click, _stop_click, store_data):
        ctx = dash.callback_context
        trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]
        
        if trigger_id == "step-gbp": 
            store = {"running": True, "done": 0, "total": 1, "start": graph.iterations_run, "updated_edges": []}
            return store, False # enable timer

        if trigger_id == "run-gbp":
            store = {"running": True, "done": 0, "total": 999999, "start": graph.iterations_run, "updated_edges": []}
            return store, False # enable timer
        
        elif trigger_id == "stop-gbp":
            store = dict(store_data or {})
            store["running"] = False
            return store, True # disable timer



    ''' Iterate GBP by one step '''
    @app.callback(
        Output("graph",                    "stylesheet", allow_duplicate=True),
        Output("graph",                    "elements",   allow_duplicate=True),
        Output("gbp-store",                "data",       allow_duplicate=True),
        Output("gbp-interval",             "disabled",   allow_duplicate=True),
        Output("iteration-counter",        "children",   allow_duplicate=True),
        Output("energy-counter",           "children",   allow_duplicate=True),
        Output("message-counter",          "children",   allow_duplicate=True),
        Output("bits-counter",             "children",   allow_duplicate=True),
        Output("standard-message-counter", "children",   allow_duplicate=True),
        Output("standard-bits-counter",    "children",   allow_duplicate=True),
        Output("eta-encoding",             "children",   allow_duplicate=True),
        Output("lambda-encoding",          "children",   allow_duplicate=True),
        Input ("gbp-interval",             "n_intervals"),
        State ("gbp-store",                "data"),
        State ("graph",                    "stylesheet"),
        prevent_initial_call=True,
    )
    def step_gbp(_, data, current_stylesheet):
        if not data or not data.get("running"):
            raise PreventUpdate

        start_iteration      = int(data.get("start", graph.iterations_run))
        target_iterations    = max(int(data.get("total") or 0), 0)
        completed_iterations = max(graph.iterations_run - start_iteration, 0)

        if completed_iterations >= target_iterations or graph.converged:
            data["done"] = completed_iterations
            data["running"] = False
            finished = True
        else:
            # run one GBP iteration & save whether it ran
            ran = graph.run_gbp(1)
            if not ran:
                raise PreventUpdate

            completed_iterations = max(graph.iterations_run - start_iteration, 0)
            data["done"] = completed_iterations
            finished = completed_iterations >= target_iterations or graph.converged
            data["running"] = not finished
        
        updated_edges = []
        for edge in graph.edges:
            if edge.updated_in_last_iteration:
                bits =  mp.count_bits(edge.new_mu_bits_to_var)
                bits += mp.count_bits(edge.new_lambda_bits_to_var)
                updated_edges.append([edge.id, bits])
        data["updated_edges"] = updated_edges

        # filter out any per-edge colour rules we've already added
        base = []
        for rule in current_stylesheet:
            if "selector" in rule and rule["selector"].startswith("edge") and "line-color" in rule["style"]:
                continue    # remove existing edge highlight rules
            base.append(rule)

        # ensure black is default
        base.append({"selector": "edge", "style": {"line-color":"#000000", "width":"3"}})

        base += _edge_highlight_rules(updated_edges)


        # update displays — run_gbp manages iterations_run itself now, so just read it
        counter_text         = f"Iteration:     {graph.iterations_run}"
        energy_text          = f"{graph.energy:.1f}"
        messages_text        = f"{graph.messages_sent}"
        bits_text            = f"{graph.bits_sent}"
        standard_msgs_text   = f"{graph.standard_messages_sent}"
        standard_bits_text   = f"{graph.standard_bits_sent}"
        eta_encoding_text    = f"μ encoding: s1e{cfg.information_exponent_bits}m{cfg.information_mantissa_bits}"
        lambda_encoding_text = f"Λ encoding: s1e{cfg.precision_exponent_bits}m{cfg.precision_mantissa_bits}"
        return base, graph.to_elements(), data, finished, counter_text, energy_text, messages_text, bits_text, standard_msgs_text, standard_bits_text, eta_encoding_text, lambda_encoding_text


    @app.callback(
        Output("graph", "stylesheet", allow_duplicate=True),
        Input("graph", "tapEdgeData"),
        State("gbp-store", "data"),
        State("graph", "stylesheet"),
        prevent_initial_call=True
    )
    def highlight_updated_edges(tapped_edge, store_data, current_stylesheet):
        if store_data is None:
            store_data = {}

        store_data["selected_edge_id"] = tapped_edge.get("id") if tapped_edge else None

        # filter out any per-edge colour rules we've already added
        base = []
        for rule in current_stylesheet:
            if "selector" in rule and rule["selector"].startswith("edge") and "line-color" in rule["style"]:
                continue    # remove existing edge highlight rules
            base.append(rule)

        # ensure black is default
        base.append({"selector": "edge", "style": {"line-color":"#000000", "width":"3"}})

        updated_edges = store_data.get("updated_edges",[])
        base += _edge_highlight_rules(updated_edges)

        if tapped_edge:
            edge_id = tapped_edge.get("id")
            base.append({"selector": f"edge[id='{edge_id}']", "style": {"line-color":"#ffd400", "width":"6"}})   # highlight tapped edge in blue

        return base

    ''' Update the Bit Reduction Strategy UI when number representation is toggled '''
    @app.callback(
        Output("bit-budget-container",    "style"),
        Output("event-driven-container",  "style"),
        Output("eta-encoding",            "style"),
        Output("lambda-encoding",         "style"),
        Output("prediction-distribution-container", "style"),
        Output("bit-allocation-container", "style"),
        Input("number-representation",    "value"),
        State("information-bit-budget",   "value"),
        State("precision-bit-budget",     "value"),
    )
    def toggle_representation_ui(number_representation, information_bit_budget, precision_bit_budget):
        if number_representation == "float":
            cfg.information_bit_budget = information_bit_budget
            cfg.precision_bit_budget   = precision_bit_budget
            return {"display":"grid", "gridTemplateColumns":"70px 60px 40px", "alignItems":"center", "rowGap":"4px", "columnGap":"3px"},{"display":"flex", "marginTop":"6px"},{"display":"block", "marginTop":"4px"}, {"display":"block", "marginTop":"2px"},  {"display":"none"}, {"display":"none"}
        elif number_representation == "entropy":
            cfg.information_bit_budget = 32
            cfg.precision_bit_budget   = 32
            return {"display":"none"}, {"display":"none"}, {"display":"none"}, {"display":"none"}, {"marginBottom":"6px", "display":"block"}, {"display":"block", "marginBottom":"6px"}
        else:   # fang-li variants
            return {"display":"none"}, {"display":"none"}, {"display":"none"}, {"display":"none"}, {"display":"none"}, {"display":"none"}



    ''' Respond to configuration toggles '''
    @app.callback(
        Output("eta-encoding",           "children"),
        Output("lambda-encoding",        "children"),
        Input("event-driven",            "value"),
        Input("number-representation",   "value"),
        Input("information-bit-budget",  "value"),
        Input("precision-bit-budget",    "value"),
        Input("msg-tolerance",           "value"),
        Input("prediction-distribution", "value"),
        Input("graph-type",              "value"),
        Input("bit-allocation",          "value"),
        # Input("distortion-metric",       "value"),
        prevent_initial_call = True
    )
    def toggle_configuration(event_driven, number_representation, information_bit_budget, precision_bit_budget, msg_tolerance, prediction_distribution, graph_type, bit_allocation):
        # 1. Unpack all messages using the old config settings
        unpacked_messages = []
        for edge in graph.edges:
            info_to_var,    prec_to_var    = mp.unpack_message(edge, to_var=True)
            info_to_factor, prec_to_factor = mp.unpack_message(edge, to_var=False)

            unpacked_messages.append({
                "edge": edge,               
                "info_to_var":    info_to_var,
                "prec_to_var":    prec_to_var,
                "info_to_factor": info_to_factor,
                "prec_to_factor": prec_to_factor
            })
        
        # 2. Update config  with the new settings
        cfg.event_driven            = bool("implement" in event_driven)
        cfg.number_representation   = number_representation
        cfg.information_bit_budget  = information_bit_budget
        cfg.precision_bit_budget    = precision_bit_budget
        cfg.msg_tolerance           = msg_tolerance
        cfg.prediction_distribution = prediction_distribution
        cfg.graph_type              = graph_type
        cfg.bit_allocation_strategy = bit_allocation
        # cfg.distortion_metric       = distortion_metric

        # Refresh cached precision_zero_cdf — it depends on cfg.prediction_distribution, so any
        # change to that here would leave the per-edge cache stale until the next update_prediction.
        # for edge in graph.edges:
        #     edge.recompute_precision_zero_cdf(to_var=True)
        #     edge.recompute_precision_zero_cdf(to_var=False)

        # 3. Recalculate allocation (exponent vs mantissa) for the new budgets
        cfg.information_exponent_bits, cfg.information_exponent_bias, cfg.information_mantissa_bits = calculate_float_bit_allocations(
            cfg.min_information_val, cfg.max_information_val, cfg.information_bit_budget
        )
        cfg.precision_exponent_bits, cfg.precision_exponent_bias, cfg.precision_mantissa_bits = calculate_float_bit_allocations(
            cfg.min_precision_val, cfg.max_precision_val, cfg.precision_bit_budget
        )

        # 4. Re-pack all messages using the new config settings
        for msg_data in unpacked_messages:
            edge = msg_data["edge"]
            edge.new_mu_bits_to_var,    edge.new_lambda_bits_to_var    = mp.pack_message(msg_data["info_to_var"],    msg_data["prec_to_var"],    edge, to_var=True)
            edge.new_mu_bits_to_factor, edge.new_lambda_bits_to_factor = mp.pack_message(msg_data["info_to_factor"], msg_data["prec_to_factor"], edge, to_var=False)
        
        return f"μ encoding: s1e{cfg.information_exponent_bits}m{cfg.information_mantissa_bits}", f"Λ encoding: s1e{cfg.precision_exponent_bits}m{cfg.precision_mantissa_bits}"


    ''' Respond to visualisation toggles '''
    @app.callback(
        Output("graph",              "stylesheet"),
        Input("show-gt",             "value"),
        Input("show-unc",            "value"),
        Input("show-pw",             "value"),
        Input("show-prior",          "value"),
        Input("show-labels",         "value"),
        State("graph",               "stylesheet"),
        prevent_initial_call = False
    )
    def toggle_visualisation(gt_values, unc_values, pw_values, prior_values, label_values, ss):
        # turn these values (either "show" or "") into a boolean
        show_gt     = bool("show" in gt_values)
        show_unc    = bool("show" in unc_values)
        show_pw     = bool("show" in pw_values)
        show_prior  = bool("show" in prior_values)
        show_labels = bool("show" in label_values)

        # update config (for completeness)
        cfg.show_gt             = show_gt
        cfg.show_unc            = show_unc
        cfg.show_pw             = show_pw
        cfg.show_priors         = show_prior
        cfg.show_labels         = show_labels    

        # remove any existing rules that we've already set via this method (first any display gt/unc/prior rules, then text opacity rules for nodes/edges)
        ss = [r for r in ss if not (r.get("selector") in ("node[type='gt']", "node[type='unc']", "node[type='prior']") and "display" in r.get("style", {}))]
        ss = [r for r in ss if not (r.get("selector") in ("node","edge") and "text-opacity" in r.get("style", {}))] 
        ss = [r for r in ss if not (r.get("selector") in ("node","edge") and "background-opacity" in r.get("style", {}))]

        # add rules for each element to match its toggle
        ss += [{"selector":"node[type='gt']",   "style": {"display": "element" if show_gt    else "none"}}]                   # ground truth
        ss += [{"selector":"node[type='unc']",  "style": {"display": "element" if show_unc   else "none"}}]                   # uncertainties
        ss += [{"selector":"node[kind='prior']","style": {"display": "element" if show_prior else "none"}}]                   # priors
        ss += [{"selector":"node","style":{"text-opacity": 1 if show_labels else 0}}]                                         # node labels
        ss += [{"selector":"node[kind='pairwise']", "style":{"background-opacity":1 if show_pw else 0}}]                      # pairwise
        ss += [{"selector":"node[kind='pairwise']", "style":{"text-opacity"      :1 if show_pw and show_labels else 0}}]      # pairwise labels
        return ss

    

    ''' Show node/factor/edge details '''
    @app.callback(
        Output("element-info", "children"),
        Input("graph", "tapNodeData"),
        Input("graph", "tapEdgeData"),
        State("element-info", "children"),
        prevent_initial_call=False
    )
    def show_element_details(tapped_node, tapped_edge, prev_children):
        ctx = dash.callback_context
        if not ctx.triggered:
            raise PreventUpdate

        prop_id = ctx.triggered[0]["prop_id"]  # "graph.tapEdgeData" / "graph.tapNodeData" / "graph.tap"

        def _sanitise_for_json(x):
            if isinstance(x,np.ndarray):
                return ', '.join(f'{value}' for value in x.tolist())
            if isinstance(x, bytes):
                return ' '.join(f'{bit:08b}' for bit in bytes(x))
            if isinstance (x, (np.generic,)):
                return x.item()
            if isinstance(x, dict):
                return {k: _sanitise_for_json(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [_sanitise_for_json(v) for v in x]
            return x

        # --- Edge clicked: show raw edge payload so we know it's not empty ---
        if prop_id == "graph.tapEdgeData":
            eid = tapped_edge.get("id")
            for e in graph.edges:
                if e.id == eid:
                    return html.Pre(_describe_edge(e))
            return html.Pre(json.dumps({"edge_raw": tapped_edge}, indent=2))

        # --- Node clicked: show a minimal summary (raw first) ---
        if prop_id == "graph.tapNodeData":
            obj_id = tapped_node.get("id")
            # if variable
            for v in graph.variables:
                if v.id == obj_id:
                    text = (
                        f"Variable {v.id}\n" + "=" * 40 + "\n\n"
                        + (_describe_pose(v.pose) if cfg.use_se2() else "")
                        + _describe_belief(v.mean, v.variance, v.information, v.precision)
                        + f"messages sent: {v.messages_sent}\n"
                    )
                    return html.Pre(text)
            #if factor
            for f in graph.pairwise_factors + graph.prior_factors:
                if f.id == obj_id:
                    text = (
                        f"{f.kind.capitalize()} Factor {f.id}\n" + "=" * 40 + "\n\n"
                        + (_describe_pose(f.pose) if cfg.use_se2() and f.kind=="prior" else "")
                        + _describe_belief(f.mean, f.variance, f.information, f.precision)
                        + f"messages sent: {f.messages_sent}\n"
                    )
                    return html.Pre(text)

        # Anything else: keep what was there
        return prev_children
    
    @app.callback(
        Output("variable-prediction-container", "children"),
        Output("factor-prediction-container",   "children"),
        Input("graph", "tapEdgeData"),
        prevent_initial_call=True
    )
    def plot_edge_prediction(tapped_edge):

        edge_id = tapped_edge.get("id")
        edge = next((e for e in graph.edges if e.id == edge_id), None)

        # Edge picks its own x-window per predictive so plots zoom in as predictions sharpen.
        mu_var_x,    mu_var_y,    lambda_var_x,    lambda_var_y    = edge.plot_predictions(to_var=True)
        mu_factor_x, mu_factor_y, lambda_factor_x, lambda_factor_y = edge.plot_predictions(to_var=False)

        # create plots
        mu_var_fig        = go.Figure(data=go.Scatter(x=mu_var_x,        y=mu_var_y,        mode='lines', name='μ to variable'))
        lambda_var_fig    = go.Figure(data=go.Scatter(x=lambda_var_x,    y=lambda_var_y,    mode='lines', name='Λ to variable'))
        mu_factor_fig     = go.Figure(data=go.Scatter(x=mu_factor_x,     y=mu_factor_y,     mode='lines', name='μ to factor'))
        lambda_factor_fig = go.Figure(data=go.Scatter(x=lambda_factor_x, y=lambda_factor_y, mode='lines', name='Λ to factor'))

        mu_var_fig.update_layout(       title='μ Prediction to Variable', xaxis_title='μ')
        lambda_var_fig.update_layout(   title='Λ Prediction to Variable', xaxis_title='Λ')
        mu_factor_fig.update_layout(    title='μ Prediction to Factor',   xaxis_title='μ')
        lambda_factor_fig.update_layout(title='Λ Prediction to Factor',   xaxis_title='Λ')

        # adjust visualisation — each x-axis matches its own data range
        for fig, x_data in (
            (mu_var_fig,        mu_var_x),
            (lambda_var_fig,    lambda_var_x),
            (mu_factor_fig,     mu_factor_x),
            (lambda_factor_fig, lambda_factor_x),
        ):
            fig.update_xaxes(range=[x_data[0], x_data[-1]], autorange=False, fixedrange=True)
            fig.update_yaxes(rangemode="tozero")
            fig.update_layout(height=260, margin=dict(l=30, r=20, t=40, b=30))

        row_style = {"display":"flex", "gap":"10px", "alignItems":"stretch", "flexWrap":"nowrap"}
        graph_style = {"flex":"1 1 0", "minWidth":"0"}

        # build blocks
        variable_block = html.Div([
            html.H4(f"Predictions from Factor {edge.factor_neighbour.id} to Variable {edge.var_neighbour.id}", style={"textAlign":"center","margin":"0 0 8px"}),
            html.Div([
                dcc.Graph(figure=mu_var_fig,        config={"displayModeBar": False}, style=graph_style),
                dcc.Graph(figure=lambda_var_fig,    config={"displayModeBar": False}, style=graph_style)
            ], style=row_style),
        ])

        factor_block = html.Div([
            html.H4(f"Predictions from Variable {edge.var_neighbour.id} to Factor {edge.factor_neighbour.id}", style={"textAlign":"center","margin":"8px 0 8px"}),
            html.Div([
                dcc.Graph(figure=mu_factor_fig,     config={"displayModeBar": False}, style=graph_style),
                dcc.Graph(figure=lambda_factor_fig, config={"displayModeBar": False}, style=graph_style)
            ], style=row_style),
        ])

        return variable_block, factor_block
    
    # @app.callback(
    #     Output("bit-allocation", "options"),
    #     Output("bit-allocation", "value"),
    #     Input("distortion-metric", "value"),
    #     State("bit-allocation", "value"),
    # )
    # def constrain_allocation(distortion_metric, current):
    #     non_separable = ["exhaustive", "greedy"]
    #     full = non_separable + ["scalar_search", "water_filling"]

    #     if distortion_metric == "kl_divergence":
    #         return non_separable, (current if current in non_separable else "exhaustive")
        
    #     return full, current