# global libraries
import dash

# relative libraries
import config                 as cfg
import graph.methods          as gm
import app.user_interface     as ui
from   app.callbacks      import register_callbacks


# build graph
if cfg.graph_type == "pose":
    graph         = gm.build_pose_graph(cfg.num_variables, cfg.num_priors)
else:
    initial_adj   = gm.build_circular_adjacency(cfg.num_variables) if cfg.graph_type == "ring" else gm.build_grid_adjacency(cfg.num_variables)
    initial_prior = gm.build_prior_mask(cfg.num_variables, cfg.num_priors)
    graph         = gm.get_graph_from_adj(initial_adj, initial_prior)

# build web app
app = dash.Dash(__name__, suppress_callback_exceptions=True)       
app.layout = ui.page_layout(graph)

# make app interactive
register_callbacks(app, graph)

# run the app
if __name__ == "__main__":
    app.run(debug=True, port=8050)                               # debug=True auto-reloads on code changes
    