# global classes
from __future__       import annotations
from typing           import Optional

# global libraries
# import graph
from graph import se2
import numpy              as np
import config             as cfg

# relative classes
from .factor_graph     import FactorGraph


# def _derive_rng(seed, num_variables):
#     seed_sequence = np.random.SeedSequence( [int(seed), num_variables] )
#     return np.random.default_rng(seed_sequence)


def _ellipse_axes_from_covariance(cov: np.ndarray) -> tuple[float, float]:
    if cfg.state_dim==1:
        sigma_y = np.sqrt(cov[0,0])
        height  = 2.0 * cfg.num_sigmas * sigma_y
        height  = np.clip(height, cfg.uncertainty_min_px, cfg.uncertainty_max_px)
        return (0.0, height)
    else:
        sigma_x = np.sqrt(cov[0,0])
        sigma_y = np.sqrt(cov[1,1])
        width   = 2.0 * cfg.num_sigmas * sigma_x                      # need the 2, as we're defining a diameter from a radius
        height  = 2.0 * cfg.num_sigmas * sigma_y
        width   = np.clip(width,  cfg.uncertainty_min_px, cfg.uncertainty_max_px)
        height  = np.clip(height, cfg.uncertainty_min_px, cfg.uncertainty_max_px)
        return (width, height)

def build_circular_adjacency(num_vars: int, loopy: bool=None) -> np.ndarray:
    if loopy is None:
        loopy = cfg.loopy
    
    adj = np.zeros((num_vars, num_vars), dtype=int)
    for i in range(num_vars):
        adj[i, (i+1) % num_vars] = 1
        adj[(i+1) % num_vars, i] = 1
    
    # for 1D case, remove link to make it a chain
    if not loopy:
        adj[0, num_vars-1] = 0
        adj[num_vars-1, 0] = 0
    return adj


def build_grid_adjacency(num_vars: int) -> np.ndarray:
    """
    Builds a 4-connected 2D grid adjacency matrix.
    Variables are indexed row-by-row (0 is top-left, rows*cols-1 is bottom-right).
    """
    adj = np.zeros((num_vars, num_vars), dtype=int)
    cols = int( np.ceil( np.sqrt( num_vars ) ) )
    
    for curr in range(num_vars):
        row = curr // cols
        col = curr % cols
        
        # Connect to Right (East)
        right = curr + 1
        if col < cols - 1 and right < num_vars:
            adj[curr, right] = 1
            adj[right, curr] = 1
        
        # Connect to Below (South)
        below = curr + cols
        if row < cols - 1 and below < num_vars:
            adj[curr, below] = 1
            adj[below, curr] = 1
                
    return adj


# def build_pose_adjacency(num_vars: int) -> np.ndarray:
#     """ Builds a simple chain adjacency matrix representing a robot trajectory (no loop closures yet). """
#     adj = np.zeros((num_vars, num_vars), dtype=int)
#     for i in range(num_vars - 1):
#         adj[i, i + 1] = 1
#         adj[i + 1, i] = 1
#     return adj


def build_prior_mask(num_vars: int, num_priors: int) -> np.ndarray:
    mask          = np.zeros(num_vars, dtype=int)
    indices       = np.linspace(0, num_vars, num_priors, endpoint=False, dtype=int)
    mask[indices] = 1
    return mask

# def build_pose_prior_mask(num_vars: int) -> np.ndarray:
#     """ Builds a prior mask for a robot trajectory, with a prior at the start. """
#     mask = np.zeros(num_vars, dtype=int)
#     mask[0] = 1
#     return mask

def get_graph_from_adj(adjacency_matrix: np.ndarray, prior_mask: Optional[np.ndarray] = None, solve: bool = True) -> FactorGraph:
    graph = FactorGraph()
    
    # Create variables
    num_vars  = adjacency_matrix.shape[0]

    # build_pose_graph mutates these, so reset them for the graph we're building now:
    if cfg.state_dim >= 2:
        cols = int(np.ceil(np.sqrt(num_vars)))
        cfg.default_max_radius = cols * cfg.grid_spacing if cfg.graph_type == "grid" else cfg.ring_radius
        cfg.default_min_radius = -cfg.default_max_radius

    variables = graph.create_variables(num_vars)

    # Build list of pairwise factors
    for row in range(num_vars):
        for col in range(row):                      # lower triangle only, as col < row
            if adjacency_matrix[row, col] == 1:
                if cfg.graph_type == "grid":
                    step = np.zeros(cfg.state_dim)
                    if cfg.state_dim >= 2:
                        step[0 if row - col == 1 else 1] = cfg.grid_spacing
                elif cfg.graph_type == "ring":
                    def ring_pos(idx):
                        theta = 2 * np.pi * idx / num_vars
                        pos = np.zeros(cfg.state_dim)
                        pos[0] =  cfg.default_max_radius * np.sin(theta)
                        pos[1] = -cfg.default_max_radius * np.cos(theta)        # y grows downwards
                        return pos
                    step = ring_pos(row) - ring_pos(col)    
                else:
                    step = None
                graph.create_factor(variables[col], variables[row], relative_mean=step)
    
    # Build list of priors based
    if prior_mask is not None:
        for var_id in range(num_vars):
            if prior_mask[var_id] == 1:
                graph.create_factor(variables[var_id])

    # define shape
    graph.initialise_prior_stats()
    graph.initial_arrange_variables()
    graph.arrange_pairwise_factors()
    graph.arrange_prior_factors()
    graph.calculate_energy()

    # find ground truth
    if solve:
        graph.compute_ground_truth()

    return graph

# # vibe coded functions to build a copy graph from the existing graph
# def build_adjacency_from_graph(graph: FactorGraph) -> np.ndarray:
#     """Reconstruct adjacency matrix from existing graph"""
#     num_vars = len(graph.variables)
#     adj = np.zeros((num_vars, num_vars), dtype=int)
    
#     for factor in graph.pairwise_factors:
#         if len(factor.neighbours) == 2:
#             var_a_id = int(factor.neighbours[0].id[1:])
#             var_b_id = int(factor.neighbours[1].id[1:])
#             adj[var_a_id, var_b_id] = 1
#             adj[var_b_id, var_a_id] = 1
    
#     return adj

# def build_prior_mask_from_graph(graph: FactorGraph) -> np.ndarray:
#     """Reconstruct prior mask from existing graph"""
#     num_vars = len(graph.variables)
#     prior_mask = np.zeros(num_vars, dtype=bool)
    
#     for prior in graph.prior_factors:
#         var_id             = int(prior.neighbours[0].id[1:])
#         prior_mask[var_id] = True
    
#     return prior_mask

def random_anisotropic_variance(dims: int) -> np.ndarray:
    """ Generates a Random SPD covaraince with correlated axes (rotated ellipse)"""
    sigmas        = cfg.rng.uniform(low=cfg.min_prior_sigma, high=cfg.max_prior_sigma, size=dims)
    random_mat, _ = np.linalg.qr(cfg.rng.normal(size=(dims, dims)))  # random rotation matrix
    return random_mat @ np.diag(sigmas**2) @ random_mat.T

def build_pose_graph(num_vars: int, num_priors: int, step: Optional[np.ndarray]=None, anchor_sigma: float = None) -> FactorGraph:
    """ Builds a chain pose graph.
        Step length is fixed, so more variables = more ground covered. """ 
    if anchor_sigma is None:
        anchor_sigma = cfg.anchor_sigma
    if step is None:
        step    = np.zeros(cfg.state_dim)
        step[0] = cfg.odometry_step_length

    if cfg.use_se2():
        step = np.array([cfg.odometry_step_length, 0.0, cfg.odometry_turn_per_step])

    cfg.default_max_radius = 1.5 * cfg.odometry_step_length * max(num_vars - 1, 1)
    cfg.default_min_radius = -cfg.default_max_radius

    graph = FactorGraph()
    variables = graph.create_variables(num_vars)

    # odometry: pairwise factors assume straight-line motion
    for i in range(num_vars - 1):
        graph.create_factor(variables[i], variables[i + 1], relative_mean=step)

    spacing = max( int( np.round( num_vars / num_priors ) ), 1)
    for i in range(num_priors):
        prior_index  = min(i * spacing, num_vars - 1)

        if cfg.use_se2():
            true_pose = np.eye(cfg.state_dim)
            for _ in range(prior_index):
                true_pose = se2.plus(true_pose, step + np.array([0.0, cfg.pose_drift_per_step, cfg.pose_theta_drift_per_step]))
            noise = cfg.rng.normal(scale=[anchor_sigma, anchor_sigma, cfg.anchor_theta_sigma])
            prior_variance = np.diag([anchor_sigma**2, anchor_sigma**2, cfg.anchor_theta_sigma**2])
            graph.create_factor(variables[prior_index],
                                prior_mean = se2.plus(true_pose, noise),
                                prior_variance = prior_variance)
            continue

        # true pose: odometry plus drift
        drift = np.zeros(cfg.state_dim)                              
        if cfg.state_dim > 1:
            drift[1] = cfg.pose_drift_per_step * prior_index
        true_pose = (prior_index * step) + drift

        # prior noise must match sigma we declare
        prior_mean   = true_pose + cfg.rng.normal(scale=anchor_sigma, size=cfg.state_dim)
        graph.create_factor(                                                
            variables[prior_index],
            prior_mean     = prior_mean,
            prior_variance = (anchor_sigma**2) * np.eye(cfg.state_dim) if not cfg.use_se2() else np.diag([anchor_sigma**2, anchor_sigma**2, cfg.anchor_theta_sigma**2]),
        )

    if cfg.use_se2(): # dead-reckon a starting pose for every variable without a prior
        pose = np.eye(cfg.state_dim)
        for variable in variables:
            if any(factor.kind == "prior" for factor in variable.neighbours):
                pose = variable.pose.copy()
            else:
                variable.pose = pose.copy()
            pose = se2.plus(pose, step)

    graph.initial_arrange_variables()
    graph.arrange_pairwise_factors()
    graph.arrange_prior_factors()
    graph.initialise_edge_frames()
    graph.size_coding_ranges()
    graph.calculate_energy()
    graph.compute_ground_truth()

    return graph