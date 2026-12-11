# global classes
from __future__       import annotations
from dataclasses      import dataclass, field
from typing           import Optional, List

# global libraries
from graph import se2
import numpy          as np
import threading
import copy

# relative classes
from .subclasses.variable import Variable
from .subclasses.factors  import PriorFactor, PairwiseFactor
from .subclasses.edge     import Edge

# relative libraries
import config         as cfg
# from . import methods as gm
from quantisation import message_packing as mp

# Guards run_gbp against Dash firing concurrent timer callbacks while a previous one is still in flight.
_run_gbp_lock = threading.Lock()

''' class definitions '''             
@dataclass(slots=True)
class FactorGraph:
    variables:        List[Variable]       = field(default_factory=list)
    pairwise_factors: List[PairwiseFactor] = field(default_factory=list)
    prior_factors:    List[PriorFactor]    = field(default_factory=list)
    edges:            List[Edge]           = field(default_factory=list)
    iterations_run:   int                  = 0
    state_dim:        int                  = field(default_factory=lambda: cfg.state_dim)
    
    # bookkeeping - our energy, messages_sent, bits_sent
    energy:           float                = 0.0
    messages_sent:    int                  = 0
    bits_sent:        int                  = 0
    radio_bits_sent:  int                  = 0
    local_bits_sent:  int                  = 0
    converged:        bool                 = False

    # bookkeeping - standard GBP energy, messages_sent, bits_sent
    standard_energy:        float          = 0.0
    standard_messages_sent: int            = 0
    standard_bits_sent:     int            = 0

    # bookkeeping - gt energy
    gt_means:         np.ndarray           = field(default_factory=lambda: np.zeros((cfg.num_variables*cfg.state_dim, cfg.num_variables*cfg.state_dim)))
    gt_energy:        float                = 0.0

    
    def to_elements(self) -> List[dict]:
        import graph.methods as gm
        
        elements = []
        elements += [variable.to_element() for variable in self.variables]     
        elements += [factor.to_element()   for factor   in self.pairwise_factors]
        elements += [prior.to_element()    for prior    in self.prior_factors]
        elements += [edge.to_element()     for edge     in self.edges]
        
        # append ground truth
        for variable in self.variables: 
            if cfg.graph_type=="grid":
                continue
            
            if not cfg.loopy:
                x = variable.position[0]
                y = variable.gt_mean[0]
            elif cfg.state_dim == 1 and cfg.loopy and cfg.graph_type=="ring":
                angle_increment = 2 * np.pi / len(self.variables)
                var_idx         = variable.index
                theta           = var_idx * angle_increment
                gt_radius       = variable.gt_mean[0]
                x               = gt_radius * np.cos(theta)
                y               = gt_radius * np.sin(theta)
            else:                               # grid graphs 
                x = variable.gt_mean[0]
                y = variable.gt_mean[1]

            elements.append({
                "data": {
                    "id":   f"gt_{variable.id}",
                    "type": "gt"
                },
                "position":   {"x": x, "y": y},
                "locked":     False,
                "grabbable":  False,
                "selectable": False
            })

        # append uncertainty ellipses
        # for variable in self.variables:
            width, height = gm._ellipse_axes_from_covariance(variable.variance)
            elements.append({
                "data":     {"type":"unc", "id":f"unc_{variable.id}", "label":"", "width": width, "height": height},
                "position": {"x": x, "y": y},
                "locked": False, "grabbable": False, "selectable": False,
            })
        return elements
    
    def create_variables(self, num_variables: int) -> List[Variable]:
        variables         = [Variable(f"x{i}", index=i) for i in range(num_variables)]
        self.variables    = variables
        self.gt_means     = np.zeros((len(variables)*cfg.state_dim, len(self.variables)*cfg.state_dim))
        return variables

    def create_factor(self, 
                      neighbour_variable_a: Variable, 
                      neighbour_variable_b: Optional[Variable] = None,
                      relative_mean:        Optional[np.ndarray] = None,
                      prior_mean:           Optional[np.ndarray] = None,
                      prior_variance:       Optional[np.ndarray] = None
    ) -> PairwiseFactor|PriorFactor:
        import graph.methods as gm

        if neighbour_variable_b is not None:
            # create factor
            factor = PairwiseFactor([neighbour_variable_a, neighbour_variable_b], relative_mean=relative_mean)
            # connect factor
            factor.neighbours = [neighbour_variable_a, neighbour_variable_b]
            neighbour_variable_a.neighbours += [factor]
            neighbour_variable_b.neighbours += [factor]
            self.create_edge(neighbour_variable_a, factor)
            self.create_edge(neighbour_variable_b, factor)
            self.pairwise_factors.append(factor)
            return factor
        else:
            # define random variance for prior factor
            if prior_variance is not None:
                variance = prior_variance
            elif cfg.state_dim > 1 and cfg.anisotropic_priors:
                variance = gm.random_anisotropic_variance(cfg.state_dim)
            else:
                variance = (cfg.rng.uniform(cfg.min_prior_sigma, cfg.max_prior_sigma) ** 2) * np.eye(cfg.state_dim)
           
            # create factor
            if cfg.use_se2():
                pose = np.asarray(prior_mean, dtype=float) if prior_mean is not None else np.eye(3)
                if pose.shape != (3, 3):
                    pose = se2.from_xytheta(*pose)
                factor = PriorFactor([neighbour_variable_a], variance=variance, mean=np.zeros(cfg.state_dim), pose=pose)
            elif prior_mean is not None:
                factor = PriorFactor([neighbour_variable_a], variance=variance, mean=prior_mean)
            else:
                factor = PriorFactor([neighbour_variable_a], variance=variance)
            
            # connect factor
            factor.neighbours = [neighbour_variable_a]
            neighbour_variable_a.neighbours += [factor]
            self.create_edge(neighbour_variable_a, factor)
            self.prior_factors.append(factor)

            # ensure the variable inherits the prior's mean/variance on initialisation
            if cfg.use_se2():
                neighbour_variable_a.pose = factor.pose.copy()
                neighbour_variable_a.mean = np.zeros(3)
                neighbour_variable_a.precision = factor.sigma_z_inv
                neighbour_variable_a.variance = np.linalg.inv(neighbour_variable_a.precision)
                neighbour_variable_a.information = np.zeros(3)
            else:
                neighbour_variable_a.mean        = np.array(factor.mean)
                neighbour_variable_a.variance    = np.array(factor.variance)
                neighbour_variable_a.precision   = np.linalg.inv(neighbour_variable_a.variance)
                neighbour_variable_a.information = neighbour_variable_a.precision @ neighbour_variable_a.mean
            neighbour_variable_a.has_received_message = True
        return factor
    
    def create_edge(self, neighbour_variable: Variable, neighbour_factor: PriorFactor|PairwiseFactor):
        edge = Edge(neighbour_variable, neighbour_factor)
        neighbour_variable.connected_edges.append(edge)
        neighbour_factor.connected_edges.append(edge)
        self.edges.append(edge)

    def add_pose_variable(self, robot_id: int, time_index: int, pose: np.ndarray, is_landmark: bool = False) -> Variable:
        """ Append one variable to a graph that is already running. """
        variable = Variable(f"r{robot_id}_t{time_index}",
                            index       = len(self.variables),
                            robot_id    = robot_id,
                            time_index  = time_index,
                            is_landmark = is_landmark)
        variable.pose = np.asarray(pose, dtype=float).copy()
        variable.gt_pose = variable.pose.copy()
        self.variables.append(variable)
        return variable

    def add_prior(self, variable: Variable, pose: np.ndarray, variance: np.ndarray) -> PriorFactor:
        """ Anchor an existing variable, seeding the new edge's frame from its pose. """
        factor = self.create_factor(variable, prior_mean=pose, prior_variance=variance)
        for edge in factor.connected_edges:
            edge.base_pose_to_var    = edge.var_neighbour.pose.copy()
            edge.base_pose_to_factor = edge.var_neighbour.pose.copy()
        return factor

    def add_measurement(self, var_a: Variable, var_b: Variable, measurement: np.ndarray, model: str = "between", sigma_z_inv: Optional[np.ndarray] = None, is_radio: bool = False) -> PairwiseFactor:
        """ Connect two existing variables, seeding the new edge's frames from current poses. """
        factor = self.create_factor(var_a, var_b, relative_mean = np.zeros(cfg.state_dim))
        factor.model = model
        factor.measurement = measurement
        if sigma_z_inv is not None:
            factor.sigma_z_inv = sigma_z_inv

        for edge in factor.connected_edges:
            edge.base_pose_to_var    = edge.var_neighbour.pose.copy()
            edge.base_pose_to_factor = edge.var_neighbour.pose.copy()

        if is_radio:
            factor.connected_edges[1].is_radio = True

        factor.is_linearised = False
        factor.linearise()
        return factor

    def count_link_bits(self):
        """ Split the ledger into on-board and over-the-air bits. """
        self.radio_bits_sent = sum(edge.bits_sent for edge in self.edges if edge.is_radio)
        self.local_bits_sent = sum(edge.bits_sent for edge in self.edges if not edge.is_radio)
    
    def initialise_prior_stats(self, radius: Optional[float] = None):
        if radius is None:
            radius = cfg.default_max_radius
        rng = np.random.default_rng(cfg.seed)

        if cfg.graph_type == "grid" and cfg.state_dim >= 2:
            cols = int(np.ceil(np.sqrt(len(self.variables))))
            for prior in self.prior_factors:
                var_idx  = prior.neighbours[0].index
                row, col = divmod(var_idx, cols)
                mean_values = [col * cfg.grid_spacing, row * cfg.grid_spacing]
                if cfg.state_dim > 2:
                    mean_values.extend(np.zeros(cfg.state_dim - 2))
                    # mean_values.extend(rng.uniform(cfg.default_min_radius, cfg.default_max_radius, size=cfg.state_dim - 2))
                true_mean         = np.array(mean_values, dtype=float)
                noise             = np.linalg.cholesky(prior.variance) @ rng.normal(size=cfg.state_dim)
                prior.mean        = true_mean + cfg.anchor_sigma * noise
                prior.precision   = np.linalg.inv(prior.variance)
                prior.information = prior.precision @ prior.mean
            return

        if cfg.state_dim >= 2:
            for prior in self.prior_factors:
                var_idx       = prior.neighbours[0].index
                theta         = 2*np.pi*(var_idx)/len(self.variables)
                x       = np.round( radius * np.sin(theta), 2)   # x 
                y       = np.round(-radius * np.cos(theta), 2)   # y, minus because y grows downward from screen
                
                # Create mean with 2D circular arrangement, plus random values for extra dimensions
                mean_values = [x, y]
                if cfg.state_dim > 2:
                    extra_dims = rng.uniform(cfg.default_min_radius, cfg.default_max_radius, size=cfg.state_dim - 2)
                    mean_values.extend(extra_dims)
                true_mean         = np.array(mean_values, dtype=float)
                noise             = np.linalg.cholesky(prior.variance) @ rng.normal(size=cfg.state_dim)
                prior.mean        = true_mean + noise
                prior.precision   = np.linalg.inv(prior.variance)
                prior.information = prior.precision @ prior.mean
        
        elif cfg.state_dim == 1 and not cfg.loopy:
            for prior in self.prior_factors:
                y          = rng.uniform(cfg.default_min_radius, cfg.default_max_radius)
                prior.mean = np.array([y])
                prior.precision   = np.linalg.inv(prior.variance)
                prior.information = prior.precision @ prior.mean
        
        else:   # cfg.state_dim == 1 and loopy
            for prior in self.prior_factors:
                radius     = rng.uniform(cfg.default_min_radius, cfg.default_max_radius)
        
                var_idx    = prior.neighbours[0].index
                theta      = 2*np.pi*(var_idx)/len(self.prior_factors)
        
                x          = np.round( radius * np.sin(theta), 2)
                y          = -np.round(radius * np.cos(theta), 2)
                
                prior.mean = np.array([radius])
                prior.precision   = np.linalg.inv(prior.variance)
                prior.information = prior.precision @ prior.mean

    def check_convergence(self):
        energy_diff = self.energy - self.gt_energy
        near_gt_energy = ( abs(energy_diff) <= cfg.convergence_tolerance * self.gt_energy )
        self.converged = near_gt_energy or all(variable.converged for variable in self.variables)

    def arrange_pairwise_factors(self):
        if cfg.state_dim == 1 and not cfg.loopy:
            x_positions = np.linspace(-cfg.default_max_radius, cfg.default_max_radius, len(self.pairwise_factors)+1)

        for factor in self.pairwise_factors:
            if factor.neighbours and len(factor.neighbours) == 2:
                var_a, var_b = factor.neighbours

                if var_a.position is not None and var_b.position is not None:
                    if cfg.state_dim == 1 and not cfg.loopy:
                        idx_a = var_a.index
                        idx_b = var_b.index
                        x     = (x_positions[idx_a] + x_positions[idx_b]) / 2
                        y     = (var_a.position[1]  + var_b.position[1])  / 2
                    else:   
                        x     = (var_a.position[0] + var_b.position[0]) / 2
                        y     = (var_a.position[1] + var_b.position[1]) / 2
                    factor.pos = np.array([x, y])

    def initial_arrange_variables(self): #TODO: feels like you shouldn't need an initialisation function and a normal one.
        # arrange variables in a line
        if not cfg.loopy and cfg.state_dim==1: 
            x_positions = np.linspace(-cfg.default_max_radius, cfg.default_max_radius, len(self.variables))
            for i, variable in enumerate(self.variables):
                prior = next((factor for factor in variable.neighbours if isinstance(factor, PriorFactor)), None) # takes first neighbouring node that's a PriorFactor
                if prior is not None:
                    variable.mean        = prior.mean
                    variable.variance    = prior.variance
                    variable.precision   = prior.precision
                    variable.information = variable.precision @ variable.mean
                    variable.position = (x_positions[i], variable.mean[0])
                else:
                    variable.position = (x_positions[i], variable.mean[0])
        
        # arrange variables in a circle
        elif cfg.graph_type=="ring" and cfg.state_dim==1:
            # Circular arrangement for scalars: prior.mean becomes radius
            angle_increment = 2 * np.pi / len(self.variables)
            for i, variable in enumerate(self.variables):
                prior = next((factor for factor in variable.neighbours if isinstance(factor, PriorFactor)), None)
                if prior is not None:
                    variable.mean        = prior.mean
                    variable.variance    = prior.variance
                    variable.precision   = prior.precision
                    variable.information = variable.precision @ variable.mean
                    # prior.mean[0] is the scalar value used as radius
                    radius = prior.mean[0]
                    theta = (i * angle_increment)
                    variable.position = (radius * np.cos(i * angle_increment), radius * np.sin(i * angle_increment))

                else:
                    # No prior: use default small radius
                    theta = (i * angle_increment)
                    x     = cfg.default_min_radius * np.cos(theta)
                    y     = cfg.default_min_radius * np.sin(theta)
                    variable.mean     = np.array([cfg.default_min_radius])
                    variable.information = variable.precision @ variable.mean
                    variable.position = (x, y)
    
        # arrange variables in a grid
        elif cfg.graph_type=="grid": # and cfg.state_dim==1:
            cols = int( np.ceil ( np.sqrt ( len( self.variables ) ) ) )
            for i, variable in enumerate(self.variables):
                row, col = divmod(i, cols)
                variable.position = (col * cfg.grid_spacing, row * cfg.grid_spacing)

        elif cfg.graph_type=="pose":
            for variable in self.variables:

                if cfg.use_se2():
                    x, y, _ = se2.to_xytheta(variable.pose)
                    variable.position = (x, y)
                    continue

                prior = next((factor for factor in variable.neighbours if isinstance(factor, PriorFactor)), None) # takes first neighbouring node that's a PriorFactor
                if prior is not None:
                    variable.mean        = prior.mean
                    variable.variance    = prior.variance
                    variable.precision   = prior.precision
                    variable.information = variable.precision @ variable.mean
                # step = cfg.default_max_radius / max(len(self.variables) - 1, 1)         # distance between adjacent nodes
                variable.position = (0.0, 0.0)   # start by placing them at origin.

    def initialise_edge_frames(self):
        if not cfg.use_se2():
            return
        for edge in self.edges:
            edge.base_pose_to_var    = edge.var_neighbour.pose.copy()
            edge.base_pose_to_factor = edge.var_neighbour.pose.copy()

    def size_coding_ranges(self):
        """ Size the entropy coder's first-message ignorance interval to the precisions this graph actually contains. """
        precisions  = [np.linalg.inv(factor.variance) for factor in self.prior_factors]
        precisions += [np.asarray(factor.sigma_z_inv) for factor in self.pairwise_factors]
        if not precisions:
            return
        diagonals = np.concatenate([np.abs(np.diag(precision)) for precision in precisions])
        cfg.max_chol_diag    = float( 2.0 * np.sqrt(diagonals.max()))
        cfg.max_chol_offdiag = cfg.max_chol_diag

    def arrange_variables(self):
        if cfg.state_dim == 1 and not cfg.loopy:
            x_positions = np.linspace(-cfg.default_max_radius, cfg.default_max_radius, len(self.variables))
            for i, variable in enumerate(self.variables):
                variable.position = (x_positions[i], variable.mean[0])
        elif cfg.graph_type=="ring" and cfg.state_dim == 1:
            angle_increment = 2 * np.pi / len(self.variables)
            for i, variable in enumerate(self.variables):
                if variable.mean[0] > cfg.default_min_radius:
                    radius = variable.mean[0]
                else:
                    radius = cfg.default_min_radius
                theta  = (i * angle_increment)
                variable.position = (radius * np.cos(theta), radius * np.sin(theta))
        
        # arrange variables in a grid
        elif cfg.graph_type=="grid": #and cfg.state_dim==1:
            cols = int( np.ceil ( np.sqrt ( len( self.variables ) ) ) )
            for i, variable in enumerate(self.variables):
                row, col = divmod(i, cols)
                variable.position = (col * cfg.grid_spacing, row * cfg.grid_spacing)

        else:
            for variable in self.variables:
                if cfg.use_se2():
                    x, y, _ = se2.to_xytheta(variable.pose)
                    variable.position = (x, y)
                else:
                    variable.position = (variable.mean[0], variable.mean[1])
        
    def arrange_prior_factors(self):
        offset = 300/8
        for prior in self.prior_factors:
            variable  = prior.neighbours[0]
            x         = variable.position[0] + offset
            y         = variable.position[1] - offset
            prior.pos = np.array([x, y])

    # def compute_ground_truth(self):
    #     """ Compute MAP means by batch optimisation. 
    #         If linear, assembles global precision * mean = information matrices, then solves.
    #         If non-linear, Gauss-Newton.  """
    #     num_var     = len(self.variables)
    #     dims        = cfg.state_dim
    #     precision   = np.zeros((num_var*dims, num_var*dims), dtype=float)
    #     information = np.zeros(num_var*dims, dtype=float)

    #     # returns index of slice for variable i
    #     def sl(i):
    #         return slice(i*dims, (i+1)*dims)
        
    #     # add information and precisions to global matrix
    #     for prior in self.prior_factors:
    #         var_idx = prior.neighbours[0].index
    #         precision[sl(var_idx), sl(var_idx)] += prior.precision
    #         information[sl(var_idx)]            += prior.information

    #     # smoothing_precision = (1.0/(cfg.pairwise_sigma**2)) * np.eye(dims)
    #     for factor in self.pairwise_factors:
    #         neighbour_1_idx = factor.neighbours[0].index      # returns indices of pairwise factor's neighbouring variables.
    #         neighbour_2_idx = factor.neighbours[1].index
    #         idx = np.concatenate([np.arange(neighbour_1_idx*dims, (neighbour_1_idx+1)*dims), 
    #                               np.arange(neighbour_2_idx*dims, (neighbour_2_idx+1)*dims)])
    #         precision[np.ix_(idx, idx)] += factor.precision
    #         information[idx]            += factor.information 

    #     # calculate means & assign to variables
    #     positions     = np.linalg.solve(precision, information)
    #     self.gt_means = np.zeros((num_var, dims), dtype=float)
    #     for i in range(num_var):
    #         gt_mean                   = positions[i*dims:(i+1)*dims]
    #         self.gt_means[i,:]        = gt_mean.copy()
    #         self.variables[i].gt_mean = gt_mean.copy()
        
    #     self.calculate_gt_energy()
    #     self.calibrate_error_scale()

    def assemble_global_matrices(self, estimate: Optional[np.ndarray] = None):
        """ Assemble the global precision/information matrices. """
        num_var     = len(self.variables)
        dims        = cfg.state_dim
        precision   = np.zeros((num_var * dims, num_var * dims), dtype=float)
        information = np.zeros(num_var * dims, dtype=float)

        def sl(i):                              # returns index of slice for variable i
            return slice(i*dims, (i+1)*dims)

        for prior in self.prior_factors:
            var_idx = int(prior.neighbours[0].index)
            precision[sl(var_idx), sl(var_idx)] += prior.precision
            information[sl(var_idx)]            += prior.information

        I = np.eye(dims)
        for factor in self.pairwise_factors:
            i   = int(factor.neighbours[0].index)      # returns indices of pairwise factor's neighbouring variables.
            j   = int(factor.neighbours[1].index)
            idx = np.concatenate([np.arange(i*dims, (i+1)*dims), 
                                  np.arange(j*dims, (j+1)*dims)])

            # checks if variables hold same belief (so bearing is undefined)
            coincident = estimate is not None and np.linalg.norm(estimate[sl(j)] - estimate[sl(i)]) < 1e-6

            if estimate is None or cfg.linear_factors or coincident:
                factor_precision   = factor.smoothing_strength * np.block([[I, -I], [-I, I]])
                factor_information = factor_precision @ factor.mean
            else:
                factor_precision, factor_information = factor.linearise_at(estimate[sl(i)], estimate[sl(j)])

            precision[np.ix_(idx, idx)] += factor_precision
            information[idx]            += factor_information 
        return precision, information


    def assemble_global_matrices_se2(self, poses):
        """ Tangent-space normal equations H dx = g about the current pose estimate. """
        num_var, dims = len(self.variables), cfg.state_dim
        H = np.zeros((num_var*dims, num_var*dims))
        g = np.zeros(num_var*dims)
        def sl(i): return slice(i*dims, (i+1)*dims)

        for prior in self.prior_factors:
            i = int(prior.neighbours[0].index)
            residual, J = se2.prior_residual(poses[i], prior.pose)
            H[sl(i), sl(i)] += J.T @ prior.sigma_z_inv @ J
            g[sl(i)]        -= J.T @ prior.sigma_z_inv @ residual

        for factor in self.pairwise_factors:
            i = int(factor.neighbours[0].index)
            j = int(factor.neighbours[1].index)
            if factor.model == "range_bearing":
                residual, J_i, J_j = se2.range_bearing_residual(poses[i], poses[j], factor.measurement)
            else:
                residual, J_i, J_j = se2.pairwise_residual(poses[i], poses[j], factor.measurement)
            idx = np.concatenate([np.arange(i*dims, (i+1)*dims), np.arange(j*dims, (j+1)*dims)])
            J = np.hstack([J_i, J_j])
            H[np.ix_(idx, idx)] += J.T @ factor.sigma_z_inv @ J
            g[idx]              -= J.T @ factor.sigma_z_inv @ residual
        return H, g


    def solve_global_matrices(self, precision: np.ndarray, information: np.ndarray) -> np.ndarray:
        try:
            return np.linalg.solve(precision, information)
        except np.linalg.LinAlgError as error:
            rank = np.linalg.matrix_rank(precision)
            raise np.linalg.LinAlgError(
                f"batch system is rank {rank} of {precision.shape[0]} - graph is under-constrained"
                f"({len(self.prior_factors)} priors, {len(self.pairwise_factors)} pairwise factors)"
            ) from error


    def compute_ground_truth(self, max_iterations: int = 50, tolerance: float = 1e-8):
        """ Compute MAP means by batch optimisation. 
            If linear, assembles global precision * mean = information matrices, then solves.
            If non-linear, Gauss-Newton.  """

        if cfg.use_se2():
            poses = [variable.pose.copy() for variable in self.variables]
            for _ in range(max_iterations):
                H, g  = self.assemble_global_matrices_se2(poses)
                delta = self.solve_global_matrices(H, g)
                poses = [se2.plus(poses[i], delta[i*cfg.state_dim:(i+1)*cfg.state_dim]) for i in range(len(poses))]
                if np.linalg.norm(delta) < tolerance:
                    break

            self.gt_means = np.zeros((len(self.variables), cfg.state_dim), dtype=float)
            for i, variable in enumerate(self.variables):
                variable.gt_pose = poses[i]
                variable.gt_mean = np.asarray(se2.to_xytheta(poses[i]), dtype=float)
                self.gt_means[i, :] = variable.gt_mean
            self.calculate_gt_energy()
            self.calibrate_error_scale()
            return


        num_var     = len(self.variables)
        dims        = cfg.state_dim
        
        def sl(i):                              # returns index of slice for variable i
            return slice(i*dims, (i+1)*dims)

        # 1. Linear solve (the answer when factors are linear, the starting point when they aren't)
        precision, information = self.assemble_global_matrices(estimate=None)
        estimate               = self.solve_global_matrices(precision, information)

        # 2. Gauss-Newton on non-linear graphs
        if not cfg.linear_factors:
            for _ in range(max_iterations):
                precision, information = self.assemble_global_matrices(estimate=estimate)
                new_estimate           = self.solve_global_matrices(precision, information)
                converged    = np.linalg.norm(new_estimate - estimate) < tolerance
                estimate     = new_estimate
                if converged:
                    break

        # calculate means & assign to variables
        self.gt_means = np.zeros((num_var, dims), dtype=float)
        for i in range(num_var):
            self.gt_means[i,:]        = estimate[sl(i)].copy()
            self.variables[i].gt_mean = estimate[sl(i)].copy()
        
        self.calculate_gt_energy()
        self.calibrate_error_scale()

    def calibrate_error_scale(self):
        """ Calibrates the maximum error for variables in grid graphs, so we can colour correctly. """
        if self.variables:
            cfg.grid_error_scale = max( np.linalg.norm(variable.gt_mean) for variable in self.variables )
        else:
            cfg.grid_error_scale = 1.0


    def calculate_energy(self):
        self.energy = 0
        for factor in self.pairwise_factors + self.prior_factors:
            factor.calculate_energy()
            self.energy += factor.energy
    
    def calculate_gt_energy(self):
        self.gt_energy = 0
        for factor in self.pairwise_factors + self.prior_factors:
            factor.calculate_gt_energy()
            self.gt_energy += factor.gt_energy

    def count_messages(self):
        self.messages_sent = 0
        for node in self.variables + self.pairwise_factors + self.prior_factors:
            self.messages_sent += node.messages_sent
        
        self.standard_messages_sent = 0
        for node in self.variables + self.pairwise_factors + self.prior_factors:
            self.standard_messages_sent += len(node.connected_edges) * self.iterations_run
        
    
    def count_bits(self):
        self.bits_sent = 0
        for node in self.variables + self.pairwise_factors + self.prior_factors:
            self.bits_sent += node.bits_sent
        
        self.standard_bits_sent = 0
        for node in self.variables + self.pairwise_factors + self.prior_factors:        
            information_bits_sent    = self.iterations_run * len(node.connected_edges) *  cfg.state_dim       * 64  # counting information bits (assume 64-bit float)
            precision_bits_sent      = self.iterations_run * len(node.connected_edges) * (cfg.state_dim ** 2) * 64  # counting precision bits (assume 64-bit float)
            self.standard_bits_sent += information_bits_sent + precision_bits_sent


    def run_gbp(self, num_iterations: int) -> bool:

        if self.state_dim != cfg.state_dim:
            return False

        # Skip if a previous run_gbp is still in flight (Dash dcc.Interval fires concurrent callbacks
        # under Flask's threaded server). Without this, overlapping calls race on shared graph state.
        got_talking_stick = _run_gbp_lock.acquire(blocking=False)
        if not got_talking_stick:
            return False
        try: 
            self.set_active_window()
            for i in range(num_iterations):
                current_iteration = self.iterations_run + i

                for factor in self.pairwise_factors:
                    if factor.active:
                        factor.linearise()

                if cfg.use_se2():
                    for prior in self.prior_factors:
                        if prior.active:  
                            prior.warp_to_var()

                for variable in self.variables:
                    if variable.active:
                        variable.pass_messages(current_iteration)

                for factor in self.pairwise_factors + self.prior_factors:
                    if factor.active:
                        factor.pass_messages(current_iteration)

                for variable in self.variables:
                    if variable.active:
                        variable.update_belief()

            # print(self.converged)
            self.iterations_run += num_iterations
            self.calculate_energy()
            self.check_convergence()
            self.count_messages()
            self.count_bits()
            self.arrange_pairwise_factors()
            self.arrange_prior_factors()
            self.arrange_variables()
            return True
        finally:
            _run_gbp_lock.release()



    def calculate_value_bounds(self):
        """
        Calculate min/max absolute non-zero values of information and log-precision across all messages and beleifs during GBP convergence
        """

        def update_bounds(precision_array: np.ndarray, information_array: np.ndarray, bounds: dict) -> None:
            """ Update min/max bounds from precision and information arrays """
            
            # -- Precision --
            abs_precision = np.abs(precision_array)
            max_precision = np.max(abs_precision)
            if max_precision > 0:            
                # only select non-zero values for the minimum
                min_precision = np.min(abs_precision[abs_precision > 0])

                if max_precision > bounds["max_precision"]:
                    bounds["max_precision"] = max_precision
                if min_precision < bounds["min_precision"]:
                    bounds["min_precision"] = min_precision
            
            # -- Information --
            abs_information = np.abs(information_array)
            max_information = np.max(abs_information)
            if max_information > 0:          
                # only select non-zero values for the minimum
                min_information = np.min(abs_information[abs_information > 0])

                if max_information > bounds["max_information"]:
                    bounds["max_information"] = max_information
                if min_information < bounds["min_information"]:
                    bounds["min_information"] = min_information
        
        # build a fresh copy of the existing graph
        new_graph                = copy.deepcopy(self)
        new_graph.converged      = False
        new_graph.iterations_run = 0
        
        
        # adjacency  = gm.build_adjacency_from_graph(self)
        # prior_mask = gm.build_prior_mask_from_graph(self)
        # new_graph  = gm.get_graph_from_adj(adjacency, prior_mask, solve=False)

        # reset quantisation to high precision (64-bit)
        cfg.information_exponent_bits = 11
        cfg.information_exponent_bias = 1023
        cfg.information_mantissa_bits = 52
        cfg.precision_exponent_bits   = 11
        cfg.precision_exponent_bias   = 1023
        cfg.precision_mantissa_bits   = 52 
        tmp_precision_frequency       = cfg.precision_frequency
        cfg.precision_frequency       = 1   # always send precision messages

        # initialise bounds (to be instantly overwritten)
        bounds = {
            "min_precision":   np.inf,
            "max_precision":   0.0,
            "min_information": np.inf,
            "max_information": 0.0
        }
        
        while not new_graph.converged and new_graph.iterations_run <= 20:  
            # run one iteration of GBP
            new_graph.run_gbp(1)
            
            # read through edges and variable beliefs to find min/max value
            for variable in new_graph.variables:
                # 1. check variable beliefs
                update_bounds(variable.precision, variable.information, bounds)
                          
                # 2. check all edge messages
                for edge in variable.connected_edges:
                    # 2.1 check inbound messages
                    information_in, precision_in = mp.unpack_message(edge, to_var=True)
                    update_bounds(precision_in, information_in, bounds)
                    
                    # 2.2 check outbound messages
                    information_out, precision_out = mp.unpack_message(edge, to_var=False)
                    update_bounds(precision_out, information_out, bounds)
        
        # store in config
        cfg.min_precision_val   = bounds["min_precision"]
        cfg.max_precision_val   = bounds["max_precision"]
        cfg.min_information_val = bounds["min_information"]
        cfg.max_information_val = bounds["max_information"]
        
        # restore original precision frequency
        cfg.precision_frequency = tmp_precision_frequency

    def set_active_window(self, window: int = None):
        """ Deactivate factors whose newest variable has fallen out of the window. """

        window = cfg.active_window if window is None else window

        if not window or window <= 0:
            for factor in self.pairwise_factors + self.prior_factors:
                factor.active = True
            for variable in self.variables:
                variable.active = True
            return

        newest = max((var.time_index for var in self.variables), default=0)
        cutoff = newest - window

        for variable in self.variables:
            variable.active = variable.is_landmark or variable.time_index > cutoff
        for factor in self.pairwise_factors:
            factor.active = any(var.active and not var.is_landmark for var in factor.neighbours)
        for prior in self.prior_factors:
            prior.active = prior.neighbours[0].active