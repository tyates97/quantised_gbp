# global classes
from __future__  import annotations
from dataclasses import dataclass, field
from typing      import Optional, List, TYPE_CHECKING

# global libraries
import numpy         as np
import config        as cfg

# relative classes - only import sibling classes for type checking (avoids circular import issues at runtime)
if TYPE_CHECKING:
    from .variable    import Variable
    from .edge        import Edge

# relative libraries
from quantisation import distortion as d
from quantisation import message_packing as mp
import graph.se2  as se2

# local variables
rng = np.random.default_rng(seed=cfg.seed)

################### HELPER FUNCTIONS ####################

def _wrap(angle: float) -> float:
    """ Wrap an angle to the range [-pi, pi]. """
    return (angle + np.pi) % (2 * np.pi) - np.pi           # add and subtract pi to wrap in range [-pi, pi]

################### CLASSES #############################

@dataclass(slots=True)
class PriorFactor:
    neighbours:         List[Variable]
    mean:               np.ndarray  = field(default_factory=lambda: np.ones(cfg.state_dim))
    variance:           np.ndarray  = field(default_factory=lambda: np.ones((cfg.state_dim, cfg.state_dim)))
    pose:               np.ndarray  = field(default_factory=lambda: np.eye(3))  
    sigma_z_inv:        np.ndarray  = field(init=False)
    information:        np.ndarray  = field(init=False)
    precision:          np.ndarray  = field(init=False)
    kind:               str         = "prior"
    id:                 str         = None
    pos:                Optional[np.ndarray] = None
    connected_edges:    List[Edge]  = field(default_factory=list)       
    
    # book keeping
    energy:             float       = None
    gt_energy:          float       = 0.0
    messages_sent:      int         = 0
    bits_sent:          int         = 0
    active:             bool        = True

    def __post_init__(self):
        self.id = f"f_{self.neighbours[0].id}"
        self.precision = np.linalg.inv(self.variance)
        self.information = self.precision @ self.mean
        if cfg.use_se2():
            self.sigma_z_inv = np.linalg.inv(self.variance)

    def warp_to_var(self):
        """ Warp the prior's tangent space to the neighbour's current pose """
        if not cfg.use_se2():
            return
        residual, J      = se2.prior_residual(self.neighbours[0].pose, self.pose)
        self.precision   =  J.T @ self.sigma_z_inv @ J
        self.information = -J.T @ self.sigma_z_inv @ residual

    def calculate_energy(self):
        if cfg.use_se2():
            residual = se2.prior_residual(self.neighbours[0].pose, self.pose)[0]
            self.energy = 0.5 * residual @ self.sigma_z_inv @ residual
            return
        
        neighbour_mean = self.neighbours[0].mean
        diff           = neighbour_mean - self.mean
        self.energy    = 0.5*(diff.T @ self.precision @ diff)

    def calculate_gt_energy(self):
        if cfg.use_se2():
            residual = se2.prior_residual(self.neighbours[0].gt_pose, self.pose)[0]
            self.gt_energy = 0.5 * residual @ self.sigma_z_inv @ residual
            return

        gt_mean       = self.neighbours[0].gt_mean
        diff          = gt_mean - self.mean
        self.gt_energy= 0.5*(diff.T @ self.precision @ diff)
    
    def to_element(self) -> dict:
        element = {"data": 
                   {"id"  : self.id, 
                    "type": "fac", 
                    "kind": self.kind}
                }
        x , y               = self.pos[0], self.pos[1]; 
        element["position"] = {"x": float(x), "y": float(y)}
        return element
    
    def pass_messages(self, current_iteration: int):
        # pack up messages
        target_edge     = self.connected_edges[0]
        if target_edge.use_var_prediction:
            old_eta_to_var_warped, old_lambda_to_var_warped = target_edge.warp_to_node(target_edge.old_eta_to_var, target_edge.old_lambda_to_var, to_var=True)
            old_information = old_eta_to_var_warped
            old_precision   = old_lambda_to_var_warped
        else:
            old_information, old_precision = mp.unpack_message(target_edge, to_var=True)
        target_edge.updated_in_last_iteration = False

        # store the new message on the edge (if should_send) and count bits
        if cfg.event_driven:
            should_send = d.should_send(self.information, self.precision, old_information, old_precision)
        else:
            should_send = True

        bits_this_message = 0
                
        if should_send:
            eta_string, lambda_string = mp.pack_message(self.information, self.precision, target_edge, to_var=True)
            
            target_edge.new_mu_bits_to_var = eta_string
            target_edge.new_lambda_bits_to_var   = lambda_string
            
            bits_this_message += mp.count_bits(target_edge.new_mu_bits_to_var)
            bits_this_message += mp.count_bits(target_edge.new_lambda_bits_to_var)

        # book keeping
        if bits_this_message > 0:
            self.messages_sent    += 1
            self.bits_sent        += bits_this_message
            target_edge.bits_sent += bits_this_message
            target_edge.updated_in_last_iteration = True
            target_edge.has_new_message_to_var    = True


@dataclass(slots=True)
class PairwiseFactor:
    neighbours:             List[Variable]                                  # list of connected variables
    relative_mean:          Optional[np.ndarray] = None                     # expected x2 - x1. None = same value (smoothing)
    kind:                   str        = "pairwise"
    model:                  str        = "between"                          # "between" | "range_bearing"
    id:                     str        = None
    information:            np.ndarray = field(init=False)
    precision:              np.ndarray = field(init=False)
    mean:                   np.ndarray = field(init=False)
    variance:               np.ndarray = field(init=False)
    connected_edges:        List[Edge] = field(default_factory=list)
    pos:                    Optional[np.ndarray] = None

    # non-linear factor parameters
    smoothing_strength:     float      = field(init=False)
    target_range:           float      = field(init=False)           # expected, measured value
    target_bearing:         float      = field(init=False)           # expected, measured bearing (world frame, rad)
    sigma_z_inv:            np.ndarray = field(init=False)           # 2x2 measurement precision
    linearisation_eta:      np.ndarray = field(init=False)           # neighbour beliefs at last linearisation
    linearisation_lambda:   np.ndarray = field(init=False)
    linearisation_pose:     np.ndarray = field(init=False)           # shape (2, 3, 3)
    measurement:            np.ndarray = field(init=False)           # SE(2) relative-pose measurement z
    is_linearised:          bool       = False
    
    # book-keeping    
    energy:                 float      = 0.0
    gt_energy:              float      = 0.0
    messages_sent:          int        = 0
    bits_sent:              int        = 0
    active:                 bool       = True

    def __post_init__(self):
        self.id             = f"f_{self.neighbours[0].id}_{self.neighbours[1].id}"

        displacement        = self.relative_mean if self.relative_mean is not None else np.zeros(cfg.state_dim)
        self.mean           = np.concatenate([np.zeros(cfg.state_dim), displacement])
        jitter              = cfg.rng.uniform(low=0.9, high=1.1)        # small random noise
        self.smoothing_strength = (1.0/cfg.pairwise_sigma**2) * jitter      # if linear factors

        if cfg.use_se2():
            displacement_se2 = displacement
            self.measurement = se2.from_xytheta(*displacement_se2)
            self.sigma_z_inv = jitter * np.diag([1.0/cfg.pairwise_sigma**2,
                                                 1.0/cfg.pairwise_sigma**2,
                                                 1.0/cfg.odometry_theta_sigma**2])
            self.linearise()
            self.variance    = np.linalg.pinv(self.precision)
            return

        # range-bearing measurement (2D only)
        self.target_range   = np.linalg.norm(displacement)
        self.target_bearing = np.arctan2(displacement[1], displacement[0]) if cfg.state_dim>= 2 else 0.0
        self.sigma_z_inv    = jitter * np.diag([1.0/cfg.range_sigma**2, 1.0/cfg.bearing_sigma**2])

        self.linearisation_eta    = np.zeros((2, cfg.state_dim))
        self.linearisation_lambda = np.zeros((2, cfg.state_dim, cfg.state_dim))
        self.is_linearised        = False

        if cfg.linear_factors:
            I = np.eye(cfg.state_dim)
            self.precision   = self.smoothing_strength * np.block([[I, -I], [-I, I]])
            self.information = self.precision @ self.mean
        else:
            self.linearise()

        self.variance   = np.linalg.pinv(self.precision)

    def _predict(self, x_i: np.ndarray, x_j: np.ndarray) -> np.ndarray:
        """ return h(x) = (range, world-frame bearing) prediction, and its 2 x (2*state_dim) jacobian. """
        diff    = x_j - x_i                         
        range   = np.linalg.norm(diff)                                             # observed range between neighbours
        bearing = np.arctan2(diff[1], diff[0]) if cfg.state_dim >= 2 else 0.0      # observed bearing between neighbours        
        u       = diff / max(range, 1e-9)                                          # u = normalised diff between neighbours (d(range)/dv = u)

        n       = np.zeros(cfg.state_dim)
        if cfg.state_dim >= 2:
            n[:2] = np.array([-diff[1], diff[0]]) / max(range, 1e-9)**2              # n = d(bearing) / dv

        h       = np.array([range, bearing])                                       # h = (range, world-frame bearing) prediction
        J       = np.vstack([np.concatenate([-u, u]), 
                             np.concatenate([-n, n])])                             # J = Jacobian of a range-bearing measurement. vstack makes it a matrix, so can be transposed.
        return h, J


    def _residual(self, x_i: np.ndarray, x_j: np.ndarray) -> np.ndarray:
        """ Return the residual vector for a range_bearing measurement. """
        h, _ = self._predict(x_i, x_j)
        return np.array([      self.target_range   - h[0], 
                         _wrap(self.target_bearing - h[1])])
    

    def linearise_at(self, x_i: np.ndarray, x_j: np.ndarray):
        """ Returns (precision, information) for this factor linearised about (x_i, x_j). """
        _, J     =   self._predict(x_i, x_j)
        residual =  self._residual(x_i, x_j)
        x0       = np.concatenate([x_i, x_j])
        b        = (J @ x0) + residual

        precision   =  J.T @ self.sigma_z_inv @ J                # equation for precision
        information = (J.T @ self.sigma_z_inv @ b).flatten()
        return precision, information

    def _store_linearisation_point(self):
        """ Remember the neighbour beleifs this factor was linearised about. """
        self.linearisation_eta    = np.stack([neighbour.information for neighbour in self.neighbours])
        self.linearisation_lambda = np.stack([neighbour.precision   for neighbour in self.neighbours])
        self.linearisation_pose   = np.stack([neighbour.pose        for neighbour in self.neighbours]) if cfg.use_se2() else None
        self.is_linearised        = True

    def _needs_linearisation(self) -> bool:
        """  True if either neighbour's belief has moved further than the event-driven threshold """
        if not self.is_linearised:
            return True

        if cfg.use_se2():
            return any(np.linalg.norm(se2.minus(neighbour.pose, self.linearisation_pose[n])) > cfg.relinearisation_tolerance for n, neighbour in enumerate(self.neighbours))

        return any(
            d.should_send(neighbour.information, neighbour.precision,
                          self.linearisation_eta[n], self.linearisation_lambda[n],
                          msg_tolerance=cfg.msg_tolerance)
            for n, neighbour, in enumerate(self.neighbours)
        )

    def linearise(self):
        """ Linearise the non-linear factor about the neighbours' current means. """
        if cfg.use_se2():
            if not self._needs_linearisation():
                return
            x_i, x_j           = self.neighbours[0].pose, self.neighbours[1].pose
            if self.model == "range_bearing":
                residual, J_i, J_j = se2.range_bearing_residual(x_i, x_j, self.measurement)
            else:
                residual, J_i, J_j = se2.pairwise_residual(x_i, x_j, self.measurement)
            J                  = np.hstack([J_i, J_j])
            self.precision     =  J.T @ self.sigma_z_inv @ J
            self.information   = -J.T @ self.sigma_z_inv @ residual
            self._store_linearisation_point()
            return

        if cfg.linear_factors:
            return

        x_i, x_j = self.neighbours[0].mean, self.neighbours[1].mean
        no_info  = not (self.neighbours[0].has_received_message and self.neighbours[1].has_received_message)

        # if beliefs are identical, or not initialised, fall back to smoothing
        separation = np.linalg.norm(x_j - x_i)
        degenerate = (self.target_range < cfg.min_linearisation_range) or (separation < cfg.min_linearisation_range)    # makes sure bearing jacobian doesn't blow up
        if no_info or degenerate:
            I                  = np.eye(cfg.state_dim)
            self.precision     = self.smoothing_strength * np.block([[I, -I], [-I, I]])
            self.information   = self.precision @ self.mean
            self.is_linearised = False
            return

        if not self._needs_linearisation():
            return

        self.precision, self.information = self.linearise_at(x_i, x_j)
        self._store_linearisation_point()

    def calculate_energy(self):
        if cfg.use_se2():
            if self.model == "range_bearing":
                residual = se2.range_bearing_residual(self.neighbours[0].pose, self.neighbours[1].pose, self.measurement)[0]
            else:
                residual = se2.pairwise_residual(self.neighbours[0].pose, self.neighbours[1].pose, self.measurement)[0]
            self.energy = 0.5 * residual @ self.sigma_z_inv @ residual
            return

        if cfg.linear_factors:
            mean_0         = self.neighbours[0].mean
            mean_1         = self.neighbours[1].mean
            variable_means = np.concatenate([mean_0, mean_1])   # stack the vectors into one combined vector
            diff           = variable_means - self.mean
            self.energy    = 0.5*(diff.T @ self.precision @ diff)
        else:
            residual    = self._residual(self.neighbours[0].mean, self.neighbours[1].mean)
            self.energy = 0.5 * residual @ self.sigma_z_inv @ residual

    def calculate_gt_energy(self):
        if cfg.use_se2():
            if self.model == "range_bearing":
                residual = se2.range_bearing_residual(self.neighbours[0].gt_pose, self.neighbours[1].gt_pose, self.measurement)[0]
            else:
                residual = se2.pairwise_residual(self.neighbours[0].gt_pose, self.neighbours[1].gt_pose, self.measurement)[0]
            self.gt_energy = 0.5 * residual @ self.sigma_z_inv @ residual
            return

        if cfg.linear_factors:
            gt_mean_0      = self.neighbours[0].gt_mean
            gt_mean_1      = self.neighbours[1].gt_mean
            variable_means = np.concatenate([gt_mean_0, gt_mean_1])     # stack the vectors into one combined vector
            diff           = variable_means - self.mean
            self.gt_energy = 0.5*(diff.T @ self.precision @ diff)
        else:
            residual       = self._residual(self.neighbours[0].gt_mean, self.neighbours[1].gt_mean)
            self.gt_energy = 0.5 * residual @ self.sigma_z_inv @ residual

    def to_element(self) -> dict:
        element = {"data": 
                   {"id": self.id, 
                    "type": "fac", 
                    "kind": self.kind}
                }
        x,y = self.pos[0], self.pos[1]
        element["position"] = {"x": float(x), "y": float(y)}
        return element
    
    def pass_messages(self, current_iteration):
        neighbours = len(self.neighbours)
        dims = cfg.state_dim
        
        precision_in   = np.zeros((neighbours*dims, neighbours*dims), dtype=float)
        information_in = np.zeros(neighbours*dims, dtype=float)
        heard = [edge.has_new_message_to_factor or edge.use_factor_prediction for edge in self.connected_edges]
        for n, edge in enumerate(self.connected_edges):
            if edge.has_new_message_to_factor:
                info_n, prec_n = mp.unpack_message(edge, to_var=False)
                edge.update_prediction(info_n, prec_n, to_var=False)
                edge.has_new_message_to_factor = False
                edge.use_factor_prediction     = True
            elif edge.use_factor_prediction:
                old_eta_to_factor_warped, old_lambda_to_factor_warped = edge.warp_to_node(edge.old_eta_to_factor, edge.old_lambda_to_factor, to_var=False)
                info_n = old_eta_to_factor_warped
                prec_n = old_lambda_to_factor_warped
            else:
                info_n = np.zeros(dims)
                prec_n = np.zeros((dims, dims))

            information_in[n*dims:(n+1)*dims]                   = info_n
            precision_in[n*dims:(n+1)*dims, n*dims:(n+1)*dims]  = prec_n

        for i, target_edge in enumerate(self.connected_edges):
            # reset book keeping
            target_edge.updated_in_last_iteration = False

            # nothing to send until another neighbour has spoken: the marginal is exactly zero, only round-off survives
            if not any(heard[k] for k in range(neighbours) if k != i):
                continue

            # Add information and precisions of all other edges
            information_others              = information_in.copy()
            information_others[i*dims:(i+1)*dims] = 0.0
            information_combined            = self.information + information_others

            precision_others                = precision_in.copy()
            precision_others[i*dims:(i+1)*dims,i*dims:(i+1)*dims] = 0.0
            precision_combined              = self.precision + precision_others

            # Reorder to put variable of interest at top
            order       = [i] + [k for k in range(neighbours) if k != i]                  # make an ordering where the target index i is first, then all other indices
            perm        = np.concatenate([np.arange(i*dims, (i+1)*dims) for i in order])  # expand ordering into row/column indices for a block matrix. 1D array of integer indices
            precision   = precision_combined[perm][:,perm]                                # reorder rows/columns of precision matrix
            information = information_combined[perm]                                      # reorder rows/columns of information matrix

            # Define blocks for marginalisation equation
            information_a   = information[0:dims]
            information_b   = information[dims:]
            precision_aa    = precision[0:dims,0:dims]
            precision_ab    = precision[0:dims , dims:]
            precision_ba    = precision[dims:, 0:dims]
            precision_bb    = precision[dims:, dims:]
            inv_bb          = np.linalg.pinv(precision_bb)

            # Marginalise for variable of interest
            information_out = information_a  -  precision_ab @ inv_bb @ information_b
            precision_out   = precision_aa   -  precision_ab @ inv_bb @ precision_ba

            # skip sending zero-information messages if no messages received yet
            if np.allclose(information_out, 0.0) and np.allclose(precision_out, 0.0):
                continue

            # Send new messages (if kl divergence above threshold)
            if target_edge.use_var_prediction:
                old_eta_to_var_warped, old_lambda_to_var_warped = target_edge.warp_to_node(target_edge.old_eta_to_var, target_edge.old_lambda_to_var, to_var=True)
                old_information = old_eta_to_var_warped
                old_precision   = old_lambda_to_var_warped
            else:
                old_information, old_precision = mp.unpack_message(target_edge, to_var=True)

            if cfg.message_damping > 0.0 and target_edge.use_var_prediction:
                information_out = (1.0 - cfg.message_damping) * information_out + cfg.message_damping * old_information
                precision_out   = (1.0 - cfg.message_damping) * precision_out   + cfg.message_damping * old_precision
            
            if cfg.event_driven:
                should_send = d.should_send(information_out, precision_out, old_information, old_precision)
            else:
                should_send = True

            bits_this_message = 0

            if should_send:
                target_edge.new_mu_bits_to_var, target_edge.new_lambda_bits_to_var = mp.pack_message(information_out, precision_out, target_edge, to_var=True)
                bits_this_message += mp.count_bits(target_edge.new_mu_bits_to_var)
                bits_this_message += mp.count_bits(target_edge.new_lambda_bits_to_var)

            # book keeping
            if bits_this_message > 0:
                self.messages_sent    += 1
                self.bits_sent        += bits_this_message
                target_edge.bits_sent += bits_this_message
                target_edge.updated_in_last_iteration = True
                target_edge.has_new_message_to_var    = True
