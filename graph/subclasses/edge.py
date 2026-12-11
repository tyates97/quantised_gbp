# global classes
from __future__  import annotations
from dataclasses import dataclass, field
from typing      import TYPE_CHECKING, Tuple

# global  libraries
import numpy         as np
import config        as cfg
from scipy.stats     import laplace, norm
from scipy.special   import ndtr

# relative classes - only import sibling classes for type checking (avoids circular import issues at runtime)
if TYPE_CHECKING:
    from .variable   import Variable
    from .factors    import PriorFactor, PairwiseFactor

import graph.se2 as se2


@dataclass(slots=True)
class Edge:
    var_neighbour:              Variable
    factor_neighbour:           PriorFactor|PairwiseFactor
    id:                         str   = field(init=False)
    
    # parameters going to variable
    new_mu_bits_to_var:             np.ndarray  = field(default_factory=lambda: np.array([""] * cfg.state_dim, dtype=object))
    new_lambda_bits_to_var:         np.ndarray  = field(default_factory=lambda: np.array([""] * (cfg.state_dim*(cfg.state_dim+1)//2), dtype=object))
    old_eta_to_var:                 np.ndarray  = field(default_factory=lambda: np.empty(cfg.state_dim, dtype=float))
    old_lambda_to_var:              np.ndarray  = field(default_factory=lambda: np.empty((cfg.state_dim, cfg.state_dim), dtype=float))
    old_lambda_residual_to_var:     np.ndarray  = field(default_factory=lambda: np.empty((cfg.state_dim, cfg.state_dim), dtype=float))
    old_mu_to_var:                  np.ndarray  = field(default_factory=lambda: np.empty(cfg.state_dim, dtype=float))
    old_mu_residual_to_var:         np.ndarray  = field(default_factory=lambda: np.empty(cfg.state_dim, dtype=float))

    # parameters going to factor
    new_mu_bits_to_factor:          np.ndarray  = field(default_factory=lambda: np.array([""] * cfg.state_dim, dtype=object))
    new_lambda_bits_to_factor:      np.ndarray  = field(default_factory=lambda: np.array([""] * (cfg.state_dim*(cfg.state_dim+1)//2), dtype=object))
    old_eta_to_factor:              np.ndarray  = field(default_factory=lambda: np.empty(cfg.state_dim, dtype=float))
    old_lambda_to_factor:           np.ndarray  = field(default_factory=lambda: np.empty((cfg.state_dim, cfg.state_dim), dtype=float))
    old_lambda_residual_to_factor:  np.ndarray  = field(default_factory=lambda: np.empty((cfg.state_dim, cfg.state_dim), dtype=float))
    old_mu_to_factor:               np.ndarray  = field(default_factory=lambda: np.empty(cfg.state_dim, dtype=float))
    old_mu_residual_to_factor:      np.ndarray  = field(default_factory=lambda: np.empty(cfg.state_dim, dtype=float))

    # Cached cdf(0) of the predicted λ distribution
    # precision_zero_cdf_to_var:           np.ndarray = field(default_factory=lambda: np.zeros(cfg.state_dim * (cfg.state_dim + 1) // 2))
    # precision_zero_cdf_to_factor:        np.ndarray = field(default_factory=lambda: np.zeros(cfg.state_dim * (cfg.state_dim + 1) // 2))

    # poses that the two endpoints believe the edge is expressed about
    base_pose_to_var:               np.ndarray = field(default_factory=lambda: np.eye(3))       
    base_pose_to_factor:            np.ndarray = field(default_factory=lambda: np.eye(3))

    # book keeping
    use_var_prediction:             bool  = False    # for initialisation
    use_factor_prediction:          bool  = False
    updated_in_last_iteration:      bool  = False    # for visualisation
    has_new_message_to_var:         bool  = False    # for prediction updates
    has_new_message_to_factor:      bool  = False
    is_radio:                       bool  = False    # crosses robots, so bits go over the air
    bits_sent:                      int   = 0 
    
    def __post_init__(self):
        # import pack_message (imported here to avoid circular import issues)
        from quantisation.message_packing import pack_message
        
        # ensure id always reflects var-factor order
        self.id = f"{self.var_neighbour.id}-{self.factor_neighbour.id}"

        # initialise edge messages
        dims = cfg.state_dim
        zeros_info              = np.zeros(dims)
        zeros_prec              = np.zeros((dims, dims))

        initial_eta             = np.full(dims, (cfg.max_prior_eta + cfg.min_prior_eta) / 2.0)
        initial_lambda          = ((cfg.max_prior_lambda + cfg.min_prior_lambda) / 2.0) * np.eye(dims)
        initial_lambda_residual = (cfg.max_prior_lambda - cfg.min_prior_lambda) * np.eye(dims)

        if cfg.use_se2():
            initial_mu          = np.zeros(dims)
            initial_mu_residual = np.array([cfg.odometry_step_length, cfg.odometry_step_length, cfg.max_tangent_theta / 4.0])   # messages are tangent steps about the base pose
            initial_lambda      = np.diag(1.0 / initial_mu_residual**2)
        else:
            initial_mu              = np.full(dims, (cfg.default_max_radius + cfg.default_min_radius) / 2.0)
            initial_mu_residual     = np.full(dims, cfg.default_max_radius - cfg.default_min_radius)
            initial_lambda          = np.eye(dims) / cfg.pairwise_sigma ** 2

        initial_eta             = np.full(dims, (cfg.max_prior_eta + cfg.min_prior_eta) / 2.0)       
        initial_lambda_residual = initial_lambda.copy()

        self.old_eta_to_var,             self.old_eta_to_factor             = initial_eta, initial_eta
        self.old_lambda_to_var,          self.old_lambda_to_factor          = initial_lambda, initial_lambda
        self.old_lambda_residual_to_var, self.old_lambda_residual_to_factor = initial_lambda_residual, initial_lambda_residual
        self.old_mu_to_var,              self.old_mu_to_factor              = initial_mu, initial_mu
        self.old_mu_residual_to_var,     self.old_mu_residual_to_factor     = initial_mu_residual, initial_mu_residual

        # populate the precision_zero_cdf cache (needs old_lambda_* and old_lambda_residual_* to be set first)
        # self.recompute_precision_zero_cdf(to_var=True)
        # self.recompute_precision_zero_cdf(to_var=False)

        self.new_mu_bits_to_var,        self.new_lambda_bits_to_var         = pack_message(zeros_info, zeros_prec, self, True)
        self.new_mu_bits_to_factor,     self.new_lambda_bits_to_factor      = pack_message(zeros_info, zeros_prec, self, False)

    # def recompute_precision_zero_cdf(self, to_var: bool):
    #     """ Refresh the cached cdf(0) of each predicted whitened-Precision entry distribution. 
    #         Only diagonal entries are constrained positive, so off-diagonals get 0.0. """
    #     import quantisation.whitening  as w
    #     import quantisation.triangular as t

    #     if to_var:
    #         predicted_lambda = self.old_lambda_to_var
    #         residual_lambda  = self.old_lambda_residual_to_var
    #     else:
    #         predicted_lambda = self.old_lambda_to_factor
    #         residual_lambda  = self.old_lambda_residual_to_factor

    #     # predicted_L  = w.cholesky_pd(predicted_lambda)
    #     # residual_L   = w.cholesky_pd( w.clamp_for_pd( np.abs(residual_lambda) + cfg.min_chol_scale * np.eye(cfg.state_dim)))  # clamp off diagonals, then ensure positive definiteness

    #     # predicted_values = t.flatten_lower(predicted_L)
    #     # predicted_scales = np.maximum( np.abs( t.flatten_lower(residual_L) ), cfg.min_chol_scale)
    #     L_prev = w.cholesky_pd(predicted_lambda)
    #     predicted_values, predicted_scales = w.predicted_precision(L_prev, predicted_lambda, residual_lambda)

    #     cdf_values   = np.zeros( len(predicted_values) )
    #     for index, (row, col) in enumerate(t.tril_indices(cfg.state_dim)):
    #         if row == col: # diagonal
    #             z_value = (0.0 - predicted_values[index]) / predicted_scales[index]
    #             if cfg.prediction_distribution == "gaussian":
    #                 cdf_values[index] = ndtr(z_value)
    #             else:
    #                 cdf_values[index] = 0.5 * np.exp(z_value) if z_value < 0 else 1 - 0.5 * np.exp(-z_value) # Laplacian

    #     if to_var:
    #         self.precision_zero_cdf_to_var = cdf_values
    #     else:
    #         self.precision_zero_cdf_to_factor = cdf_values

    def warp_to_node(self, information: np.ndarray, precision: np.ndarray, to_var: bool):
        """ Warp a message from this edge's reference frame to the variable's local frame. """
        if not cfg.use_se2():
            return information, precision
        base = self.base_pose_to_var if to_var else self.base_pose_to_factor
        return se2.warp_gaussian(information, precision, base, self.var_neighbour.pose)

    def warp_to_edge(self, information: np.ndarray, precision: np.ndarray, to_var: bool):
        """ Warp a message from the variable's local frame to this edge's reference frame. """
        if not cfg.use_se2():
            return information, precision
        base = self.base_pose_to_var if to_var else self.base_pose_to_factor
        return se2.warp_gaussian(information, precision, self.var_neighbour.pose, base)


    def to_element(self) -> dict:
        return {"data": 
                {"source": self.var_neighbour.id, 
                 "target": self.factor_neighbour.id, 
                 "id":     self.id
                }
            }
    
    def update_prediction(self, new_information: np.ndarray, new_precision: np.ndarray, to_var: bool): # update edge's prediction of eta and lambda based on latest message
        if cfg.freeze_predictions:
            pass
        else:
            # skip updates based on zero or low-rank precision messages (e.g. initialisation)
            # if np.linalg.matrix_rank(new_precision) < cfg.state_dim or np.any(np.diag(new_precision) <= 0.0):
            if np.any(np.diag(new_precision) < 0.0) or not np.any(new_precision):
                return  

            if cfg.use_se2():
                # new_information, new_precision = self.warp_to_node(new_information, new_precision, to_var=False)
                # base = self.base_pose_to_var if to_var else self.base_pose_to_factor
                tau  = np.linalg.pinv(new_precision) @ new_information
                new_base = se2.plus(self.var_neighbour.pose, tau)
                new_information, new_precision = se2.warp_gaussian(new_information, new_precision, self.var_neighbour.pose, new_base)

                if to_var:
                    self.base_pose_to_var           = new_base
                    self.old_mu_residual_to_var     = np.maximum( np.abs(tau), cfg.min_lambda_scale)
                else:
                    self.base_pose_to_factor        = new_base
                    self.old_mu_residual_to_factor  = np.maximum( np.abs(tau), cfg.min_lambda_scale)

            new_mu = np.linalg.pinv(new_precision) @ new_information

            if to_var:
                self.old_lambda_residual_to_var = np.maximum( np.abs(new_precision - self.old_lambda_to_var), 0.1*new_precision)
                if not cfg.use_se2():             self.old_mu_residual_to_var = np.maximum( np.abs(new_mu        - self.old_mu_to_var),     0.1*np.abs(new_mu))
                self.old_lambda_to_var          = new_precision
                self.old_eta_to_var             = new_information
                self.old_mu_to_var              = new_mu
                
            else:
                self.old_lambda_residual_to_factor = np.maximum( np.abs(new_precision - self.old_lambda_to_factor), 0.1*new_precision)
                if not cfg.use_se2():                self.old_mu_residual_to_factor = np.maximum( np.abs(new_mu        - self.old_mu_to_factor),     0.1*np.abs(new_mu))
                self.old_lambda_to_factor          = new_precision
                self.old_eta_to_factor             = new_information
                self.old_mu_to_factor              = new_mu
                

            # self.recompute_precision_zero_cdf(to_var=to_var)
        
    def plot_predictions(self, to_var: bool, num_points: int = 1000, k: float = 4.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (mu_x, mu_y, lambda_x, lambda_y). x-windows centre on the current
        predictive mean with width k*scale so the plot zooms in as predictions sharpen."""

        # Before any real message has been received, the decoder treats the predictive as
        # uniform over [min_prior, max_prior] (see decode_from_entropy_bitstrings).
        if (to_var and not self.use_var_prediction) or (not to_var and not self.use_factor_prediction):
            mu_x     = np.linspace(cfg.default_min_radius, cfg.default_max_radius, num_points)
            lambda_x = np.linspace(cfg.min_prior_lambda,   cfg.max_prior_lambda,   num_points)
            mu_y     = np.full_like(mu_x,     1.0 / (cfg.default_max_radius - cfg.default_min_radius))
            lambda_y = np.full_like(lambda_x, 1.0 / (cfg.max_prior_lambda   - cfg.min_prior_lambda))
            return mu_x, mu_y, lambda_x, lambda_y

        if to_var:
            old_mu              = self.old_mu_to_var[0]
            old_mu_residual     = self.old_mu_residual_to_var[0]
            old_lambda          = self.old_lambda_to_var[0][0]
            old_lambda_residual = self.old_lambda_residual_to_var[0][0]
        else:
            old_mu              = self.old_mu_to_factor[0]
            old_mu_residual     = self.old_mu_residual_to_factor[0]
            old_lambda          = self.old_lambda_to_factor[0][0]
            old_lambda_residual = self.old_lambda_residual_to_factor[0][0]

        predicted_mu_mean      = old_mu
        predicted_mu_scale     = np.abs(old_mu_residual)
        predicted_lambda_mean  = old_lambda
        predicted_lambda_scale = np.abs(old_lambda_residual)

        mu_x     = np.linspace(predicted_mu_mean - k * predicted_mu_scale, predicted_mu_mean + k * predicted_mu_scale, num_points)
        lambda_x = np.linspace(
            max(predicted_lambda_mean - k * predicted_lambda_scale, cfg.min_prior_lambda),
            predicted_lambda_mean + k * predicted_lambda_scale,
            num_points,
        )

        distribution = norm if cfg.prediction_distribution == "gaussian" else laplace
        mu_y     = distribution.pdf(mu_x,     loc=predicted_mu_mean,     scale=predicted_mu_scale)
        lambda_y = distribution.pdf(lambda_x, loc=predicted_lambda_mean, scale=predicted_lambda_scale)

        # Renormalise so curves sum to 1 (np.trapz takes integral by trapezoidal rule).
        mu_y     = mu_y     / np.trapz(mu_y,     mu_x)
        lambda_y = lambda_y / np.trapz(lambda_y, lambda_x)

        return mu_x, mu_y, lambda_x, lambda_y
