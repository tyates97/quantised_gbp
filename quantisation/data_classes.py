# global imports
import numpy as np
from scipy.stats    import laplace, norm, cauchy, t as student_t
# from scipy.linalg   import solve_triangular
from scipy.special import ndtr, ndtri, stdtr, stdtrit
from dataclasses import dataclass, field

# local imports
import config as cfg
import quantisation.whitening  as w
import quantisation.triangular as t

### 0. Lookups
DISTRIBUTIONS = {
    "gaussian": norm,
    "laplacian": laplace,
    "cauchy": cauchy,
    "student-t": student_t,
    # "double-pareto": None
}

_CDF_CLAMP = 1e-12
_Z_CLAMP   = 1e12

def student_t_cdf(z_value: float) -> float:
    """ CDF of the student-t with cfg.student_t_dof degrees of freedom. """
    dof = cfg.student_t_dof
    if not np.isfinite(dof):
        return ndtr(z_value)
    if dof == 1.0:
        return 0.5 + np.arctan(z_value) / np.pi
    return stdtr(dof, z_value)

def student_t_ppf(cdf_value: float) -> float:
    """ Inverse of the student_t_cdf. Clamped so a heavy tail can't overflow the unwhitened message. """
    dof = cfg.student_t_dof
    cdf_value = min(max(cdf_value, _CDF_CLAMP), 1.0 - _CDF_CLAMP)
    if not np.isfinite(dof):
        return ndtri(cdf_value)
    if dof == 1.0:
        return np.tan(np.pi * (cdf_value - 0.5))
    return float( np.clip( stdtrit(dof, cdf_value), -_Z_CLAMP, _Z_CLAMP) )

def unit_scale() -> float:
    """ Scale parameter of hte active family whose standard deviation is 1.0. """
    if cfg.prediction_distribution == "gaussian":
        return 1.0
    elif cfg.prediction_distribution == "laplacian":
        return np.sqrt(2.0)
    elif cfg.prediction_distribution == "student-t":
        dof = cfg.student_t_dof
        if not np.isfinite(dof):
            return 1.0
        return float(np.sqrt((dof - 2.0) / dof)) if dof > 2.0 else 1.0
    return 1.0                                                          # cauchy

### 1. Classes
@dataclass(slots=True)
class ScalarParam:
    # --- predictive half: sender and receiver know these ---
    predicted_value: float
    predicted_scale: float
    is_positive:     bool
    use_prediction:  bool
    zero_cdf:        float
    fallback_min:    float
    fallback_max:    float

    # --- true half: only sender knows these ---
    true_value:      float
    true_cdf:        float
    cache:           list

    def __init__(self, 
                 predicted_value, 
                 predicted_scale, 
                 min_value, 
                 max_value, 
                 is_positive=False, 
                 use_prediction=False,
                 zero_cdf=0.0,
                ):
        self.predicted_value = predicted_value
        self.predicted_scale = predicted_scale
        self.fallback_min    = min_value
        self.fallback_max    = max_value
        self.is_positive     = is_positive
        self.use_prediction  = use_prediction
        self.zero_cdf        = zero_cdf
    
    def attach_truth(self, true_value, total_budget=cfg.parameter_bit_budget): # only ever seen by sender
        self.true_value = true_value
        if self.use_prediction:
            z_value = (true_value - self.predicted_value) / self.predicted_scale
            if cfg.prediction_distribution == "gaussian":                                            # Gaussian
                self.true_cdf = ndtr(z_value)   
            elif cfg.prediction_distribution == "cauchy":                                            # Cauchy
                self.true_cdf = 0.5 + np.arctan(z_value) / np.pi
            elif cfg.prediction_distribution == "student-t":
                self.true_cdf = student_t_cdf(z_value)
            else:
                self.true_cdf = 0.5 * np.exp(z_value) if z_value < 0 else 1 - 0.5 * np.exp(-z_value) # Laplacian
        else:
            self.true_cdf = (true_value - self.fallback_min) / (self.fallback_max - self.fallback_min)
        self.cache = [None] * (total_budget + 1)



@dataclass(slots=True)
class MessageContext:
    ''' Wrapper class to hold all relevant information for a message being encoded/decoded 
    
        Two-stage construction:
        1. __init__ builds L_prev, the Cholesky factor of the predicted precision
        2. every parameter is then expressed in that whitened "z" space using L_prev.

    '''
    # message being encoded
    # mean:            ScalarParam
    # precision:       ScalarParam
    # chol_params:     list       # list[ScalarParam], one per lower-triangular entry of L
    # mean_params:     list       # list[ScalarParam], one per whitened mean co-ordinate
    # chol_weights:    np.ndarray # Fisher weight per cholesky param (mean params are unit-weight)
    precision_params:list       # list[ScalarParam], one per lower-triangular entry of S
    mean_params:     list       # list[ScalarParam], one per whitened mean co-ordinate
    use_prediction:  bool
    distribution:    object     # the scipy frozen-dist module from DISTRIBUTIONS
    param_budget:    int
    dims:            int
    L_prev:          np.ndarray = field(default=None, init=False)  # the cholesky factor of the previous precision matrix    

    def __init__(self, edge, to_var: bool):
        self.distribution   = DISTRIBUTIONS[cfg.prediction_distribution]
        self.use_prediction = (to_var and edge.use_var_prediction) or (not to_var and edge.use_factor_prediction)
        self.param_budget   = cfg.parameter_bit_budget
        self.dims           = cfg.state_dim

        if to_var:
            predicted_lambda = edge.old_lambda_to_var
        else:
            predicted_lambda = edge.old_lambda_to_factor
    
        self.L_prev           = w.cholesky_pd(predicted_lambda)
        if cfg.whiten_messages:
            self.precision_params = self.build_precision_params(edge, to_var)
            self.mean_params      = self.build_mean_params(edge, to_var)
        else:
            self.precision_params = self.build_raw_precision_params(edge, to_var)
            self.mean_params      = self.build_raw_mean_params(edge, to_var)


    def build_precision_params(self, edge, to_var) -> list:
        """ One ScalarParam per lower-triangular entry of the whitened precision S. """

        residual_lambda = edge.old_lambda_residual_to_var if to_var else edge.old_lambda_residual_to_factor

        predicted_values, predicted_scales = w.predicted_precision(self.L_prev, residual_lambda)

        if not self.use_prediction: # initialisation
            predicted_values = np.zeros_like(predicted_values)
            # predicted_scales = np.full_like(predicted_scales, unit_scale())
        if cfg.prediction_scale == "unit":
            predicted_scales = np.full_like(predicted_scales, unit_scale())   

        params = []
        for index, (row, col) in enumerate(t.tril_indices(self.dims)):
            # on_diagonal = (row == col)
            params.append( ScalarParam(
                predicted_value = predicted_values[index],
                predicted_scale = predicted_scales[index],
                min_value       = -cfg.max_h_entry,
                max_value       = cfg.max_h_entry,
                use_prediction  = True,
            ))

        return params


    def build_mean_params(self, edge, to_var) -> list:
        """ One ScalarParam per whitened mean co-ordinate, whitened by L_prev. """
        
        if to_var:
            predicted_mu       = edge.old_mu_to_var
            predicted_residual = edge.old_mu_residual_to_var
        else:
            predicted_mu       = edge.old_mu_to_factor
            predicted_residual = edge.old_mu_residual_to_factor

        predicted_values = w.whiten(self.L_prev, predicted_mu)
        if cfg.prediction_scale == "unit":
            predicted_scales = np.full(self.dims, unit_scale())
        else:   
            # if not self.use_prediction: # initialisation
            # predicted_scales = np.full_like(predicted_scales, unit_scale())
            # else: 
            predicted_scales = np.maximum( np.abs( w.whiten(self.L_prev, predicted_residual) ), cfg.min_lambda_scale)

        params = []

        for index in range(self.dims):
            if cfg.use_se2():
                bound = cfg.max_tangent_theta if index == 2 else cfg.default_max_radius
            else:
                bound = cfg.default_max_radius

            params.append(ScalarParam(
                predicted_value = predicted_values[index],
                predicted_scale = predicted_scales[index],
                min_value       = (cfg.default_min_radius if self.dims==1 else -bound)* self.L_prev[index][index],
                max_value       = bound * self.L_prev[index][index],
                use_prediction  = True,
            ))

        return params

    def distortion_weights(self) -> np.ndarray:
        """ Per-parameter weights, so each parameter's distortion contributes 0.5 * w_k * delta^2 nats. 
            mean:      0.5  * dz.T @ S @ dz     -> w = diag(S) 
            precision: 0.25 * ||dS||_F^2        -> w = 0.5 on the diagonal, 1.0 off it (since off-diagonals are counted twice). """

        # mean_weights = np.diag(true_S)    # note: if sender uses L_true to measure distortion, then mean weights are np.diag(true_S).
        mean_weights = np.ones(self.dims)   # however in the paper we explicitly say we assume L_t-1 = L_t, so this becomes true.
        on_diagonal = np.array([row == col for row, col in t.tril_indices(self.dims)])
        precision_weights = np.where(on_diagonal, 0.5, 1.0)
        return np.concatenate([mean_weights, precision_weights])


    def build_raw_precision_params(self, edge, to_var) -> list:
        """ One ScalarParam per lower-triangular entry of the raw precision Lambda. """
        # if not cfg.whiten_messages:
        #     return self.raw_distortion_weights()

        predicted_lambda = edge.old_lambda_to_var          if to_var else edge.old_lambda_to_factor
        residual_lambda  = edge.old_lambda_residual_to_var if to_var else edge.old_lambda_residual_to_factor
        predicted_values = t.flatten_lower(predicted_lambda)
        predicted_scales = np.maximum( np.abs( t.flatten_lower(residual_lambda) ), cfg.min_chol_scale)

        params = []
        for index, (row, col) in enumerate(t.tril_indices(self.dims)):
            params.append( ScalarParam(
                predicted_value = predicted_values[index],
                predicted_scale = predicted_scales[index],
                min_value       = -cfg.max_precision_entry,
                max_value       = cfg.max_precision_entry,
                use_prediction  = True,
            ))
        return params

    def build_raw_mean_params(self, edge, to_var) -> list:
        """ One ScalarParam per mean co-ordinate. """
        predicted_mu       = edge.old_mu_to_var          if to_var else edge.old_mu_to_factor
        predicted_residual = edge.old_mu_residual_to_var if to_var else edge.old_mu_residual_to_factor
        predicted_scales   = np.maximum( np.abs(predicted_residual), cfg.min_mean_scale)

        params = []
        for index in range(self.dims):
            if cfg.use_se2():
                bound = cfg.max_tangent_theta if index == 2 else cfg.default_max_radius
            else:
                bound = cfg.default_max_radius

            params.append(ScalarParam(
                predicted_value = predicted_mu[index],
                predicted_scale = predicted_scales[index],
                min_value       = cfg.default_min_radius if self.dims==1 else -bound,
                max_value       = bound,
                use_prediction  = True,
            ))
        return params

    def raw_distortion_weights(self) -> np.ndarray:
        """ separable approximation of the second-order KL in raw co-ordinates. """
        lambda_prev  = self.L_prev @ self.L_prev.T
        sigma_diag   = np.diag( np.linalg.inv(lambda_prev) )
        mean_weights = np.diag(lambda_prev)
        precision_weights = np.array([(0.5 if row == col else 1.0) * sigma_diag[row] * sigma_diag[col] for row, col in t.tril_indices(self.dims)])
        return np.concatenate([mean_weights, precision_weights])