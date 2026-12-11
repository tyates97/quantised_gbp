# global libraries
import numpy as np
from typing import Tuple

# relative libraries
import config as cfg
from quantisation.data_classes import MessageContext

### Event-driven message passing
def stable_inv(mat: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.inv(mat)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(mat)


def get_kl_divergence_vector(information_1: np.ndarray, precision_1: np.ndarray, information_0: np.ndarray, precision_0: np.ndarray) -> float:
    """
    KL( N(J1^{-1}h1, J1^{-1}) || N(J0^{-1}h0, J0^{-1}) ) in bits.
    """
    # define means and covariances
    covariance_1 = stable_inv(precision_1)
    covariance_0 = stable_inv(precision_0)
    # mean_1       = covariance_1 @ information_1
    # mean_0       = covariance_0 @ information_0
    try:    # singular precisions give a meaningless KL - don't send.
        mean_1 = np.linalg.solve(precision_1, information_1)
        mean_0 = np.linalg.solve(precision_0, information_0)
    except np.linalg.LinAlgError:
        return np.inf
    
    state_size   = mean_1.shape[0]
    
    # trace term 
    trace_term   = np.trace(precision_0 @ covariance_1)

    # mahalonobis 
    diff         = mean_0 - mean_1
    mahalonobis  = diff.T @ precision_0 @ diff

    # log det term 
    sign_1, logdet_1     = np.linalg.slogdet(covariance_1)
    sign_0, logdet_0     = np.linalg.slogdet(covariance_0)
    
    if sign_0 <= 0 or sign_1 <= 0:                              # if we have negative or zero determinants, add a small jitter to the diagonals
        jitter = 1e-12
        covariance_0 = covariance_0 + jitter * np.identity(state_size)
        covariance_1 = covariance_1 + jitter * np.identity(state_size)
        sign_1, logdet_1     = np.linalg.slogdet(covariance_1)
        sign_0, logdet_0     = np.linalg.slogdet(covariance_0)    

    if sign_0 <= 0 or sign_1 <= 0:
        return np.inf # if we still have negative or zero determinants, return infinity
    
    logdet_term  = logdet_0 - logdet_1

    nats = 0.5*(trace_term + mahalonobis - state_size + logdet_term)
    bits = nats / np.log(2.0)
    
    # calculate KL divergence
    return bits

def get_kl_divergence_scalar(information_1: np.ndarray, precision_1: np.ndarray, information_0: np.ndarray, precision_0: np.ndarray) -> np.float16:
    """
    KL between normals, in bits.
    """
    information_1 = information_1[0]
    precision_1   = (precision_1[0][0] if precision_1[0][0] !=0 else 1e-12)
    information_0 = information_0[0]
    precision_0   = (precision_0[0][0] if precision_0[0][0] !=0 else 1e-12)

    # define means and covariances
    covariance_1 = 1.0 / precision_1
    covariance_0 = 1.0 / precision_0

    mean_1       = covariance_1 * information_1
    mean_0       = covariance_0 * information_0

    # trace term
    trace_term   = precision_0 * covariance_1

    # mahalonobis
    diff         = mean_0 - mean_1
    mahalonobis  = diff * precision_0 * diff

    # log det term
    logdet_term  = np.log(covariance_0) - np.log(covariance_1)

    nats = 0.5*(trace_term + mahalonobis - 1 + logdet_term)
    bits = nats / np.log(2.0)

    return bits


# def get_kl_divergence_scalar_mu(true_mu: float, true_precision: float, quantised_mu: float, quantised_precision: float) -> float:
#     """
#     KL( true_distribution || quantised_distribution ) in bits.
#     Accepts mu directly, avoiding the eta/lambda division inside the loop.
#     """
#     precision_1 = true_precision if true_precision != 0 else 1e-12
#     precision_0 = quantised_precision if quantised_precision != 0 else 1e-12

#     covariance_1 = 1.0 / precision_1
#     covariance_0 = 1.0 / precision_0

#     trace_term  = precision_0 * covariance_1
#     diff        = quantised_mu - true_mu
#     mahalonobis = diff * precision_0 * diff
#     logdet_term = np.log(covariance_0) - np.log(covariance_1)

#     nats = 0.5 * (trace_term + mahalonobis - 1 + logdet_term)
#     return nats / np.log(2.0)


def get_reverse_kl_scalar_mu(quantised_mu: float, quantised_precision: float, true_mu: float, true_precision: float) -> float:
    """
    KL( quantised_distribution || true_distribution ) in bits.
    """
    precision_1 = quantised_precision if quantised_precision != 0 else 1e-12
    precision_0 = true_precision if true_precision != 0 else 1e-12

    covariance_1 = 1.0 / precision_1
    covariance_0 = 1.0 / precision_0

    trace_term  = precision_0 * covariance_1
    diff        = true_mu - quantised_mu
    mahalonobis = diff * precision_0 * diff
    logdet_term = np.log(covariance_0) - np.log(covariance_1)

    nats = 0.5 * (trace_term + mahalonobis - 1 + logdet_term)
    return nats / np.log(2.0)


# def get_kl_divergence_scalar_fisher(mu_0: float, precision_0: float, mu_1: float, precision_1: float) -> float:
#     """
#     KL( N(mu_0, 1/precision_0) || N(mu_1, 1/precision_1) ) in bits.
#     Accepts mu directly, and uses Fisher information.
#     """
#     precision_1 = precision_1 if precision_1 != 0 else 1e-12
#     precision_0 = precision_0 if precision_0 != 0 else 1e-13

#     delta_mu     = mu_1 - mu_0
#     delta_lambda = precision_1 - precision_0

#     d_mu     = 0.5 *  delta_mu * precision_0 * delta_mu
#     d_lambda = 0.25 * (delta_lambda / precision_0) ** 2

#     nats = d_mu + d_lambda
#     return nats / np.log(2.0)


def get_mu_fisher_contrib(mu_bits: int, ctx: MessageContext) -> Tuple[float, tuple]:
    ''' For a given number of bits, returns the fisher contribution from mu and the quantisation parts '''
    from quantisation.entropy_encoding import encode_param
    current_mu_value, mu_parts = encode_param(ctx.mean, mu_bits)
    mu_error = ctx.mean.true_value - current_mu_value
    dmu = 0.5 * ctx.precision.true_value * mu_error**2 / np.log(2.0)
    return dmu, mu_parts

def get_lambda_fisher_contrib(lambda_bits: int, ctx: MessageContext) -> Tuple[float, tuple]:
    ''' For a given number of bits, returns the fisher contribution from lambda and the quantisation parts '''
    from quantisation.entropy_encoding import encode_param
    current_lambda_value, lambda_parts = encode_param(ctx.precision, lambda_bits)
    lambda_error = ctx.precision.true_value - current_lambda_value
    dlambda = 0.25 * (lambda_error / ctx.precision.true_value)**2 / np.log(2.0)
    return (dlambda, lambda_parts)


def should_send(information_new: np.ndarray, precision_new: np.ndarray, information_old: np.ndarray, precision_old: np.ndarray, msg_tolerance = None) -> bool:
    if msg_tolerance is None:
        msg_tolerance = cfg.msg_tolerance
    
    # If we're enabling event-driven messaging, check KL divergence
    if cfg.event_driven:                
        # always send if edge has no information
        if information_old.sum() == 0 and precision_old.sum() == 0 and information_new.sum() != 0 and precision_new.sum() != 0:
            return True                                                                                     
        else:
            if cfg.state_dim == 1:
                kl = get_kl_divergence_scalar(information_new, precision_new, information_old, precision_old) # measured in nats
            else:
                kl          = get_kl_divergence_vector(information_new, precision_new, information_old, precision_old) # measured in nats
            return not np.isfinite(kl) or kl >= msg_tolerance
    
    # if event-driven messaging is disabled, always send messages
    else:                               
        return True