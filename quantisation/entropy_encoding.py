# global libraries
import numpy as np
from typing import Tuple
from scipy.special  import ndtri


# local libraries
import config as cfg
from graph.subclasses.edge     import Edge
from quantisation.data_classes import MessageContext
import quantisation.bit_allocation as alloc
from quantisation.data_classes import ScalarParam, student_t_ppf
import quantisation.whitening as w
import quantisation.triangular as t


### 2. Helper functions
def _decode_bitstring_to_cdf(bitstring: np.ndarray, interval_min: float=0.0, interval_max: float=1.0, mode_cdf: float=None) -> float:
    ''' Decodes a bitstring to a CDF value by recursively splitting the interval at the mode's CDF, then at geometric midpoints.'''
    bitstring = bitstring.flat[0]  # extract the string regardless of array shape (1,) or (1,1)

    # if empty, return the mode (or the geometric midpoint if no mode supplied)
    if len(bitstring) == 0:
        return mode_cdf if mode_cdf is not None else 0.5 * (interval_min + interval_max)

    # First bit: split at the mode's CDF
    split = mode_cdf if mode_cdf is not None else 0.5 * (interval_min + interval_max)
    if bitstring[0] == '1':
        interval_min = split
    else:
        interval_max = split

    # Subsequent bits: split at geometric midpoints
    for bit in bitstring[1:]:
        midpoint = 0.5 * (interval_min + interval_max)
        if bit == '1':
            interval_min = midpoint
        else:
            interval_max = midpoint
    return 0.5 * (interval_min + interval_max)

def _inverse_cdf(value: float, predicted_mean: float, predicted_scale: float) -> float:
    ''' Given a CDF value, returns the corresponding x-value '''
    if cfg.prediction_distribution == "gaussian":
        return predicted_mean + predicted_scale * ndtri(value)                   # ndtri = inverse CDF of unit normal
    elif cfg.prediction_distribution == "cauchy":
        value = min(max(value, 1e-15), 1 - 1e-15)
        return predicted_mean + predicted_scale * np.tan(np.pi * (value - 0.5))  # inverse CDF of cauchy distribution
    elif cfg.prediction_distribution == "student-t":
        return predicted_mean + predicted_scale * student_t_ppf(value)           # inverse CDF of student-t distribution
    else:  # laplacian
        if value < 0.5:
            return predicted_mean + predicted_scale * np.log(2.0 * value)        # inverse CDF of laplace distribution
        return predicted_mean - predicted_scale * np.log(2.0 * (1.0 - value))


def _quantise_cdf(
        cdf_value:    float,
        n_bits:       int,
        interval_min: float = 0.0,
        interval_max: float = 1.0,
    ) -> Tuple[float, tuple]:
    """ CDF is split at mode, then recursively at interval midpoints. 
        Returns decoded cdf, first bit, index of remaining bits & number of remaining bits
        """
    truncated = interval_min > 0.0 or interval_max < 1.0
    initial_split = 0.5 if truncated else 0.5 * (interval_min + interval_max)
    
    if n_bits <= 0:
        return initial_split, None

    if cdf_value > initial_split:
        first_bit = '1'
        lo, hi    = initial_split, interval_max
    else:
        first_bit = '0'
        lo, hi    = interval_min, initial_split

    n_remaining_bits = n_bits - 1
    if n_remaining_bits == 0:
        return 0.5 * (lo + hi), (first_bit, 0, 0)

    n_bins   = 1 << n_remaining_bits     # 2 ** n_remaining_bits
    bin_size = (hi - lo) / n_bins        # interval / number of bins
    sub_idx  = int((cdf_value - lo) / bin_size)
    
    # tbh I'm unclear why we need these safeguards, but the graph falls apart if we don't have them.
    if sub_idx < 0:
        sub_idx = 0
    elif sub_idx >= n_bins:
        sub_idx = n_bins - 1
    
    decoded_cdf = lo + (sub_idx + 0.5) * bin_size
    return decoded_cdf, (first_bit, sub_idx, n_remaining_bits)


def encode_param(param: ScalarParam, n_bits: int) -> Tuple[float, tuple]:
    ''' Encodes a single parameter (mean or precision) to a bitstring using the specified number of bits. '''
    #1. Quantise the CDF
    if param.is_positive and param.use_prediction:
        decoded_cdf, parts = _quantise_cdf(param.true_cdf, n_bits, interval_min=param.zero_cdf)
    else:
        decoded_cdf, parts = _quantise_cdf(param.true_cdf, n_bits)
    
    #2. Map the CDF back to a value
    if param.use_prediction:
        decoded_value = _inverse_cdf(decoded_cdf, param.predicted_value, param.predicted_scale)
    else:
        decoded_value = param.fallback_min + decoded_cdf * (param.fallback_max - param.fallback_min)
    return decoded_value, parts

def decode_param(bitstring: np.ndarray, param: ScalarParam) -> float:
    ''' Decodes a single parameter (mean or precision) from a bitstring. '''
    #1. Recover the CDF
    if param.is_positive and param.use_prediction:
        decoded_cdf = _decode_bitstring_to_cdf(bitstring, interval_min=param.zero_cdf, mode_cdf=0.5)
    else:
        decoded_cdf = _decode_bitstring_to_cdf(bitstring)
    
    if param.use_prediction:
        decoded_value = _inverse_cdf(decoded_cdf, param.predicted_value, param.predicted_scale)
    else:
        decoded_value = param.fallback_min + decoded_cdf * (param.fallback_max - param.fallback_min)
    return decoded_value


### 3. Encode/Decode functions
def _decode_precision(bitstrings: np.ndarray, ctx: MessageContext) -> np.ndarray:
    ''' Decode the whitened precision S from its per-entry bitstrings and unwhiten it back to Lambda. 
    Shared by encoder and decoder so both build the same L_hat. '''
    values = [decode_param( np.array([bitstrings[index]]), param) for index, param in enumerate(ctx.precision_params)]
    if not cfg.whiten_messages:
        return w.clamp_for_pd( t.symmetrise_lower(values, ctx.dims) )
    H_hat = t.symmetrise_lower(values, ctx.dims)
    return w.unwhiten_precision(ctx.L_prev, H_hat)



def encode_to_entropy_bitstring(true_eta: np.ndarray, true_lambda: np.ndarray, edge: Edge, to_var: bool) -> Tuple[np.ndarray, np.ndarray]: 
    # true_mean = true_eta[0] / true_lambda[0][0] if true_lambda[0][0] != 0 else 0.0

    ctx = MessageContext(edge, to_var)                                                  # Create message
    
    ### 3.0 initialisation case (mean & precision both zero)
    if np.all(true_eta == 0) and np.all(true_lambda == 0):
        return (np.array([""] * ctx.dims, dtype=object),
                np.array([""] * t.num_chol_params(ctx.dims), dtype=object))

    ### 3.1 attach truths
    safe_lambda = w.clamp_for_pd(true_lambda)
    true_mean   = np.linalg.solve(safe_lambda, true_eta)

    if cfg.whiten_messages:
        true_precision_values = t.flatten_lower(w.whiten_precision(ctx.L_prev, safe_lambda))
        true_mean_values      = w.whiten(ctx.L_prev, true_mean)
    else:
        true_precision_values = t.flatten_lower(safe_lambda)
        true_mean_values      = true_mean

    for param, true_value in zip(ctx.precision_params, true_precision_values):
        param.attach_truth(true_value)
    for param, true_value in zip(ctx.mean_params, true_mean_values):
        param.attach_truth(true_value)


    ### 3.2 single scalar search over every parameter, with one joint stopping rule
    params  = ctx.mean_params + ctx.precision_params

    if cfg.distortion_metric in alloc.EXHAUSTIVE_METRICS:
        distortion_of, tolerance = alloc.distortion_for(ctx, params, true_mean, safe_lambda)
        all_bits = alloc.allocate_exhaustive(params, distortion_of, tolerance, ctx.param_budget)
    else:
        weights = ctx.distortion_weights() if cfg.whiten_messages else ctx.raw_distortion_weights()
        all_bits = alloc.allocate(params, weights, ctx.param_budget)

    # all_bits = alloc.allocate(params, weights, ctx.param_budget)

    # ### 3.1 decide search strategy
    # if cfg.bit_allocation_strategy == "exhaustive":
    #     return alloc.exhaustive_search(ctx)
    
    # elif cfg.bit_allocation_strategy == "scalar_search":
    #     return alloc.scalar_search(ctx)
    
    # elif cfg.bit_allocation_strategy == "greedy":   # greedy strategy
    #     return alloc.greedy_search(ctx)
    
    # else: # water-filling
    #     return alloc.reverse_waterfill(ctx)

    mean_bits = all_bits[:len(ctx.mean_params)]
    precision_bits = all_bits[len(ctx.mean_params):]

    return mean_bits, precision_bits


''' entropy decoding functions '''
def decode_from_entropy_bitstrings(mu_bitstring_array: np.ndarray, lambda_bitstring_array: np.ndarray, edge: 'Edge', to_var: bool) -> Tuple[np.ndarray, np.ndarray]:
    ctx = MessageContext(edge, to_var)

    # precision
    # new_lambda = w.lambda_from_chol( _decode_chol(lambda_bitstring_array, ctx) )
    new_lambda = _decode_precision(lambda_bitstring_array, ctx)

    # mean
    mean_values   = np.array([ decode_param( np.array([mu_bitstring_array[index]]), param) for index, param in enumerate(ctx.mean_params) ])
    new_mu        = mean_values if not cfg.whiten_messages else w.unwhiten(ctx.L_prev, mean_values)
    new_eta       = new_lambda @ new_mu

    return new_eta, new_lambda