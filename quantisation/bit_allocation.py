# global libraries
import numpy as np
import itertools
from typing import Tuple


# local libraries
from quantisation.data_classes import MessageContext, DISTRIBUTIONS
import quantisation.distortion as d
import config as cfg
from quantisation.data_classes import MessageContext



### 1. Allocation for Floating Point representation
def calculate_float_bit_allocations(min_value: int, max_value: int, bit_budget: int) -> Tuple[int, int, int]:
    """ Calculate number of exponent bits required to represent values between min_value and max_value within the given bit_budget """    
    # remove signs
    max_value = abs(max_value)
    min_value = abs(min_value)
    
    # calculate required exponent bits for max_value
    max_num_bits = np.log2(max_value)   
    min_num_bits = np.log2(min_value)
    
    # round up to nearest integer
    max_num_bits = int(np.ceil(max_num_bits))
    min_num_bits = int(np.floor(min_num_bits))

    # ensure bit budget is sufficient
    exponent_range = max_num_bits - min_num_bits + 2   # +1 to account for zero, another +1 to account for count of items between max and min (not just difference)
    exponent_bits  = int(np.ceil(np.log2(exponent_range)))
    exponent_bias  = -min_num_bits + 1 # add +1 so minimum value maps to 1, not 0 (reserved for 0)

    # check against bit budget
    if exponent_bits >= bit_budget - 1:   # minus 1 for sign bit
        exponent_bits = bit_budget - 1
    
    # calculate mantissa bits
    mantissa_bits = bit_budget - exponent_bits - 1   # minus 1 for sign bit

    return (exponent_bits, exponent_bias, mantissa_bits)


### 2. Allocation for entropy representation
def evaluate_allocation(mu_bits: int, lambda_bits: int, ctx: MessageContext):
    ''' Returns KL divergence and bitstring parts for a given allocation of mu_bits and lambda_bits'''
    from quantisation.entropy_encoding import _quantise_cdf, _inverse_cdf
    
    # if fisher information, easy.
    if cfg.distortion_metric == "fisher_information":
        dmu,     mu_parts     = d.get_mu_fisher_contrib(mu_bits, ctx)
        dlambda, lambda_parts = d.get_lambda_fisher_contrib(lambda_bits, ctx)
        cand_kl                = dmu + dlambda
    
    # if kl divergence, calculate.
    else:
        if ctx.precision.cache[lambda_bits] is None:
            if ctx.use_prediction:
                cdf, parts = _quantise_cdf(ctx.precision.true_cdf, lambda_bits, interval_min=ctx.precision.zero_cdf)
                value = _inverse_cdf(cdf, ctx.precision.predicted_value, ctx.precision.predicted_scale)
            else:
                cdf, parts = _quantise_cdf(ctx.precision.true_cdf, lambda_bits)
                value = cfg.min_prior_lambda + cdf * (cfg.max_prior_lambda - cfg.min_prior_lambda)
            ctx.precision.cache[lambda_bits] = (value, parts)
        cand_lambda_value, lambda_parts = ctx.precision.cache[lambda_bits]

        if ctx.mean.cache[mu_bits] is None:
            if ctx.use_prediction:
                cdf, parts = _quantise_cdf(ctx.mean.true_cdf, mu_bits)
                value = _inverse_cdf(cdf, ctx.mean.predicted_value, ctx.mean.predicted_scale)
            else:
                cdf, parts = _quantise_cdf(ctx.mean.true_cdf, mu_bits)
                value = cfg.default_min_radius + cdf * (cfg.default_max_radius - cfg.default_min_radius)
            ctx.mean.cache[mu_bits] = (value, parts)
        cand_mu_value, mu_parts = ctx.mean.cache[mu_bits]
       
        cand_kl = d.get_reverse_kl_scalar_mu(cand_mu_value, cand_lambda_value, ctx.mean.true_value, ctx.precision.true_value)
        
    return cand_kl, mu_parts, lambda_parts


def build_bitstring(parts: tuple) -> str:
    """ Construct the bitstring from the (first_bit, sub_idx, n_remaining_bits) returned by _quantise_cdf. """
    if parts is None:
        return ""
    first_bit, sub_idx, n_remaining_bits = parts
    if n_remaining_bits == 0:
        return first_bit
    return first_bit + format(sub_idx, f'0{n_remaining_bits}b')

### 2.1 Water-Filling
def get_water_level(params: list, weights: np.ndarray) -> Tuple[float, list]:
    # mu_error     = ctx.mean.true_value - ctx.mean.predicted_value
    # lambda_error = ctx.precision.true_value - ctx.precision.predicted_value

    # if ctx.use_prediction:
    #     p_true_mu     = ctx.distribution.pdf(ctx.mean.true_value,      loc=ctx.mean.predicted_value,      scale=ctx.mean.predicted_scale)
    #     p_true_lambda = ctx.distribution.pdf(ctx.precision.true_value, loc=ctx.precision.predicted_value, scale=ctx.precision.predicted_scale)
    #     c_mu          = 0.5 * ctx.precision.true_value / (12*p_true_mu**2 * np.log(2.0))
    #     c_lambda      = 1/ (4 * 12 * (ctx.precision.true_value * p_true_lambda)**2 * np.log(2.0))
    # else:
    #     c_mu          = 0.5 * ctx.precision.true_value * mu_error**2        / np.log(2.0)
    #     c_lambda      = 0.25 * (lambda_error / ctx.precision.true_value)**2 / np.log(2.0)

    distribution = DISTRIBUTIONS[cfg.prediction_distribution]
    shape        = (cfg.student_t_dof,) if cfg.prediction_distribution == "student-t" else ()

    param_errors = []
    for param, weight in zip(params, weights):
        if param.use_prediction:
            p_true = distribution.pdf(param.true_value, *shape, loc=param.predicted_value, scale=param.predicted_scale)
            param_errors.append(0.5 * weight / (12 * p_true**2 * np.log(2.0)))
        else:
            param_errors.append(0.5 * weight * (param.true_value - param.predicted_value)**2 / np.log(2.0))


    active_param_errors    = list(param_errors)
    num_active_params      = len(active_param_errors)      
    remaining_budget       = cfg.msg_tolerance
    water_level            = remaining_budget / num_active_params

    while True:
        below = [error for error in active_param_errors if error < water_level]
        if not below or len(below) == len(active_param_errors):
            break
        for error in below:
            remaining_budget -= error
            active_param_errors.remove(error)
        
        water_level = remaining_budget / len(active_param_errors)

    return water_level, param_errors


def reverse_waterfill(params: list, weights: np.ndarray, distortion_curves: list, param_budget: int) -> list:
    ''' Returns number of bits to allocate to each parameter from the water level, distortion contributions of mu & lambda, and the total bit budget '''

    water_level, param_errors = get_water_level(params, weights)  # calculate water-level
    num_params = len(params)

    bits = [0.5 * np.log2(error / water_level) if error > water_level else 0 for error in param_errors]

    # mu_bits     = 0.5 * np.log2(c_mu     / water_level) if c_mu     > water_level else 0
    # lambda_bits = 0.5 * np.log2(c_lambda / water_level) if c_lambda > water_level else 0

    if sum(bits) <= num_params * param_budget:
        # we've hit tolerance within our budget, all good
        bits = [int(np.ceil(bit)) for bit in bits]
        # mu_bits     = int(np.ceil(mu_bits))
        # lambda_bits = int(np.ceil(lambda_bits))
    else:
        # we've exceeded our budget, so spend what we can
        mean_log_error = np.mean(np.log2(param_errors))
        bits = [param_budget + 0.5 * (np.log2(error) - mean_log_error) for error in param_errors]
        bits = [int(round(bit)) for bit in bits]
    
        # mu_bits = ctx.total_budget / 2                       # 1. start with an equally split budget
        # mu_bits += 0.25 * np.log2(c_mu / c_lambda)           # 2. split according to relative importance of parameters
        # mu_bits = min (max (mu_bits, 0.0), ctx.total_budget) # 3. make sure mu is above 0 and below budget
        # mu_bits = int(round(mu_bits))                        # 4. round to nearest integer
        # lambda_bits = ctx.total_budget - mu_bits             # 5. Lambda takes the rest
    
    bits = [min(max(b, 0), param_budget) for b in bits]

    # pruning: try removing bits from the parameters with the lowest fisher information until they're all below water_level but we can't add any more.
    # while mu_bits > 0     and d.get_mu_fisher_contrib(mu_bits - 1, ctx)[0]         < water_level: mu_bits     -= 1
    # while lambda_bits > 0 and d.get_lambda_fisher_contrib(lambda_bits - 1, ctx)[0] < water_level: lambda_bits -= 1
    
    # best_mu_parts     = d.get_mu_fisher_contrib(mu_bits,         ctx)[1]
    # best_lambda_parts = d.get_lambda_fisher_contrib(lambda_bits, ctx)[1]


    for index, curve in enumerate(distortion_curves):
        while bits[index] > 0 and curve[bits[index] - 1][0] < water_level: bits[index] -= 1

    return [distortion_curves[index][bits[index]][1] for index in range(num_params)]


### 2.2 Exhaustive Search
def exhaustive_search(distortion_curves: list, param_budget: int) -> list:
    ''' Exhaustively searches all combinations of bits and returns the smallest that's within tolerance '''
    num_params        = len(distortion_curves)
    kl                = np.inf
    best_split        = [curve.index(curve[-1]) for curve in distortion_curves]
    # best_mu_parts     = None
    # best_lambda_parts = None

    if sum(curve[-1][0] for curve in distortion_curves) > cfg.msg_tolerance:
        return [distortion_curves[index][best_split[index]][1] for index in range(num_params)]
    
    for total_bits in range(num_params * param_budget + 1):
            for bars in itertools.combinations(range(total_bits + num_params - 1), num_params - 1):
                split = np.diff((-1,) + bars + (total_bits + num_params - 1,)) - 1
                if split.max() > param_budget:
                    continue

                cand_kl = sum(distortion_curves[index][split[index]][0] for index in range(num_params))
                if cand_kl < kl:
                    kl         = cand_kl
                    best_split = split

            if kl <= cfg.msg_tolerance:
                break

    return [distortion_curves[index][best_split[index]][1] for index in range(num_params)]

### 2.3 Scalar Search
def scalar_search(ctx: MessageContext) -> Tuple[int, int]:
    # 1. Find full distortion curves for each param. mu_curve[b] = (dmu(b), mu_parts(b))
    kl                = np.inf
    best_mu_parts     = None
    best_lambda_parts = None

    mu_curve     = []
    lambda_curve = []
    for bits in range(ctx.total_budget + 1):          
        # calculate distortion contributions    
        dmu,     mu_parts     = d.get_mu_fisher_contrib(bits, ctx)
        dlambda, lambda_parts = d.get_lambda_fisher_contrib(bits, ctx)

        mu_curve.append((dmu,         mu_parts))
        lambda_curve.append((dlambda, lambda_parts))
    
    # 2. Find the best allocation by iterating through the curves
    for total_bits in range(ctx.total_budget + 1):
        for mu_bits in range(total_bits + 1):
            lambda_bits = total_bits - mu_bits
            
            dmu, mu_parts         = mu_curve[mu_bits]
            dlambda, lambda_parts = lambda_curve[lambda_bits]
            cand_kl = dmu + dlambda

            if cand_kl < kl:
                kl                = cand_kl
                best_mu_parts     = mu_parts
                best_lambda_parts = lambda_parts

            if kl <= cfg.msg_tolerance:
                return np.array([build_bitstring(best_mu_parts)]), np.array([build_bitstring(best_lambda_parts)]).reshape(1, 1)

    return np.array([build_bitstring(best_mu_parts)]), np.array([build_bitstring(best_lambda_parts)]).reshape(1, 1)
                

### 2.4 Greedy Search
def greedy_search(distortion_curves: list, param_budget: int) -> list:
    ''' Greedily allocates bits to minimise distortion until we hit tolerance or exhaust budget '''
    num_params = len(distortion_curves)
    bits       = [0] * num_params
    kl         = sum(curve[0][0] for curve in distortion_curves)

    while kl > cfg.msg_tolerance and any(b < param_budget for b in bits):
        candidates  = [curve[bits[index] + 1][0] if bits[index] < param_budget else -np.inf for index, curve in enumerate(distortion_curves)]
        best        = int(np.argmax(candidates))
        kl         += candidates[best] - distortion_curves[best][bits[best]][0]
        bits[best] += 1

    return [distortion_curves[index][bits[index]][1] for index in range(num_params)]


    # mu_bits     = 0
    # lambda_bits = 0

    # if cfg.distortion_metric == "fisher_information":
    #     dmu,     mu_parts     = d.get_mu_fisher_contrib(mu_bits, ctx)
    #     dlambda, lambda_parts = d.get_lambda_fisher_contrib(lambda_bits, ctx)
    #     min_kl                = dmu + dlambda

    #     for _ in range(ctx.total_budget):
    #         cand_dmu,     cand_mu_parts     = d.get_mu_fisher_contrib(mu_bits+1,         ctx)
    #         cand_dlambda, cand_lambda_parts = d.get_lambda_fisher_contrib(lambda_bits+1, ctx)

    #         if cand_dlambda < cand_dmu:
    #             mu_bits += 1
    #             dmu          = cand_dmu
    #             mu_parts     = cand_mu_parts
    #         else:
    #             lambda_bits += 1
    #             dlambda      = cand_dlambda
    #             lambda_parts = cand_lambda_parts

    #         # store the best
    #         if dmu + dlambda < min_kl:
    #             min_kl            = dmu + dlambda
    #             best_mu_parts     = mu_parts
    #             best_lambda_parts = lambda_parts

    #         if min_kl <= cfg.msg_tolerance:
    #             return np.array([build_bitstring(best_mu_parts)]), np.array([build_bitstring(best_lambda_parts)]).reshape(1, 1)
    
    #     return np.array([build_bitstring(best_mu_parts)]), np.array([build_bitstring(best_lambda_parts)]).reshape(1, 1)

    # # KL divergence case
    # else:
    #     kl, mu_parts, lambda_parts = evaluate_allocation(mu_bits, lambda_bits, ctx)
    #     min_kl = kl

    #     for _ in range(ctx.total_budget):
    #         cand_kl_1, cand_mu_parts_1, _ = evaluate_allocation(mu_bits+1, lambda_bits,   ctx)
    #         cand_kl_2, _, cand_lambda_parts_2 = evaluate_allocation(mu_bits,   lambda_bits+1, ctx)

    #         if cand_kl_1 < cand_kl_2:
    #             mu_bits += 1
    #             kl           = cand_kl_1
    #             mu_parts     = cand_mu_parts_1
    #         else:
    #             lambda_bits += 1
    #             kl           = cand_kl_2
    #             lambda_parts = cand_lambda_parts_2

    #         # store the best
    #         if kl < min_kl:
    #             min_kl            = kl
    #             best_mu_parts     = mu_parts
    #             best_lambda_parts = lambda_parts

    #         if min_kl <= cfg.msg_tolerance:
    #             return np.array([build_bitstring(best_mu_parts)]), np.array([build_bitstring(best_lambda_parts)]).reshape(1, 1)
    
    #     return np.array([build_bitstring(best_mu_parts)]), np.array([build_bitstring(best_lambda_parts)]).reshape(1, 1)


### 3. Generic N-parameter allocation
def param_distortion(param, bits: int, weight: float) -> Tuple[float, tuple]:
    """ Fisher distortion contribution of one scalar param at a given bit count, in bits. """
    from quantisation.entropy_encoding import encode_param
    decoded_value, parts = encode_param(param, bits)
    error = param.true_value - decoded_value
    distortion = 0.5 * weight * error**2 / np.log(2.0)
    return distortion, parts


def get_distortion_curve(param, weight: float, max_bits: int, running_min: bool = True) -> list:
    """ Running minimum of a parameter's distortion curve.
        distortion_curve[b] is the best (distortion, parts) for b bits.
        With running_min=False, distortion_curve[b] is exactly b bits, even when fewer bits would be closer. """

    best_distortion, best_parts = param_distortion(param, 0, weight)        # initial distortion
    distortion_curve = [(best_distortion, build_bitstring(best_parts))]

    for bits in range(1, max_bits + 1):
        distortion, parts = param_distortion(param, bits, weight)
        if distortion < best_distortion or not running_min:
            best_distortion, best_parts = distortion, parts
        distortion_curve.append((best_distortion, build_bitstring(best_parts)))
    return distortion_curve


def allocate(params: list, weights: np.ndarray, param_budget: int) -> list:
    """ Allocate bits across the entropy coder's parameters. """
    if cfg.bit_allocation_strategy == "round_robin":
        # deliberately naive: every bit it cycles through is sent, even when a shorter string would be closer
        raw_curves = [get_distortion_curve(param, weights[index], param_budget, running_min=False) for index, param in enumerate(params)]
        return allocate_round_robin(raw_curves, param_budget)

    curves = [get_distortion_curve(param, weights[index], param_budget) for index, param in enumerate(params)]
    if cfg.bit_allocation_strategy == "water_filling":
        return reverse_waterfill(params, weights, curves, param_budget)
    elif cfg.bit_allocation_strategy == "exhaustive":
        return exhaustive_search(curves, param_budget)
    elif cfg.bit_allocation_strategy == "greedy":
        return greedy_search(curves, param_budget)
    return allocate_from_curves(curves, param_budget)   # scalar search

def allocate_round_robin(distortion_curves: list, param_budget: int) -> np.ndarray:
    """ Uniform allocation: one bit to each parameter in turn until distortion is inside cfg.msg_tolerance or budget is exhausted. """
    num_params = len(distortion_curves)
    allocation = [0] * num_params
    total      = sum(curve[0][0] for curve in distortion_curves)

    index = 0
    while total > cfg.msg_tolerance and any(bits < param_budget for bits in allocation):
        if allocation[index] < param_budget:
            total -= distortion_curves[index][allocation[index]][0]
            allocation[index] += 1
            total += distortion_curves[index][allocation[index]][0]
        index = (index + 1) % num_params

    return [distortion_curves[index][allocation[index]][1] for index in range(num_params)]

def allocate_from_curves(distortion_curves: list, param_budget: int) -> np.ndarray:
    """ Allocate bits according to scalar search over each parameter's distortion curve. 
    Stop when summed distortion is below tolerance, or budget is empty. """

    num_params = len(distortion_curves)
    total_budget = param_budget * num_params

    # 1. dynamic program: best_distortion[total] = least distortion using 'total' bits across all params
    best_distortion = np.full(total_budget + 1, np.inf)
    best_distortion[0] = 0.0
    bits_chosen = np.zeros((num_params, total_budget + 1), dtype=int)

    for index in range(num_params):
        costs = np.array([distortion for distortion, _ in distortion_curves[index]])

        # candidates[bits, total] = best_distortion[total - bits] + cost of giving this param "bits"
        candidates = np.full((param_budget + 1, total_budget + 1), np.inf)
        for bits in range(param_budget + 1):
            candidates[bits, bits:] = best_distortion[:total_budget + 1 - bits] + costs[bits]

        # reversed argmin so ties keep the largest bit count, matching the original scalar loop
        bits_chosen[index] = param_budget - np.argmin(candidates[::-1], axis=0)
        best_distortion = candidates[bits_chosen[index], np.arange(total_budget + 1)]

    # 2. walk the total upward and take the first that meets tolerance
    within_tolerance = np.flatnonzero(best_distortion <= cfg.msg_tolerance)
    chosen_total = int(within_tolerance[0]) if within_tolerance.size > 0 else int(np.argmin(best_distortion))

    # 3. Follow the back-pointers to recover each parameter's bit count, then build its bitstriong
    allocation, total = [0] * num_params, chosen_total
    for index in reversed(range(num_params)):
        allocation[index] = int(bits_chosen[index][total])
        total -= allocation[index]

    return [distortion_curves[index][allocation[index]][1] for index in range(num_params)]


######### EX0: validation 2nd order D_KL ##############
EXHAUSTIVE_METRICS = ("parameter_mse", "second_order_kl", "true_kl")

def decode_values(values: np.ndarray, ctx: MessageContext) -> Tuple[np.ndarray, np.ndarray]:
    """ The (mu, Lambda) a decoder rebuilds from these parameter values. Mirrors decode_from_entropy_bitstrings. """
    import quantisation.whitening as w
    import quantisation.triangular as t

    dims = ctx.dims
    mean_values, precision_values = values[:dims], values[dims:]
    if cfg.whiten_messages:
        return w.unwhiten(ctx.L_prev, mean_values), w.unwhiten_precision(ctx.L_prev, t.symmetrise_lower(precision_values, dims))
    return mean_values, w.clamp_for_pd(t.symmetrise_lower(precision_values, dims))


def distortion_for(ctx: MessageContext, params: list, true_mean: np.ndarray, true_lambda: np.ndarray):      
    """ The distortion function named by cfg.distortion_metric, and the tolerance it is held to. """
    import quantisation.triangular as t
    L, mu, lam = ctx.L_prev[0,0], true_mean[0], true_lambda[0,0]

    def decode(mean_values, precision_values):
        if cfg.whiten_messages:
            return mean_values / L, L**2 * np.exp(precision_values)
        return mean_values, np.maximum(precision_values, 1e-9 * np.maximum(np.abs(precision_values), cfg.min_chol_scale**2))

    if cfg.distortion_metric == "true_kl":
        # true_eta = true_lambda @ true_mean
        def distortion_of(mean_values, precision_values):
            mu_hat, lambda_hat = decode(mean_values, precision_values)
            return 0.5 * (lam / lambda_hat - 1.0 + np.log(lambda_hat / lam) + lam * (mu_hat - mu)**2) / np.log(2.0)
        return distortion_of, cfg.msg_tolerance 

    if cfg.distortion_metric == "parameter_mse":                
        # true_values = np.concatenate([true_mean, t.flatten_lower(true_lambda)])
        def distortion_of(mean_values, precision_values):
            mu_hat, lambda_hat = decode(mean_values, precision_values)
            return (mu_hat - mu)**2 + (lambda_hat - lam)**2
        return distortion_of, cfg.mse_tolerance

    # second-order KL
    mean_weight, precision_weight = ctx.distortion_weights() if cfg.whiten_messages else ctx.raw_distortion_weights()
    true_mean_value, true_precision_value = params[0].true_value, params[1].true_value
    def distortion_of(mean_values, precision_values):
        return 0.5 * (mean_weight * (true_mean_value - mean_values)**2 + precision_weight * (true_precision_value - precision_values)**2) / np.log(2.0)
    return distortion_of, cfg.msg_tolerance

def allocate_exhaustive(params: list, distortion_of, tolerance: float, param_budget: int) -> list:
    """ Fewest total bits with a mu/lambda split inside tolerance. """
    from quantisation.entropy_encoding import encode_param

    # mean_param, precision_param = params
    mean_table      = [encode_param(params[0], bits) for bits in range(param_budget + 1)]
    precision_table = [encode_param(params[1], bits) for bits in range(param_budget + 1)]

    distortion = distortion_of(np.array([value for value, _ in mean_table])[:, None], np.array([value for value, _ in precision_table])[None, :])
    distortion = np.where(np.isfinite(distortion), distortion, np.inf)
    totals     = np.add.outer(np.arange(param_budget + 1), np.arange(param_budget + 1))
    inside     = distortion <= tolerance
    max_total  = totals[inside].min() if inside.any() else 2 * param_budget
    candidates = np.where(totals <= max_total, distortion, np.inf)
    ties       = np.where(candidates == candidates.min(), totals, np.iinfo(int).max)
    mu_bits, lambda_bits = np.unravel_index(np.argmin(ties), distortion.shape)

    return [build_bitstring(mean_table[mu_bits][1]), build_bitstring(precision_table[lambda_bits][1])]


