# """ Baseline quantisers for the robot-web comparison (ex4). 
    
#     Both treat every element of mu and of the lower triangle of Lambda as an independent scalar. No whitening or dynamic allocation.
#     Each element gets an absolute tolerance derived from the shared D_KL budget, weighted only by the diagonal of the previously decoded precision, 
#     so encoder and decoder agree without side information.

#     "fang-li" uses an adapted method of Fang & Li (2010): the step doubles while hunting for the true value, and halves once the direction reverses.
#     "ortega-vetterli" uses the method of Ortega & Vetterli (1997): estimating a predictive distribution from decoded samples, then using a Lloyd-Max optimised quantiser.

#     A scheme sends zero bits for any element already inside tolerance, so messages become naturally event-driven, just as ours does.
# """
# ############# IMPORTS ########################

# # global libraries
# from statistics import mean

# import numpy as np

# # relative libraries
# import config as cfg
# import quantisation.bit_allocation as alloc
# import quantisation.triangular as t
# import quantisation.whitening  as w
# from quantisation.data_classes import MessageContext

# MIN_STEP = 1e-12
# _STATES = {}

# def reset():
#     """ Clear any adaptive state between runs. """
#     _STATES.clear()

# ############# SHARED HELPERS ########################
# def _flatten(mu: np.ndarray, precision: np.ndarray) -> np.ndarray:
#     """ A message as a flat scalar vector: [mu, lower(Lambda)]. """
#     return np.concatenate([mu, t.flatten_lower(precision)])

# def _unflatten(values: np.ndarray):
#     """ Flat scalar vector back to (eta, Lambda). """
#     dims = cfg.state_dim
#     precision = w.clamp_for_pd(t.symmetrise_lower(values[dims:], dims))
#     mu = values[:dims]
#     eta = precision @ mu
#     return eta, precision

# ############## FANG-LI #########################

# def _advance(value: float, step: float, halving: bool, previous_bit: str, bit: str):
#     """ One step of the state machine. Returns the new (value, step, halving). """
#     if previous_bit is not None:
#         halving = halving or (bit != previous_bit)
#         step    = max(step * 0.5, MIN_STEP) if halving else step * 2.0

#     value += step if bit == "1" else -step
#     return value, step, halving


# def _round_robin(true_values, previous, steps, distortion_of) -> list:
#     """ One bit to each parameter in turn, cycling until the message is inside tolerance. """
#     num_params    = len(previous)
#     values        = np.asarray(previous, dtype=float).copy()
#     steps         = np.asarray(steps, dtype=float).copy()
#     halving       = [False] * num_params
#     previous_bits = [None] * num_params
#     bits          = [[] for _ in range(num_params)]

#     for total in range(num_params * cfg.parameter_bit_budget):
#         if distortion_of(values) <= cfg.msg_tolerance:
#             break

#         index = total % num_params
#         bit = "1" if true_values[index] > values[index] else "0"

#         values[index], steps[index], halving[index] = _advance(values[index], steps[index], halving[index], previous_bits[index], bit)
#         previous_bits[index] = bit
#         bits[index].append(bit)

#     return ["".join(parameter_bits) for parameter_bits in bits]


# def _rebuild(bitstrings, previous, steps) -> np.ndarray:
#     """ Rebuild the parameter vector from the bitstrings. """ 
#     values = np.asarray(previous, dtype=float).copy()

#     for index, parameter_bits in enumerate(bitstrings):
#         step, halving, previous_bit = steps[index], False, None
#         for bit in parameter_bits:
#             values[index], step, halving = _advance(values[index], step, halving, previous_bit, bit)
#             previous_bit = bit

#     return values

# def _parameter_distortion(true_value: float, value: float, weight: float) -> float:
#     """ One parameter's second-order KL contribution, in bits. matches alloc.param_distortion. """
#     return 0.5 * weight * (true_value - value)**2 / np.log(2.0)

# def _delta_curve(true_value, predicted_value, step, weight, budget) -> list:
#     """ Running minimum of one parameter's distortion curve, as (distortion, bitstring) per bit count. """
#     value, halving, previous_bit = predicted_value, False, None
#     emitted = []

#     best_distortion, best_bit = _parameter_distortion(true_value, value, weight), ""
#     curve = [(best_distortion, best_bit)]

#     for _ in range(budget):
#         bit = "1" if true_value > value else "0"
#         value, step, halving = _advance(value, step, halving, previous_bit, bit)
#         previous_bit = bit
#         emitted.append(bit)

#         distortion = _parameter_distortion(true_value, value, weight)
#         if distortion < best_distortion:
#             best_distortion, best_bit = distortion, "".join(emitted)
#         curve.append((best_distortion, best_bit))
#     return curve


# #################### ALGORITHM 1: RAW, ROUND-ROBIN #########################

# def _ranges() -> np.ndarray:
#     """ Each parameter's dynamic range, from config alone. """
#     dims = cfg.state_dim
#     if cfg.use_se2():
#         mean_range = np.array([cfg.odometry_step_length, cfg.odometry_step_length, cfg.max_tangent_theta / 4.0])
#     else:
#         mean_range = np.full(dims, cfg.default_max_radius - cfg.default_min_radius)

#     precision_range = np.full(t.num_chol_params(dims), cfg.max_precision_entry)
#     return np.concatenate([mean_range, precision_range])

# def _raw_context(edge, to_var: bool):
#     """ Everything both nodes already hold: the last decoded parameters, and the initial step for each one. """ 
#     if to_var:
#         previous_mu, previous_lambda = edge.old_mu_to_var, edge.old_lambda_to_var
#     else:
#         previous_mu, previous_lambda = edge.old_mu_to_factor, edge.old_lambda_to_factor

#     steps = np.maximum(cfg.fangli_step_fraction * _ranges(), MIN_STEP)
#     return _flatten(previous_mu, previous_lambda), steps, w.clamp_for_pd(previous_lambda)

# def _raw_distortion(values, true_values, previous_lambda, covariance) -> float:
#     """ Second-order KL about the last decoded precision, in bits. """
#     dims = cfg.state_dim
#     dmu  = values[:dims] - true_values[:dims]
#     d_lambda = t.symmetrise_lower(values[dims:] - true_values[dims:], dims)

#     product = covariance @ d_lambda
#     nats = 0.5 * dmu @ previous_lambda @ dmu + 0.25 * np.sum(product * product.T)
#     return nats / np.log(2.0)

# def _raw_encode(information: np.ndarray, precision: np.ndarray, edge, to_var: bool):
#     """ Refine parameters until the decoded message is within cfg.msg_tolerance of the true value. """
#     safe_lambda = w.clamp_for_pd(precision)
#     true_values = _flatten(np.linalg.solve(safe_lambda, information), safe_lambda)
#     previous, steps, previous_lambda = _raw_context(edge, to_var)

#     covariance = np.linalg.inv(previous_lambda)

#     return _round_robin(true_values, previous, steps, 
#                         lambda values: _raw_distortion(values, true_values, previous_lambda, covariance))

# def _raw_decode(bitstrings, edge, to_var: bool):
#     previous, steps, _ = _raw_context(edge, to_var)
#     values             = _rebuild(bitstrings, previous, steps)
#     return _unflatten(values)

# ################### ALGORITHMS 2 & 3: WHITENED, DYNAMICALLY ALLOCATED #########################

# def _whitened_context(edge, to_var: bool):
#     """ The whitened parameter set ours uses. The predicted z is the last decoded mean, whitened. 
#     The predicted H is zero by construction. """
#     ctx      = MessageContext(edge, to_var)
#     params   = ctx.mean_params + ctx.precision_params
#     previous = np.asarray([param.predicted_value for param in params])
#     steps    = np.full(len(params), cfg.fangli_whitened_step)
#     return ctx, previous, steps, ctx.distortion_weights()

# def _whitened_truth(ctx, information: np.ndarray, precision: np.ndarray) -> np.ndarray:
#     """ The true message expressed in the whitened space: [z, lower(H)]. """
#     safe_lambda = w.clamp_for_pd(precision)
#     mean        = np.linalg.solve(safe_lambda, information)
    
#     z           = w.whiten(ctx.L_prev, mean)
#     true_H      = w.whiten_precision(ctx.L_prev, safe_lambda)
#     lower_H     = t.flatten_lower(true_H)
#     return np.concatenate([z, lower_H])

# def _whitened_unflatten(ctx, values: np.ndarray):
#     """ whitened parameters back to (eta, Lambda). """
#     H          = t.symmetrise_lower(values[cfg.state_dim:], cfg.state_dim)
#     z          = values[:cfg.state_dim]
#     new_lambda = w.unwhiten_precision(ctx.L_prev, H)
#     new_mu     = w.unwhiten(ctx.L_prev, z)
#     new_eta    = new_lambda @ new_mu
#     return new_eta, new_lambda

# def _separable_distortion(values, true_values, weights) -> float:
#     """ Second-order KL of the whole message about L_prev, in bits. """
#     return float(0.5 * np.sum(weights * (true_values - values)**2) / np.log(2.0))

# def _whitened_encode(information: np.ndarray, precision: np.ndarray, edge, to_var: bool) -> list:
#     ctx, previous, steps, weights = _whitened_context(edge, to_var)
#     true_values                   = _whitened_truth(ctx, information, precision)

#     # algorithm 3: dynamic allocation
#     if cfg.number_representation == "fang-li-allocated":
#         curves = [_delta_curve(true_values[index], previous[index], steps[index], weights[index], ctx.param_budget)
#                   for index in range(len(previous))]
#         return alloc.allocate_from_curves(curves, ctx.param_budget)

#     # algorithm 2: whitened, round-robin
#     return _round_robin(true_values, previous, steps, lambda values: _separable_distortion(values, true_values, weights))

# def _whitened_decode(bitstrings, edge, to_var: bool):
#     ctx, previous, steps, _ = _whitened_context(edge, to_var)
#     flat_values              = _rebuild(bitstrings, previous, steps)
#     return _whitened_unflatten(ctx, flat_values)

# ############################## DISPATCH ###########################

# def encode(information: np.ndarray, precision: np.ndarray, edge, to_var: bool):
#     dims = cfg.state_dim
#     if not np.any(information) and not np.any(precision):
#         return (np.array([""] * dims, dtype=object),
#                 np.array([""] * t.num_chol_params(dims), dtype=object))

#     if cfg.number_representation == "fang-li":
#         bits = _raw_encode(information, precision, edge, to_var)
#     else:
#         bits = _whitened_encode(information, precision, edge, to_var)

#     bits = np.array(bits, dtype=object)
#     return bits[:dims], bits[dims:]

# def decode(mu_bitstrings: np.ndarray, lambda_bitstrings: np.ndarray, edge, to_var: bool):
#     bitstrings = list(mu_bitstrings) + list(lambda_bitstrings)

#     if cfg.number_representation == "fang-li":
#         return _raw_decode(bitstrings, edge, to_var)
#     return _whitened_decode(bitstrings, edge, to_var)
