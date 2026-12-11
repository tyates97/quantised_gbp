# global libraries
import numpy as np
from typing         import Tuple

# local libraries
import config                  as cfg
import graph.se2               as se2
import quantisation.whitening  as w
import quantisation.triangular as t
from   graph.subclasses.edge         import Edge
from   quantisation.float_encoding   import encode_to_float_bitstring, decode_from_float_bitstring
from   quantisation.entropy_encoding import encode_to_entropy_bitstring, decode_from_entropy_bitstrings
from   quantisation.uniform_encoding import encode_to_uniform_bitstrings, decode_from_uniform_bitstrings

def count_bits(bitstrings) -> int:
    """ Counts the total number of bits. """
    return sum(len(string) for string in np.asarray(bitstrings).flatten())

def pack_message(
        information:    np.ndarray, 
        precision:      np.ndarray, 
        edge:           Edge=None,
        to_var:         bool=True,
    ) -> Tuple[np.ndarray, np.ndarray]:

    if cfg.use_se2() and edge is not None:
        information, precision = edge.warp_to_edge(information, precision, to_var=to_var)
    
    # pack message according to representation
    if cfg.number_representation == "float":
        precision  = 0.5 * (precision + precision.T)
        # precision  = w.clamp_for_pd(precision)
        mean       = np.linalg.pinv(precision) @ information
        mu_payload = encode_to_float_bitstring(mean, cfg.information_exponent_bits, cfg.information_exponent_bias, cfg.information_mantissa_bits)

        payload           = t.flatten_lower(precision) if cfg.send_cholesky else precision
        lambda_payload    = encode_to_float_bitstring(payload, cfg.precision_exponent_bits, cfg.precision_exponent_bias, cfg.precision_mantissa_bits)                                         
        return mu_payload, lambda_payload
    
    elif cfg.number_representation == "entropy":
        return encode_to_entropy_bitstring(information, precision, edge, to_var)

    elif cfg.number_representation == "uniform":
        return encode_to_uniform_bitstrings(information, precision)

    from experiments import baselines
    return baselines.encode(information, precision, edge, to_var)


def unpack_message(
        edge:           Edge=None,
        to_var:         bool=True,
    ) -> Tuple[np.ndarray, np.ndarray]:
    
    # 1. unpack message from edge
    if to_var:
        mu_strings     = edge.new_mu_bits_to_var
        lambda_strings = edge.new_lambda_bits_to_var
    else:
        mu_strings     = edge.new_mu_bits_to_factor
        lambda_strings = edge.new_lambda_bits_to_factor

    # 2. decode message according to representation
    if cfg.number_representation == "float":
        # information_values = decode_from_float_bitstring(mu_strings,     cfg.information_exponent_bits, cfg.information_exponent_bias, cfg.information_mantissa_bits)
        mean_values        = decode_from_float_bitstring(mu_strings, cfg.information_exponent_bits, cfg.information_exponent_bias, cfg.information_mantissa_bits)
        precision_values   = decode_from_float_bitstring(lambda_strings, cfg.precision_exponent_bits,   cfg.precision_exponent_bias,   cfg.precision_mantissa_bits)

        if cfg.send_cholesky:
            precision_values = t.symmetrise_lower(precision_values, cfg.state_dim)          # precision_values is the flattened lower-triangle of the precision
        else:
            precision_values = 0.5 * (precision_values + precision_values.T)

        if cfg.float_eigenvalue_floor and np.any(precision_values):
            previous         = edge.old_lambda_to_var if to_var else edge.old_lambda_to_factor
            L_prev           = w.cholesky_pd(previous)
            H                = w.whiten_precision(L_prev, precision_values)
            precision_values = w.unwhiten_precision(L_prev, H)

        information_values = precision_values @ mean_values
        return edge.warp_to_node(information_values, precision_values, to_var)

    elif cfg.number_representation == "entropy":
        new_mu_value, new_precision_value   = decode_from_entropy_bitstrings(mu_strings, lambda_strings, edge, to_var)
        return edge.warp_to_node(new_mu_value, new_precision_value, to_var)

    elif cfg.number_representation == "uniform":
        information_values, precision_values = decode_from_uniform_bitstrings(mu_strings, lambda_strings)
        return edge.warp_to_node(information_values, precision_values, to_var)