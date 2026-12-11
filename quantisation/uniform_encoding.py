# global libraries
import numpy as np

# local libraries
import config as cfg
import quantisation.triangular as t
import quantisation.whitening as w
from quantisation.float_encoding import encode_to_float_bitstring, decode_from_float_bitstring 

def _encode_scale(scale: float) -> str:
    """ A block's range, as fp32 side information. """
    return str(encode_to_float_bitstring(np.array([scale]), 8, 127, 23)[0])

def _decode_scale(bitstring: str) -> float:
    return float(decode_from_float_bitstring(np.array([bitstring]), 8, 127, 23)[0])

def encode_block(values: np.ndarray, bits: int) -> np.ndarray:
    """ Uniformly quantise each block to "bits" bits per parameter, normalised by largest magnitude. """
    values = np.asarray(values, dtype=float)
    scale = float(np.max(np.abs(values)))
    if scale == 0.0:
        return np.array([format(0, f'0{bits}b')] * values.size + [_encode_scale(scale)], dtype=object)

    levels = (1 << (bits - 1)) - 1
    indices = np.clip(np.rint(values / scale * levels), -levels, levels).astype(int) + levels
    return np.array([format( int(index), f'0{bits}b') for index in indices] + [_encode_scale(scale)], dtype=object)

def decode_block(bitstrings: np.ndarray, bits: int) -> np.ndarray:
    """ Inverse of encode_block. The final element is the scale. """
    bitstrings = list(np.asarray(bitstrings).flatten())
    scale = _decode_scale(bitstrings[-1])
    if scale == 0.0:
         return np.zeros(len(bitstrings) - 1)
    levels = (1 << (bits - 1)) - 1
    return np.array([(int(string, 2) - levels) / levels * scale for string in bitstrings[:-1]])

def encode_to_uniform_bitstrings(information, precision):
    """ Mean and (the Cholesky factor of) precision, each uniformly quantised over its own range. """
    precision = 0.5 * (precision + precision.T)  
    mean = np.linalg.pinv(precision) @ information
    mu_payload = encode_block(mean, cfg.uniform_bits)

    if not np.any(precision):
        return mu_payload, np.array([""] * (t.num_chol_params(cfg.state_dim) + 1), dtype=object)

    block = t.flatten_lower(w.cholesky_pd(precision)) if cfg.send_cholesky else t.flatten_lower(precision)
    return mu_payload, encode_block(block, cfg.uniform_bits)

def decode_from_uniform_bitstrings(mu_strings, lambda_strings):
    mean_values = decode_block(mu_strings, cfg.uniform_bits)

    if all(string == "" for string in np.asarray(lambda_strings).flatten()):
        precision_values = np.zeros((cfg.state_dim, cfg.state_dim))
    elif cfg.send_cholesky:
        L = t.unflatten_lower(decode_block(lambda_strings, cfg.uniform_bits), cfg.state_dim)
        precision_values = L @ L.T
    else:
        precision_values = t.symmetrise_lower(decode_block(lambda_strings, cfg.uniform_bits), cfg.state_dim)

    return precision_values @ mean_values, precision_values