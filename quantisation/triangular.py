# global imports
import numpy as np

# local imports
import config as cfg

def tril_indices(dims: int=None):
    """ Row/col index pairs of the lower triangle, in flat parameter order.
        Diagonal entries come first within each column so is_positive params
        group predictably. Returns list of (row, col) tuples. """

    if dims is None:
        dims = cfg.state_dim
    return [(row, col) for col in range(dims) for row in range(col, dims)]

def num_chol_params(dims: int=None) -> int:
    """ Number of free entries in a lower-triangular D x D matrix. """
    if dims is None:
        dims = cfg.state_dim
    return dims * (dims + 1) // 2

def flatten_lower(L: np.ndarray) -> np.ndarray:
    """ Lower-triangular matrix -> flat, parameter vector (tril_indices order). """
    return np.array([L[row, col] for row, col in tril_indices(L.shape[0])])

def unflatten_lower(values: np.ndarray, dims: int=None) -> np.ndarray:
    """ Flat parameter vector -> lower-triangular matrix. """
    if dims is None:
        dims = cfg.state_dim

    L = np.zeros((dims, dims))
    for value, (row, col) in zip(values, tril_indices(dims)):
        L[row, col] = value
    return L

def symmetrise_lower(values: np.ndarray, dims: int=None) -> np.ndarray:
    """ Flat lower-triangular parameter vector -> symmetric matrix. """
    M = unflatten_lower(values, dims)
    return M + M.T - np.diag(np.diag(M))            # inner np.diag extracts diagonal to 1D vector. outer np.diag puts that 1D vector into a matrix with zeros elsewhere.

# def is_diagonal_entry(index: int, dims: int=None) -> bool:
#     """ True if flat parameter 'index' sits on the diagonal (must stay positive). """
#     row, col = tril_indices(dims)[index]
#     return row == col

# def chol_fisher_weights(L: np.ndarray) -> np.ndarray:
# # TODO: make sure you're happy with this function
#     """ Per-entry weights w_k such that the KL cost of perturbing Cholesky entry k
#     by delta is 0.5 * w_k * delta^2 nats, to second order. """

#     dims = L.shape[0]
#     precision = L @ L.T
#     covariance = np.linalg.inv(precision)

#     weights = np.zeros(num_chol_params(dims))
#     for index, (row, col) in enumerate(tril_indices(dims)):
#         basis = np.zeros((dims, dims))
#         basis[row, col] = 1.0
#         d_precision = basis @ L.T + L @ basis.T
#         product = covariance @ d_precision
#         weights[index] = 0.5 * np.trace(product @ product)

#     return weights