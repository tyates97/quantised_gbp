# global imports
import numpy as np
from scipy.linalg import solve_triangular

# local imports
import config as cfg
import quantisation.triangular as t

def cholesky_pd(precision):
    """ Computes the Cholesky decomposition of a positive definite matrix, adding jitter if necessary. """
    # dims = precision.shape[0]
    # for attempt in range(max_attempts):
    #     try:
    #         return np.linalg.cholesky(precision + (jitter * np.eye(dims) * 10**attempt))
    #     except np.linalg.LinAlgError:
    #         continue
    
    # raise ValueError("Matrix is not positive definite, even after adding jitter.")
    return np.linalg.cholesky(clamp_for_pd(0.5 * (precision + precision.T)))  # ensure positive definiteness before Cholesky decomposition

def whiten(L, v):
    """ Whitens a vector v using the Cholesky factor L of the precision matrix. """
    return L.T @ v

def unwhiten(L, z):
    """ Unwhitens a vector z using the Cholesky factor L of the precision matrix. """
    return solve_triangular(L.T, z, lower=False)

def whiten_matrix(L, M):
    """ Whitens a matrix M using the Cholesky factor L of the precision matrix. """
    half = solve_triangular(L, M, lower=True)           # L^-1 @ M
    return solve_triangular(L, half.T, lower=True).T    # (L^-1 @ (L^-1 @ M).T).T = L^-1 @ M @ L^-T

def unwhiten_matrix(L, S):
    """ Unwhitens a matrix S using the Cholesky factor L of the precision matrix. """
    return L @ S @ L.T

def whiten_precision(L, Lambda):
    """ Express a precision matric in the whitened z-space as H = log(L^-1 @ Lambda @ L^-T). """
    S = whiten_matrix(L, Lambda)
    eigvals, eigvecs = np.linalg.eigh(0.5 * (S + S.T))  
    eigvals = np.maximum(eigvals, np.exp(-cfg.max_h_entry))
    return (eigvecs * np.log(eigvals)) @ eigvecs.T

def unwhiten_precision(L, H):
    """ Recover the precision matrix from its whitened log form: Lambda = L @ exp(H) @ L^T. """
    eigvals, eigvecs = np.linalg.eigh(0.5 * (H + H.T))
    return unwhiten_matrix(L, (eigvecs * np.exp(eigvals)) @ eigvecs.T)

def predicted_precision(L_prev, residual_lambda):
    """ Prediction for the whitened log-precision H, as flat lower-triangular values.
     L_prev is the Cholesky factor of predicted_lambda, so the predicted S is the identity and predicted H is 0. """
    
    predicted_values = np.zeros( t.num_chol_params(L_prev.shape[0]) )
    residual_S = whiten_matrix(L_prev, residual_lambda)
    predicted_scales = np.maximum( np.abs( t.flatten_lower(residual_S) ), cfg.min_chol_scale )
    return predicted_values, predicted_scales

# def lambda_from_chol(L: np.ndarray) -> np.ndarray:
#     """ Reconstruct the precision matrix from its Cholesky factor. """
#     return L @ L.T

# def clamp_chol_diagonal(L: np.ndarray) -> np.ndarray:
#     """ Force diagonal entries positive so L @ L.T stays p.d. after quantisation. """
#     L = L.copy()
#     diagonal = np.diag(L).copy()
#     np.fill_diagonal(L, np.maximum(diagonal, cfg.min_chol_diag))
#     return L

def clamp_for_pd(M: np.ndarray, margin: float=1e-9) -> np.ndarray:
    """ Clamp a matrix to ensure it is positive definite by flooring its eigenvalues. """
    # diagonal = np.diag(M)
    # bound = margin * np.sqrt(np.outer(diagonal, diagonal))
    # return np.clip(M, -bound, bound)

    M = 0.5 * (M + M.T) # ensure symmetry
    eigvals, eigvecs = np.linalg.eigh(M)
    max_abs_eig = max( np.max( np.abs(eigvals) ), cfg.min_chol_scale**2 )  # let scale be the largest absolute eigenvalue, normalised by the minimum Cholesky scale
    floor = margin * max_abs_eig             # 
    eigvals = np.maximum(eigvals, floor)
    return (eigvecs * eigvals) @ eigvecs.T


