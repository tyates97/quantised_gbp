# global libraries
from __future__ import annotations
import numpy as np

# local libraries
import config as cfg

DIM               = 3                                           # dimension of tangent space in SE(2)
_SKEW_SYM         = np.array([[0.0, -1.0], [1.0, 0.0]])
_CLOSED_FORM_TOL  = 1e-3                                        # if theta is below this, we'll use taylor series, as closed form is unstable

def wrap(angle):
    """ Wraps an angle to [-pi, pi] """
    return (angle + np.pi) % (2 * np.pi) - np.pi

def rotation(theta: float) -> np.ndarray:
    """ Returns the rotation matrix for a given angle theta """
    cos, sin = np.cos(theta), np.sin(theta)
    return np.array([[cos, -sin], [sin, cos]])

def from_xytheta(x: float, y: float, theta: float) -> np.ndarray:
    """ Build the 3x3 pose from a position & heading """
    X         = np.eye(DIM)
    X[:2, :2] = rotation(theta)
    X[0, 2]   = x
    X[1, 2]   = y
    return X

def to_xytheta(X: np.ndarray) -> tuple[float, float, float]:
    """ Extract the position & heading from a 3x3 pose """
    x     = X[0, 2]
    y     = X[1, 2]
    theta = np.arctan2(X[1, 0], X[0, 0])
    return x, y, theta

def inverse(X: np.ndarray) -> np.ndarray:
    """ Inverts a 3x3 pose. Micro-Lie eq 154. """
    R, t          = X[:2, :2], X[:2, 2]
    X_inv         = np.eye(DIM)
    X_inv[:2, :2] = R.T
    X_inv[:2, 2]  = -R.T @ t
    return X_inv

def V(theta: float) -> np.ndarray:
    """ Computes the V matrix for a given angle theta. Micro-Lie eq 158. """
    if abs(theta) < _CLOSED_FORM_TOL:
        sin_over_theta = 1 - theta**2/6.0
        cos_over_theta = theta/2.0 - theta**3/24.0
        return  (sin_over_theta) * np.eye(2)  +  (cos_over_theta) * _SKEW_SYM
    else:
        return (np.sin(theta)/theta) * np.eye(2) + ((1-np.cos(theta))/theta) * _SKEW_SYM

def W(theta: float) -> np.ndarray:
    """ Computes the W matrix for a given angle theta. """
    if abs(theta) < _CLOSED_FORM_TOL:
        return np.array( (0.5 - theta**2/24.0) * np.eye(2) + (theta/6.0 - theta**3/120.0) * _SKEW_SYM )

    sin, cos = np.sin(theta), np.cos(theta)
    return np.array( [[ 1-cos, sin-theta ], [theta-sin, 1-cos]]) / theta**2

def Exp(xi: np.ndarray) -> np.ndarray:
    """ Tangent vector (x,y,theta) to 3x3 pose. Micro-Lie eq 156. """
    rho   = np.asarray(xi, float)[:2]    # [x, y]
    theta = float(xi[2])                 
    R     = rotation(theta)              # [[cos, -sin], [sin, cos]]

    M         = np.eye(DIM)
    M[:2, :2] = R
    M[:2, 2]  = V(theta) @ rho
    return M

def Log(X: np.ndarray) -> np.ndarray:
    """ 3x3 SE(2) pose to tangent vector (x,y,theta). Micro-Lie eq 157. """
    R, t   = X[:2, :2], X[:2, 2]
    theta  = np.arctan2(R[1, 0], R[0, 0])

    xi     = np.zeros(DIM)
    xi[:2] = np.linalg.solve(V(theta), t)
    xi[2]  = theta
    return xi

def adjoint(X: np.ndarray) -> np.ndarray:
    """ Computes the adjoint of a 3x3 pose. Micro-Lie eq 159.
        The Adjoint warps a tangent vector in the local frame to a tangent vector in the global frame. """
    R, t = X[:2, :2], X[:2, 2]
    adj = np.eye(DIM)
    adj[:2, :2] = R
    adj[:2, 2] = - _SKEW_SYM @ t
    return adj

def left_jacobian(xi: np.ndarray):
    """ Computes the left Jacobian of an SE(2) element. Micro-Lie eq 164. """
    rho   = np.asarray(xi, float)[:2]    # [x, y]
    theta = float(xi[2])

    Jl         = np.eye(DIM)
    Jl[:2, :2] = V(theta)                # [[sin/theta, (cos-1)/theta], [(1-cos)/theta, sin/theta]]
    # Jl[0, 2]   =  (theta*rho[0] + rho[1] - rho[1]*np.cos(theta) - rho[0]*np.sin(theta)) / theta**2 # while correct, not robust to small theta.
    # Jl[1, 2]   = (-rho[0] + theta*rho[1] + rho[0]*np.cos(theta) - rho[1]*np.sin(theta)) / theta**2
    Jl[:2, 2]  = -W(theta) @ (_SKEW_SYM @ rho)
    return Jl

def right_jacobian(xi: np.ndarray):
    """ Computes the right Jacobian of an SE(2) element. Micro-Lie eq 163. """
    rho   = np.asarray(xi, float)[:2]    # [x, y]
    theta = float(xi[2])

    Jr         = np.eye(DIM)
    Jr[:2, :2] = V(theta).T                # [[sin/theta, (1-cos)/theta], [(cos-1)/theta, sin/theta]]
    # Jr[0, 2]   = (theta*rho[0] - rho[1] + rho[1]*np.cos(theta) - rho[0]*np.sin(theta)) / theta**2
    # Jr[1, 2]   = (rho[0] + theta*rho[1] - rho[0]*np.cos(theta) - rho[1]*np.sin(theta)) / theta**2
    Jr[:2, 2]  = W(-theta) @ (_SKEW_SYM @ rho)
    return Jr

def inv_left_jacobian(xi): return np.linalg.inv(left_jacobian(xi))
def inv_right_jacobian(xi): return np.linalg.inv(right_jacobian(xi))

def plus(X, xi):
    """ Computes the SE(2) plus operation, using right-notation (local). Micro-Lie eq 25. """
    return X @ Exp(xi)

def minus(X, Y):
    """ Computes the SE(2) minus operation, using right-notation (local). Micro-Lie eq 26. 
        Y ⊖ X. """
    return Log(inverse(X) @ Y)

################# CHANGING REFERENCE FRAME #############################

def warp_point(X_from: np.ndarray, X_to: np.ndarray, xi: np.ndarray=None):
    """ Warps tangent co-ordinate xi (default: origin) from X_from to X_to. 
    Returns the new co-ordinate and the jacobian of the transform from old tangent space to new. """

    if xi is None:
        xi = np.zeros(DIM)  # xi is origin

    X_from_in_to = inverse(X_to) @ X_from                            # gives you X_from in the frame of X_to
    xi_new       = Log(X_from_in_to @ Exp(xi))                       # convert xi to SE(2), transform it by the new point, then convert back to tangent space
    J            = inv_right_jacobian(xi_new) @ right_jacobian(xi)   # M = d(xi_new)/d(xi). Built via the chain rule.
    return xi_new, J


def _floored_inverse(M: np.ndarray, floor_scale: float = None) -> np.ndarray:
    """ Inverse, with eigenvalues floored at floor_scale * largest. """
    floor_scale = cfg.message_rcond_scale if floor_scale is None else floor_scale
    M = 0.5 * (M + M.T)
    eigvals, eigvecs = np.linalg.eigh(M)
    floor = floor_scale * max(np.max(np.abs(eigvals)), 1e-300)
    eigvals = np.maximum(eigvals, floor)
    return (eigvecs / eigvals) @ eigvecs.T


def warp_gaussian(eta, precision, X_from, X_to) -> tuple[np.ndarray, np.ndarray]:
    """ Warp the tangent space Gaussian from X_from to X_to. Return the new mean and precision. """
    if not np.any(precision):                                        # if precision is all zeros (uninitialised), return the same
        return eta, precision

    orig_covariance    = _floored_inverse(precision)
    orig_mean          = orig_covariance @ eta

    warped_mean, J     = warp_point(X_from, X_to, orig_mean)           # warp the mean
    warped_covariance  = J @ orig_covariance @ J.T                     # warp the covariance    
    warped_precision   = np.linalg.pinv(warped_covariance)#, rcond=rcond)
    warped_information = warped_precision @ warped_mean
    return warped_information, warped_precision


################### FACTOR RESIDUALS & JACOBIANS ########################

def pairwise_residual(X_i, X_j, Z):
    """ Computes the residual between two poses, given a measurement Z. Micro-lie between eqs 105 & 106. """
    residual = minus(Z,  inverse(X_i) @ X_j )          # residual of the pairwise factor     
    J_j      = inv_right_jacobian(residual)            # jacobian of residual w.r.t. x_j
    J_i      = -J_j @ adjoint(inverse(X_j) @ X_i)      # jacobian of residual w.r.t. x_i     
    return residual, J_i, J_j

def range_bearing(X_i, X_j):
    """ Range and bearing of X_j's origin, observed in X_i's body frame. """
    R_i, t_i = X_i[:2, :2], X_i[:2, 2]
    p        = R_i.T @ (X_j[:2, 2] - t_i)                         # position of j in i's frame
    return float(np.linalg.norm(p)), float(np.arctan2(p[1], p[0]))

def range_bearing_residual(X_i, X_j, z):
    """ Range-bearing of X_j observed from X_i's frame, against measurement z = (range, bearing).
        Returns the residual and jacobians w.r.t. X_i and X_j. """
    R_i, t_i = X_i[:2, :2], X_i[:2, 2]
    R_j, t_j = X_j[:2, :2], X_j[:2, 2]

    p        = R_i.T @ (t_j - t_i)                         # position of j in i's frame
    r        = max(np.linalg.norm(p), 1e-9)                # range
    bearing  = np.arctan2(p[1], p[0])                      # bearing
    residual = np.array([r - z[0], wrap(bearing - z[1])])  # residual of the range-bearing factor

    J_rb_p   = np.vstack([p / r,                           # d(range)   / dp
                        (_SKEW_SYM @ p) / r**2])           # d(bearing) / dp   =  [ -p_y, p_x ] / r^2
    J_p_i    = np.hstack([-np.eye(2), (-_SKEW_SYM @ p).reshape(2,1)]) # dp / d(xi_i)
    J_p_j    = np.hstack([ R_i.T @ R_j, np.zeros((2,1))])             # dp / d(xi_j)

    return residual, J_rb_p @ J_p_i, J_rb_p @ J_p_j

def prior_residual(X_i, Z):
    """ Returns the residual of the prior factor with its jacobian. """
    residual = minus(Z, X_i)                           # residual of the prior factor
    J_i      = inv_right_jacobian(residual)            # jacobian of residual w.r.t. x_i
    return residual, J_i