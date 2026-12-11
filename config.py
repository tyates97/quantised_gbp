# global libraries
import numpy as np

# Random number generation
seed                    = 42
rng                     = np.random.default_rng(seed=seed)

# define variables
num_variables           = 10*10#*10
num_priors              = 17

# node positions
default_max_radius      = 300
default_min_radius      = 100
ring_radius             = 300
grid_spacing            = 80         # spacing between adjacent nodes
min_prior_sigma         = 0.1
max_prior_sigma         = 10
min_prior_lambda        = 1e-12
max_prior_lambda        = 5
max_prior_eta           = 225 #max_prior_lambda*default_max_radius # to avoid enormous support for eta, hard-coding wide limits.
min_prior_eta           = min_prior_lambda*default_min_radius

# cholesky parameterisation bounds
min_chol_diag    = np.sqrt(min_prior_lambda)  # 1e-6
min_chol_scale   = 0.01

max_chol_diag    = 2 * np.sqrt((max_prior_lambda + min_prior_lambda)/2) - min_chol_diag  # root(5)
max_chol_offdiag = max_chol_diag              # root(5)

max_h_entry = np.log(100.0)                   # entries are log-ratios against the last-sent precision: a 100x change
# min_s_diag       = 1e-6
# max_s_diag       = 100.0
# max_s_offdiag    = max_s_diag


# Belief settings
state_dim                 = 3
loopy                     = True      # False if state_dim == 1 else True   # set initial loopy value based on state dimensions 
pairwise_sigma            = 10 
range_sigma               = 10
bearing_sigma             = np.deg2rad(5.0)   # radians
variable_sigma            = 1000
convergence_tolerance     = 0.01
anisotropic_priors        = True
linear_factors            = True

# Lie Group Parameters
lie_groups                = True
odometry_step_length      = 33.0                # distance between consecutive poses  (what the robot believes it is doing)
odometry_turn_per_step    = 0.05                # rotation in radians per step        
pose_drift_per_step       = 0.6                 # systematic drift per step           (what the robot is actually doing, only used in priors.)
pose_theta_drift_per_step = 0.01                # systematic drift in radians per step
anchor_sigma              = 5.0                 # prior noise scale and declared prior sigma
anchor_theta_sigma        = np.deg2rad(5.0)     # priors
odometry_theta_sigma      = np.deg2rad(2.0)     # pairwise
max_tangent_theta         = np.pi               # maximum tangent angle for Lie group


# GBP iterations
time_per_iteration      = 500        # milliseconds

# uncertainty visualisation
uncertainty_min_px      = 6.0
uncertainty_max_px      = 500.0
num_sigmas              = 2.0        # number of standard deviations to represent in uncertainty ellipse
grid_error_scale        = 25.0       # max error value in grid graphs for visualisation colour (this value = red, 0 = green)

# visualisation defaults
show_gt                 = True
show_unc                = False
show_pw                 = False
show_priors             = True
show_labels             = False

# bit reduction strategies
message_damping         = 0.2
event_driven            = False
freeze_predictions      = False
precision_frequency     = 1
number_representation   = "entropy"         # "float"      | "entropy"
prediction_distribution = "cauchy"          # "gaussian"   | "laplacian"  | "cauchy" | "student-t" 
graph_type              = "grid"            # "ring"       | "grid"       | "pose"
bit_allocation_strategy = "scalar_search"   # "greedy"     | "exhaustive" | "water_filling" | "scalar_search" | "round_robin"
distortion_metric       = "fisher_information"     # "kl_divergence"      | "fisher_information"
prediction_scale        = "unit"            # "unit"       | "residual"
whiten_messages         = True
float_eigenvalue_floor  = False

# message payload shape
send_cholesky = True

# prediction distribution parameters
min_lambda_scale = 1e-3
min_mean_scale   = 1e-3

# Fixed bit parameters
information_bit_budget  = 32
precision_bit_budget    = 32
parameter_bit_budget    = 32
uniform_bits            = 12

min_precision_val         = 1/(max_prior_sigma**2)             # placeholders, updated after graph is created
max_precision_val         = 1/(min_prior_sigma**2)
min_information_val       = 0.1
max_information_val       = 10
information_mantissa_bits = 52            # also placeholders, set to default for 64 bits
information_exponent_bits = 11
information_exponent_bias = 1023
precision_mantissa_bits   = 52
precision_exponent_bits   = 11
precision_exponent_bias   = 1023
message_rcond_scale       = 1e-6

# # bitstream parameters
# eta_tolerance           = 0.1        # error tolerance for eta      (in multiples of sigma)
# lambda_tolerance        = 0.1        # error tolerance for lambda   (as a % of the value)

# bit reduction parameters
msg_tolerance             = 0.01       # bits
mse_tolerance             = 0.01       # mean-squared error
relinearisation_tolerance = 0.01       # SE(2) distance a neighbour must move before a factor relinearises
min_linearisation_range   = 5.0


# robot web parameters
num_robots              = 16
num_landmarks           = 3
steps_per_trajectory    = 10
gbp_iterations_per_step = 3
communication_range     = 300.0     
web_radius              = 300.0     # trajectory radius
web_radius_spread       = 20.0      # per-robot radius offset, so paths interleave
landmark_radius         = 280.0
landmark_sigma          = 0.5
odometry_xy_sigma       = 1.5   
mutual_observations     = True      # both robots in a pair observe each other
active_window           = 6         # trailing poses kept active. 0 disables windowing.

def use_se2() -> bool:
    """ Returns True if the current configuration is using SE(2) Lie groups. """
    return state_dim == 3 and lie_groups


##### Experimental parameters
# ex4_robot_web.ipynb
baseline_min_lambda  = 1e-9
max_precision_entry  = 5.0
fangli_step_fraction = 0.0078125      # fang-li: initial step, as a fraction of each parameter's static range
fangli_whitened_step = 1.0            # fang-li (whitened): initial step, in whitened units
student_t_dof        = 3.0            # student-t: degrees of freedom
# ov_sample_window    = 32        # Ortega-Vetterli: decoded samples retained per parameter
# ov_refit_interval   = 8         # ...new samples before re-fitting prediction
# ov_density_bins     = 256       # ...granularity of the estimated density
# ov_exact_max_bits   = 7         # ...Lloyd refinement at or below this rate


