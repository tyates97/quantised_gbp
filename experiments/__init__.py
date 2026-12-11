SCALAR_GRID = dict(state_dim=1, lie_groups=False, linear_factors=True, loopy=True, graph_type="grid", num_variables=100, num_priors=17, event_driven=False, send_cholesky=True, parameter_bit_budget=32,
                   message_damping=0.0, freeze_predictions=False)


############## EX0: DISTORTION METRIC (STATIC, SCALAR) #################
" A scalar 10x10 grid, allocated exhaustively. Only distortion metric changes. "

EX0_GRID = dict(**SCALAR_GRID, number_representation="entropy", prediction_distribution="cauchy", prediction_scale="unit", whiten_messages=True)

DISTORTION_SCHEMES = {
    "parameter MSE": dict(distortion_metric="parameter_mse"),
    "message D_KL":  dict(distortion_metric="true_kl"),
    "2nd-order D_KL":dict(distortion_metric="second_order_kl"),
}

############## EX1A: PREDICTIVE CODING (STATIC) #################
" A static, scalar graph "

SCHEMES = {
    "predictive (gaussian)":  dict(number_representation="entropy", prediction_distribution="gaussian"),
    "predictive (laplacian)": dict(number_representation="entropy", prediction_distribution="laplacian"),
    "predictive (cauchy)":    dict(number_representation="entropy", prediction_distribution="cauchy"),
    # "fang-li":                dict(number_representation="fang-li-allocated"),
}


############## EX1B.1: PREDICTIVE CODING TAILS (DYNAMIC) #################
" A dynamic, vector, non-linear, Lie-group graph. Testing effect of light -> heavy tails. "

STUDENT_T_DOFS = [float("inf"), 10.0, 5.0, 3.0, 1.0, 0.5, 0.25]

def _dof_label(dof: float) -> str:
    if dof == float("inf"): return "normal (v=inf)"
    if dof == 1.0:          return "cauchy (v=1)"
    return f"student-t (v={dof})"

DYNAMIC_SCHEMES = {_dof_label(dof): dict(number_representation="entropy", prediction_distribution="student-t", student_t_dof=dof) for dof in STUDENT_T_DOFS}
# DYNAMIC_SCHEMES["fang-li (whitened, allocated)"] = dict(number_representation="fang-li-allocated")


############## EX1B.2: PREDICTIVE CODING SCALE (DYNAMIC) #################
" A dynamic, vector, non-linear, Lie-group graph. Testing effect of prediction distribution scale. "

SCALE_SCHEMES = {
    "cauchy (sigma = 1)":    dict(number_representation="entropy", prediction_distribution="cauchy", prediction_scale="unit"),
    "cauchy (sigma = |dz|)": dict(number_representation="entropy", prediction_distribution="cauchy", prediction_scale="residual")
}



########### EX4: ROBOT WEB ###########################
""" The schemes compared in ex4. Keys double as UI labels in app/robot_web_app.py. """

FLOAT64 = dict(information_mantissa_bits=52, information_exponent_bits=11, information_exponent_bias=1023,
               precision_mantissa_bits  =52, precision_exponent_bits  =11, precision_exponent_bias  =1023)
FLOAT32 = dict(information_mantissa_bits=23, information_exponent_bits=8,  information_exponent_bias=127,
               precision_mantissa_bits  =23, precision_exponent_bits  =8,  precision_exponent_bias  =127)
FLOAT16 = dict(information_mantissa_bits=10, information_exponent_bits=5,  information_exponent_bias=15,
               precision_mantissa_bits  =10, precision_exponent_bits  =5,  precision_exponent_bias  =15)

# Applied before every run, so a worker reused across methods never inherits stale settings.
DEFAULTS = dict(number_representation="entropy", event_driven=False, send_cholesky=True, parameter_bit_budget=32, prediction_scale ="unit", whiten_messages=False, uniform_bits=12, **FLOAT64)

BASELINES = {
    "ours (whitened, allocated, unit-variance)":       dict(number_representation="entropy", bit_allocation_strategy="scalar_search", whiten_messages = True, parameter_bit_budget=32, prediction_scale="unit"),
    "ours (whitened, allocated)":       dict(number_representation="entropy", bit_allocation_strategy="scalar_search", whiten_messages = True, parameter_bit_budget=32, prediction_scale="residual"),
    "ours (whitened, round-robin)":     dict(number_representation="entropy", bit_allocation_strategy="round_robin",   whiten_messages = True, parameter_bit_budget=32, prediction_scale="residual"), 
    # "ours (unwhitened, allocated)":     dict(number_representation="entropy", bit_allocation_strategy="scalar_search", whiten_messages = False,parameter_bit_budget=32, prediction_scale="residual"),
    "ours (unwhitened, round-robin)":   dict(number_representation="entropy", bit_allocation_strategy="round_robin",   whiten_messages = False,parameter_bit_budget=32, prediction_scale="residual"),    
    "uniform quantiser (16-bit)":       dict(number_representation="uniform", event_driven=True,  uniform_bits=16),
    "float16 (event-driven)":           dict(number_representation="float",   event_driven=True,  float_eigenvalue_floor=True, **FLOAT16),
    "float32 (event-driven)":           dict(number_representation="float",   event_driven=True,  float_eigenvalue_floor=True, **FLOAT32),
    "float64 (event-driven)":           dict(number_representation="float",   event_driven=True,  float_eigenvalue_floor=True, **FLOAT64),
    "float64 (always send)":            dict(number_representation="float",   event_driven=False, float_eigenvalue_floor=True, **FLOAT64),
}