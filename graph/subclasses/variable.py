# global classes
from __future__  import annotations
from dataclasses import dataclass, field
from typing      import List, TYPE_CHECKING

# global libraries
import numpy         as np
import config        as cfg

# relative classes - only import relative classes for type checking (avoids circular import issues at runtime)
if TYPE_CHECKING:                                           
    from .factors    import PriorFactor, PairwiseFactor
    from .edge       import Edge

# relative libraries
from quantisation import distortion as d
from quantisation import message_packing as mp
import graph.se2  as se2


@dataclass(slots=True)
class Variable:
    id:                   str
    kind:                 str        = "var"
    robot_id:             int        = 0
    index:                int        = 0
    time_index:           int        = 0
    is_landmark:          bool       = False
    active:               bool       = True

    # localisation
    position:             tuple[float, float] = (0.0, 0.0)
    mean:                 np.ndarray = field(default_factory=lambda: np.zeros(cfg.state_dim))
    variance:             np.ndarray = field(default_factory=lambda: (cfg.variable_sigma**2) * np.identity(cfg.state_dim, dtype=float)) 
    pose:                 np.ndarray = field(default_factory=lambda: np.eye(3))  # SE(2) pose (mean lives in tangent space)
    gt_pose:              np.ndarray = field(default_factory=lambda: np.eye(3))  
    information:          np.ndarray = field(init=False)
    precision:            np.ndarray = field(init=False)
    neighbours:           List[PriorFactor|PairwiseFactor] = field(default_factory=list)  # list of connected factors
    connected_edges:      List[Edge] = field(default_factory=list)                        # list of connected edges
    
    # bookkeeping
    messages_sent:        int        = 0
    bits_sent:            int        = 0
    gt_mean:              np.ndarray = field(default_factory=lambda: np.zeros(cfg.state_dim))
    previous_mean:        np.ndarray = field(default_factory=lambda: np.zeros(cfg.state_dim))
    previous_variance:    np.ndarray = field(default_factory=lambda: np.zeros((cfg.state_dim, cfg.state_dim)))
    last_step:            np.ndarray = field(default_factory=lambda: np.zeros(cfg.state_dim))
    converged:            bool       = False
    has_received_message: bool       = False
    
    
    def __post_init__(self):
        self.precision   = np.linalg.inv(self.variance)
        self.information = self.precision @ self.mean

    def to_element(self) -> dict:
        element = {"data": 
                   {"id": self.id, 
                    "type": "var"}
                }
        x, y = self.position; 
        element["position"] = {"x": float(x), "y": float(y)}
        
        if cfg.graph_type=="grid":
            if not self.has_received_message:
                element["data"]["val"] = cfg.grid_error_scale
            else:
                error = np.linalg.norm(se2.minus(self.pose, self.gt_pose)) if cfg.use_se2() else np.linalg.norm(self.mean - self.gt_mean)
                element["data"]["val"] = error 
        
        return element
    
    def check_convergence(self):
        if cfg.use_se2():
            self.converged = ( np.linalg.norm(self.last_step) < cfg.convergence_tolerance and np.allclose(self.variance, self.previous_variance, atol=cfg.convergence_tolerance) )
            return

        if np.allclose(self.mean, self.previous_mean, atol=cfg.convergence_tolerance) and np.allclose(self.variance, self.previous_variance, atol=cfg.convergence_tolerance):
            self.converged = True
        else:
            self.converged = False
    
    def update_belief(self):
        # book-keeping
        self.previous_mean     = self.mean.copy()
        self.previous_variance = self.variance.copy()
        
        # Update belief using summed messages
        total_information = np.zeros(cfg.state_dim)
        total_precision   = np.zeros((cfg.state_dim, cfg.state_dim))
        for edge in self.connected_edges:
            if edge.has_new_message_to_var:
                unpacked_information, unpacked_precision = mp.unpack_message(edge, to_var=True)
                edge.update_prediction(unpacked_information, unpacked_precision, to_var=True)
                edge.has_new_message_to_var = False
                edge.use_var_prediction     = True
            elif edge.use_var_prediction:       # if edge is initialised
                unpacked_information, unpacked_precision = edge.warp_to_node(edge.old_eta_to_var, edge.old_lambda_to_var, to_var=True)
            else:
                continue    # skip uninitialised edges

            total_precision          += unpacked_precision
            total_information        += unpacked_information
            self.has_received_message = True

        self.information = total_information
        self.precision   = total_precision

        self.variance = np.linalg.pinv(self.precision)
        self.mean     = self.variance @ self.information

        if cfg.use_se2():
            # retract onto manifold, then re-centre belief on new pose   
            step                             = self.mean
            new_pose                         = se2.plus(self.pose, step)
            self.information, self.precision = se2.warp_gaussian(self.information, self.precision, self.pose, new_pose)
            self.pose                        = new_pose
            self.variance                    = np.linalg.pinv(self.precision)
            self.mean                        = self.variance @ self.information
            self.last_step                   = step

        self.check_convergence()
        pass

    def pass_messages(self, current_iteration: int):

        for target_edge in self.connected_edges:
            target_edge.updated_in_last_iteration = False
            
            if getattr(target_edge.factor_neighbour, "kind") == "prior":
                continue    # skip priors, no point sending anything back to it

            if not target_edge.factor_neighbour.active:
                continue    # skip inactive factors
            
            # Initialise message
            new_information = np.zeros(cfg.state_dim)
            new_precision   = np.zeros((cfg.state_dim, cfg.state_dim))
            
            # Add messages from all edges except target edge
            other_edges = [edge for edge in self.connected_edges if edge is not target_edge]
            for edge in other_edges:
                if edge.use_var_prediction: # if edge is initialised
                    old_eta_to_var_warped, old_lambda_to_var_warped = edge.warp_to_node(edge.old_eta_to_var, edge.old_lambda_to_var, to_var=True)
                    new_information    += old_eta_to_var_warped
                    new_precision      += old_lambda_to_var_warped
                    
            # skip sending zero-information messages if no messages received yet            
            if np.allclose(new_information, 0.0) and np.allclose(new_precision, 0.0):
                continue    

            # Retrieve old message
            if target_edge.use_factor_prediction: # if edge is initialised, use cached value
                old_eta_to_factor_warped, old_lambda_to_factor_warped = target_edge.warp_to_node(target_edge.old_eta_to_factor, target_edge.old_lambda_to_factor, to_var=False)
                old_information = old_eta_to_factor_warped
                old_precision   = old_lambda_to_factor_warped
            else:                                 # else unpack old message
                old_information, old_precision = mp.unpack_message(target_edge, to_var=False)

            bits_this_message = 0

            if cfg.event_driven:
                should_send = d.should_send(new_information, new_precision, old_information, old_precision)
            else:
                should_send = True

            if should_send:
                target_edge.new_mu_bits_to_factor, target_edge.new_lambda_bits_to_factor = mp.pack_message(new_information, new_precision, target_edge, to_var=False)
                bits_this_message += mp.count_bits(target_edge.new_mu_bits_to_factor)
                bits_this_message += mp.count_bits(target_edge.new_lambda_bits_to_factor)

            if bits_this_message > 0:
                self.messages_sent    += 1
                self.bits_sent        += bits_this_message
                target_edge.bits_sent += bits_this_message
                target_edge.updated_in_last_iteration = True
                target_edge.has_new_message_to_factor = True
                