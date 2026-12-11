# global classes
from __future__  import annotations
from dataclasses import dataclass, field
from typing      import Dict, List

# global libraries
import numpy as np

# relative libraries
import config as cfg
from graph                     import se2
from graph.factor_graph        import FactorGraph
from graph.subclasses.variable import Variable


############# TRAJECTORIES ########################

def circular_trajectory(num_steps: int, radius: float, phase: float = 0.0, centre=(0.0, 0.0), direction: int = 1) -> List[np.ndarray]:
    """ Generates a circular trajectory in SE(2) """
    poses = []
    for step in range(num_steps):
        theta = ( direction * 2.0 * np.pi * step / num_steps ) + phase
        x     = centre[0] + radius * np.cos(theta)
        y     = centre[1] + radius * np.sin(theta)
        pose  = se2.from_xytheta(x, y, theta + direction * np.pi/2.0)
        poses.append(pose)
    return poses


def figure_eight_trajectory(num_steps: int, radius: float, phase: float = 0.0, centre=(0.0, 0.0)) -> List[np.ndarray]:
    """ Generates a figure-eight trajectory in SE(2) """
    poses = []
    for step in range(num_steps):
        theta = ( 2.0 * np.pi * step / num_steps ) + phase
        x     = centre[0] + radius * np.cos(theta)
        y     = centre[1] + radius * np.sin(2.0 * theta) / 2.0
        dx    = - radius * np.sin(theta)
        dy    = radius * np.cos(2.0 * theta)
        pose  = se2.from_xytheta(x, y, np.arctan2(dy, dx))
        poses.append(pose)
    return poses


############### THE WEB ####################

@dataclass
class RobotWeb:
    """ A web of robots, each with a trajectory and a set of priors. """
    graph:        FactorGraph
    trajectories: Dict[int, List[np.ndarray]]
    latest:       Dict[int, Variable]         = field(default_factory=dict)
    landmark_ids: List[int]                   = field(default_factory=list)
    step_index:   int                         = 0

    def odometry_precision(self) -> np.ndarray:
        return np.diag([1.0 / cfg.odometry_xy_sigma**2,
                        1.0 / cfg.odometry_xy_sigma**2,
                        1.0 / cfg.odometry_theta_sigma**2])

    def sensor_precision(self) -> np.ndarray:
        return np.diag([1.0 / cfg.range_sigma**2, 1.0 / cfg.bearing_sigma**2])

    def advance(self) -> bool:
        """ Every robot takes one step. New variable + an odometry factor. """
        self.step_index += 1
        sigma_z_inv      = self.odometry_precision()
        noise_scale      = np.array([cfg.odometry_xy_sigma, cfg.odometry_xy_sigma, cfg.odometry_theta_sigma])
        moved            = False

        for robot_id, path, in self.trajectories.items():
            if self.step_index >= len(path):
                continue

            previous  = self.latest[robot_id]
            increment = se2.minus(path[self.step_index - 1], path[self.step_index])
            odometry  = increment + cfg.rng.normal(scale=noise_scale)
            noise     = cfg.rng.normal(scale=noise_scale)

            # robot can't see it's own drift. GT carries the noise, but factor it puts in graph doesn't.
            variable  = self.graph.add_pose_variable(robot_id, self.step_index, se2.plus(previous.pose, odometry))
            variable.gt_pose = path[self.step_index].copy() #se2.plus(previous.gt_pose, increment + noise)
            variable.gt_mean = np.asarray(se2.to_xytheta(variable.gt_pose), dtype=float)

            self.graph.add_measurement(previous, variable, se2.Exp(odometry), model="between", sigma_z_inv=sigma_z_inv)
            self.latest[robot_id] = variable
            moved = True

        self.graph.converged = False
        return moved

    def measure(self) -> int:
        """ Range-bearing observations between anything inside sensor range. """
        sigma_z_inv  = self.sensor_precision()
        observers    = [v for rid, v in self.latest.items() if rid not in self.landmark_ids]
        observations = 0
        seen_pairs   = set()

        for observer in observers:
            for target_id, target in self.latest.items():
                if target_id == observer.robot_id:
                    continue
                if not cfg.mutual_observations:
                    pair = tuple(sorted((observer.robot_id, target_id)))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                true_range, true_bearing = se2.range_bearing(observer.gt_pose, target.gt_pose)
                if not (0.1 < true_range < cfg.communication_range):
                    continue

                measurement = np.array([
                    true_range + cfg.rng.normal(scale=cfg.range_sigma),
                    se2.wrap(true_bearing + cfg.rng.normal(scale=cfg.bearing_sigma))
                ])
                self.graph.add_measurement(observer, target, measurement, model="range_bearing", sigma_z_inv=sigma_z_inv, is_radio=True)

                observations += 1

        return observations

    def run(self, num_iterations: int = None):
        self.graph.run_gbp(num_iterations or cfg.gbp_iterations_per_step)

############### CONSTRUCTION ####################

def build_robot_web(num_robots: int = None, num_landmarks: int = None, num_steps: int = None) -> RobotWeb:
    """ N robots on fixed interleaved circles, anchored by L surveyed landmarks. """
    if not cfg.use_se2():
        raise ValueError("RobotWeb only supports SE(2) graphs.")

    num_robots    = num_robots    if num_robots    is not None else cfg.num_robots
    num_landmarks = num_landmarks if num_landmarks is not None else cfg.num_landmarks
    num_steps     = num_steps     if num_steps     is not None else cfg.steps_per_trajectory

    # size entropy coder from noises we already know.
    largest_precision    = max(1.0 / cfg.range_sigma**2,       1.0 / cfg.bearing_sigma**2,
                               1.0 / cfg.odometry_xy_sigma**2, 1.0 / cfg.odometry_theta_sigma**2,
                               1.0 / cfg.anchor_sigma**2,      1.0 / cfg.anchor_theta_sigma**2)
    cfg.max_chol_diag    = float(2.0 * np.sqrt(largest_precision))
    cfg.max_chol_offdiag = cfg.max_chol_diag
    cfg.max_precision_entry = float(2.0 * largest_precision)

    graph        = FactorGraph()
    trajectories = {}
    latest       = {}
    landmark_ids = []

    # robots: each on its own radius and phase
    anchor_variance = np.diag([cfg.anchor_sigma**2, cfg.anchor_sigma**2, cfg.anchor_theta_sigma**2])
    for robot_id in range(num_robots):
        radius = cfg.web_radius + (robot_id - (num_robots - 1) / 2.0 ) * cfg.web_radius_spread
        path   = circular_trajectory(num_steps, radius,
                                     phase = 2.0 * np.pi * robot_id / num_robots,
                                     direction = 1 if robot_id % 2 == 0 else -1)
        trajectories[robot_id] = path

        variable         = graph.add_pose_variable(robot_id, 0, path[0])
        variable.gt_pose = path[0].copy()
        variable.gt_mean = np.asarray(se2.to_xytheta(path[0]), dtype=float)

        # the robot's own estimate of where it started is noisy. gt is not.
        prior_pose = se2.plus(path[0], cfg.rng.normal(scale=[cfg.anchor_sigma, cfg.anchor_sigma, cfg.anchor_theta_sigma]))
        graph.add_prior(variable, prior_pose, anchor_variance)
        latest[robot_id] = variable

    # landmarks: heading is unobservable, so theta block is anchored at odometry scale.
    landmark_variance = np.diag([cfg.landmark_sigma**2, cfg.landmark_sigma**2, cfg.odometry_theta_sigma**2])
    for l in range(num_landmarks):
        landmark_id = num_robots + l
        angle       = 2.0 * np.pi * l / max(num_landmarks, 1)
        pose        = se2.from_xytheta(cfg.landmark_radius * np.cos(angle), 
                                       cfg.landmark_radius * np.sin(angle), 0.0)

        variable         = graph.add_pose_variable(landmark_id, 0, pose, is_landmark=True)
        variable.gt_pose = pose.copy()
        variable.gt_mean = np.asarray(se2.to_xytheta(pose), dtype=float)
        graph.add_prior(variable, pose, landmark_variance)

        latest[landmark_id] = variable
        landmark_ids.append(landmark_id)

    web = RobotWeb(graph=graph, trajectories=trajectories, latest=latest, landmark_ids=landmark_ids)
    web.measure()
    graph.calculate_energy()
    return web


############### METRICS #####################

def translation_ate(graph: FactorGraph) -> float:
    errors = [np.linalg.norm(np.asarray(se2.to_xytheta(var.pose))[:2] - np.asarray(se2.to_xytheta(var.gt_pose))[:2]) for var in graph.variables if not var.is_landmark]
    return float(np.sqrt(np.mean(np.square(errors)))) if errors else 0.0

def rotation_ate(graph: FactorGraph) -> float:
    errors = [abs(se2.wrap(se2.to_xytheta(var.pose)[2] - se2.to_xytheta(var.gt_pose)[2])) for var in graph.variables if not var.is_landmark]
    return float(np.sqrt(np.mean(np.square(errors)))) if errors else 0.0
