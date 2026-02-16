'''
    Adapted from course 16831 (Statistical Techniques).
    Initially written by Paloma Sodhi (psodhi@cs.cmu.edu), 2018
    Updated by Wei Dong (weidong@andrew.cmu.edu), 2021
'''

import numpy as np
import math
import time
from pathlib import Path
from matplotlib import pyplot as plt
from scipy.stats import norm

from map_reader import MapReader


class SensorModel:
    """
    References: Thrun, Sebastian, Wolfram Burgard, and Dieter Fox. Probabilistic robotics. MIT press, 2005.
    [Chapter 6.3]
    """
    def __init__(self, occupancy_map):
        """
        TODO : Tune Sensor Model parameters here
        The original numbers are for reference but HAVE TO be tuned.
        """
        self._z_hit = 2.5
        self._z_short = 0.6
        self._z_max = 0.705
        self._z_rand = 700

        self._sigma_hit = 25
        self._lambda_short = 0.005

        # Used in p_max and p_rand, optionally in ray casting
        self._max_range = 1000

        # Laser is 25cm forward of the robot center (see data/README.txt)
        self._laser_offset_cm = 25.0

        # Used for thresholding obstacles of the occupancy map
        self._min_probability = 0.35

        # Used in sampling angles in ray casting
        self._subsampling = 5

        # If True, show debug plot in evaluate()
        self._debug_plot = False

        # Build a lookup map based on the subsampling rate
        self.range_samples = 100
        self._laser_lookup = np.zeros((180//self._subsampling, self.range_samples, 2), dtype=int)

        # Build laser lookup in the *laser frame*.
        # The log format specifies 180 beams spanning 180 degrees, starting from the right and going left (CCW).
        # i.e., angles are approximately [-90, +89] degrees relative to the robot's forward direction.
        angles_deg = np.linspace(-90, 90, 180, dtype=np.float32)[:: self._subsampling]
        self._laser_angles_rad = np.deg2rad(angles_deg)
        for i, angle_rad in enumerate(self._laser_angles_rad):
            end_x = self._max_range * np.cos(angle_rad)
            end_y = self._max_range * np.sin(angle_rad)
            self._laser_lookup[i,:,:] = np.linspace(np.array([0, 0]), np.array([end_x, end_y]), self.range_samples, dtype=int)

        self.occupancy_map = occupancy_map

    def get_p_hit(self, z_true: np.ndarray, z: np.ndarray) -> np.ndarray:
        z_true_b, z_b = np.broadcast_arrays(z_true, z)
        sigma = float(self._sigma_hit)
        return (1.0 / (sigma * np.sqrt(2.0 * np.pi))) * np.exp(
            -0.5 * ((z_b - z_true_b) ** 2 / (sigma**2))
        )

    def get_p_max(self, z: np.ndarray) -> np.ndarray:
        z_arr = np.asarray(z)
        return (z_arr >= 0.99 * self._max_range).astype(np.float32)

    def get_p_rand(self, z: np.ndarray) -> np.ndarray:
        z_arr = np.asarray(z)
        max_bool = z_arr >= 0.99 * self._max_range
        p_rand = np.zeros_like(z_arr, dtype=np.float32)
        p_rand[~max_bool] = 1.0 / float(self._max_range)
        return p_rand

    def get_p_short(self, z_true: np.ndarray, z: np.ndarray) -> np.ndarray:
        z_true_b, z_b = np.broadcast_arrays(z_true, z)
        p_short = np.zeros_like(z_true_b, dtype=np.float32)
        mask = z_b < z_true_b
        lam = float(self._lambda_short)
        p_short[mask] = lam * np.exp(-(lam * z_b[mask]))
        return p_short

    def get_p_mix(self, z_true: np.ndarray, z: np.ndarray) -> np.ndarray:
        p_hit = self.get_p_hit(z_true, z)
        p_short = self.get_p_short(z_true, z)
        p_max = self.get_p_max(z)
        p_rand = self.get_p_rand(z)
        return self._z_hit * p_hit + self._z_max * p_max + self._z_rand * p_rand + self._z_short * p_short

    def evaluate(self, z_true: np.ndarray, z_sampled: np.ndarray) -> np.ndarray:
        """
        Evaluate probabilities p(zt | xt, m) by comparing true raycasts in the map with the sensor readings using the sensor model
        from Probabilistic Robotics Chapter 6.3
        
        :param z_true: (num_particles, subsampled_range_size)
        :param z_sampled: (subsampled_range_size)
        """

        z_sampled = np.expand_dims(z_sampled, axis=0)  # (1, subsampled_range_size)
        p_mix = self.get_p_mix(z_true, z_sampled)

        # Debug plot (first particle, first beam) showing p_mix(z | z_true)
        # if self._debug_plot:
        # self.display_probabilities(float(z_true[0, 0]))

        return np.prod(p_mix, axis=-1)
    
    def display_probabilities(self, z_true: float) -> None:
        """Plot p_mix(z | z_true) for z in [0, max_range]."""
        z_vals = np.arange(0, int(self._max_range) + 1, dtype=np.float32)
        p_mix = self.get_p_mix(float(z_true), z_vals)
        plt.figure()
        plt.plot(z_vals, p_mix)
        plt.xlabel("z (cm)")
        plt.ylabel("p_mix")
        plt.title(f"Sensor model: p_mix(z | z_true={float(z_true):.1f})")
        plt.show()

    def subsample_ranges(self, z_t1_arr: np.ndarray) -> np.ndarray:
        return z_t1_arr[:: self._subsampling]

    def raycast_debug(self, particle_state: np.ndarray, z_sampled: np.ndarray | None = None) -> dict:
        """Return what you need to plot the raycasts for a single particle.

        Output is in map cell coordinates (i.e., world/10).
        """
        # Rotate laser lookup points by particle heading and translate into world frame.
        pts = self._laser_lookup.astype(np.float32)  # (90, range_samples, 2) in cm
        c, s = np.cos(particle_state[2]), np.sin(particle_state[2])
        rot = np.empty_like(pts)
        rot[..., 0] = pts[..., 0] * c - pts[..., 1] * s
        rot[..., 1] = pts[..., 0] * s + pts[..., 1] * c

        laser_origin = particle_state[:2].astype(np.float32) + self._laser_offset_cm * np.array([c, s], dtype=np.float32)
        world = laser_origin[None, None, :] + rot
        laser_indices = (world // 10.0).astype(int)  # (90, range_samples, 2) in map cells

        flat = laser_indices.reshape(-1, 2)
        row_indices = flat[:, 1]
        col_indices = flat[:, 0]
        row_indices = np.clip(row_indices, 0, self.occupancy_map.shape[0] - 1)
        col_indices = np.clip(col_indices, 0, self.occupancy_map.shape[1] - 1)
        occ = self.occupancy_map[row_indices, col_indices]
        occ = occ.reshape(self._laser_lookup.shape[0], self._laser_lookup.shape[1])
        occ[occ > self._min_probability] = self._min_probability

        # collision_idx = np.argmax(occ, axis=-1)
        occupied = occ >= self._min_probability  # boolean mask
        # If no hit, return max range index
        has_hit = np.any(occupied, axis=-1)
        z_true_idx = np.argmax(occupied, axis=-1)  # first True along each ray
        z_true_idx[~has_hit] = self.range_samples - 1  # max range if no hit
        z_true = z_true_idx * (self._max_range / self.range_samples)
        collision_idx = z_true_idx
        collision_pts = laser_indices[np.arange(laser_indices.shape[0]), collision_idx, :]

        out = {
            "particle_xy": (particle_state[:2] / 10.0),
            "laser_xy": (laser_origin / 10.0),
            "collision_points": collision_pts,
            "collision_idx": collision_idx,
            "z_true": collision_idx * 10.0,
        }

        if z_sampled is not None:
            sample_idx = np.clip(np.rint(z_sampled / 10.0).astype(int), 0, self.range_samples - 1)
            sampled_pts = laser_indices[np.arange(laser_indices.shape[0]), sample_idx, :]
            out["z_sampled"] = z_sampled
            out["sampled_points"] = sampled_pts
        return out

    def beam_range_finder_model(self, z_t1_arr, x_t1):
        """
        param[in] z_t1_arr : laser range readings [array of 180 values] at time t
        param[in] x_t1 : particle state belief [x, y, theta] at time t [world_frame]
        param[out] prob_zt1 : likelihood of a range scan zt1 at time t
        """
        """
        TODO : Add your code here
        """
        # Perform raycasting for every particle
        subsampled_ranges = z_t1_arr[::self._subsampling]
        z_true_particles = np.zeros((x_t1.shape[0], subsampled_ranges.shape[0])) # num_particles, 90
        for i in range(0, x_t1.shape[0]):
            # Rotate beams by particle heading
            pts = self._laser_lookup.astype(np.float32)
            c, s = np.cos(x_t1[i, 2]), np.sin(x_t1[i, 2])
            rot = np.zeros_like(pts)
            rot[..., 0] = pts[..., 0] * c - pts[..., 1] * s
            rot[..., 1] = pts[..., 0] * s + pts[..., 1] * c

            laser_origin = x_t1[i, :2].astype(np.float32) + self._laser_offset_cm * np.array([c, s], dtype=np.float32)
            world = laser_origin[None, None, :] + rot
            laser_indices = (world // 10.0).astype(int)
            flat = laser_indices.reshape(-1, 2)
            row_indices = flat[:, 1]
            col_indices = flat[:, 0]

            # Clip to shape of occupancy map
            row_indices = np.clip(row_indices, 0, self.occupancy_map.shape[0] - 1)
            col_indices = np.clip(col_indices, 0, self.occupancy_map.shape[1] - 1)
            actual_ranges = self.occupancy_map[row_indices, col_indices]
            actual_ranges = actual_ranges.reshape(self._laser_lookup.shape[0], self._laser_lookup.shape[1])
            actual_ranges[actual_ranges > self._min_probability] = self._min_probability

            occupied = actual_ranges >= self._min_probability  # boolean mask
            # If no hit, return max range index
            has_hit = np.any(occupied, axis=-1)
            z_true_idx = np.argmax(occupied, axis=-1)  # first True along each ray
            z_true_idx[~has_hit] = self.range_samples - 1  # max range if no hit
            z_true = z_true_idx * (self._max_range / self.range_samples)
            # z_true = np.argmax(actual_ranges, axis=-1) * 10
            z_true_particles[i, :] = z_true

        prob_zt1 = self.evaluate(z_true_particles, subsampled_ranges)
        return prob_zt1