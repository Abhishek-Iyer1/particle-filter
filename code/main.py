'''
    Adapted from course 16831 (Statistical Techniques).
    Initially written by Paloma Sodhi (psodhi@cs.cmu.edu), 2018
    Updated by Wei Dong (weidong@andrew.cmu.edu), 2021
'''

import argparse
import numpy as np
import sys, os

from map_reader import MapReader
from motion_model import MotionModel
from sensor_model import SensorModel
from resampling import Resampling

from matplotlib import pyplot as plt
from matplotlib import figure as fig
import time


def visualize_map(occupancy_map):
    fig = plt.figure()
    mng = plt.get_current_fig_manager()
    plt.ion()
    plt.imshow(occupancy_map, cmap='Greys')
    plt.axis([0, 800, 0, 800])


def visualize_timestep(X_bar, tstep, output_path):
    x_locs = X_bar[:, 0] / 10.0
    y_locs = X_bar[:, 1] / 10.0
    scat = plt.scatter(x_locs, y_locs, c='r', marker='o', s = 1.0)
    extra_artists = []
    plt.savefig('{}/{:04d}.png'.format(output_path, tstep))
    plt.pause(0.00001)
    scat.remove()


def visualize_timestep_debug(
    X_bar,
    tstep,
    output_path,
    subsampled_ranges=None,
    raycast_debug=None,
    particle_theta=None,
    new_particle_count: int = 0,
):
    x_locs = X_bar[:, 0] / 10.0
    y_locs = X_bar[:, 1] / 10.0

    n_new = int(max(0, min(new_particle_count, X_bar.shape[0])))
    n_old = X_bar.shape[0] - n_new

    artists = []
    if n_old > 0:
        scat_old = plt.scatter(x_locs[:n_old], y_locs[:n_old], c='r', marker='o', s=10.0)
        artists.append(scat_old)
    if n_new > 0:
        scat_new = plt.scatter(x_locs[n_old:], y_locs[n_old:], c='tab:green', marker='o', s=10.0)
        artists.append(scat_new)

    ax = plt.gca()
    if subsampled_ranges is not None:
        inset = ax.inset_axes([0.02, 0.02, 0.36, 0.22])
        inset.plot(subsampled_ranges, color='tab:orange', linewidth=1.0, label='z_sampled')
        if raycast_debug is not None and "z_true" in raycast_debug:
            inset.plot(raycast_debug["z_true"], color='tab:blue', linewidth=1.0, label='z_true')
        inset.set_title('ranges (top particle)', fontsize=8)
        inset.legend(fontsize=6, loc='upper right', frameon=False)
        inset.set_xticks([])
        inset.set_yticks([])
        artists.append(inset)

    if raycast_debug is not None:
        pxy = raycast_debug.get("laser_xy", raycast_debug["particle_xy"])
        ends = raycast_debug["collision_points"]

        # Heading indicator for the top particle
        if particle_theta is not None:
            dx = np.cos(particle_theta)
            dy = np.sin(particle_theta)
            q = ax.quiver(
                [pxy[0]],
                [pxy[1]],
                [dx],
                [dy],
                angles='xy',
                scale_units='xy',
                scale=1.0,
                color='tab:green',
                width=0.004,
                headwidth=4,
                headlength=6,
                headaxislength=5,
                zorder=6,
            )
            # Make arrow short in map units (cells)
            q.set_UVC([dx * 8.0], [dy * 8.0])
            artists.append(q)
        for i in range(ends.shape[0]):
            ln = ax.plot(
                [pxy[0], ends[i, 0]],
                [pxy[1], ends[i, 1]],
                color='tab:blue',
                alpha=0.35,
                linewidth=1.0,
                zorder=3,
            )[0]
            artists.append(ln)
        artists.append(ax.scatter(ends[:, 0], ends[:, 1], c='tab:blue', s=10.0, alpha=0.9, zorder=4))

        # z_sampled endpoints (same idea as z_true, different color)
        if "sampled_points" in raycast_debug:
            spts = raycast_debug["sampled_points"]
            for i in range(spts.shape[0]):
                ln = ax.plot(
                    [pxy[0], spts[i, 0]],
                    [pxy[1], spts[i, 1]],
                    color='tab:purple',
                    alpha=0.25,
                    linewidth=1.0,
                    zorder=3,
                )[0]
                artists.append(ln)
            artists.append(ax.scatter(spts[:, 0], spts[:, 1], c='tab:purple', s=10.0, alpha=0.95, zorder=4))

        artists.append(ax.scatter([pxy[0]], [pxy[1]], c='red', s=60.0, marker='x', linewidths=2.0, zorder=5))

    plt.savefig('{}/{:04d}.png'.format(output_path, tstep), dpi=200)
    plt.pause(0.00001)
    for a in artists:
        a.remove()


def init_particles_random(num_particles, occupancy_map):

    # initialize [x, y, theta] positions in world_frame for all particles
    y0_vals = np.random.uniform(0, 7000, (num_particles, 1))
    x0_vals = np.random.uniform(3000, 7000, (num_particles, 1))
    theta0_vals = np.random.uniform(-3.14, 3.14, (num_particles, 1))

    # initialize weights for all particles
    w0_vals = np.ones((num_particles, 1), dtype=np.float64)
    w0_vals = w0_vals / num_particles

    X_bar_init = np.hstack((x0_vals, y0_vals, theta0_vals, w0_vals))

    return X_bar_init


def init_particles_freespace(num_particles, occupancy_map, total_particles) -> np.ndarray:

    # initialize [x, y, theta] positions in world_frame for all particles
    """
    TODO : Add your code here
    This version converges faster than init_particles_random
    """
    freespace = np.argwhere(occupancy_map == 0) * 10
    indices = np.arange(0, freespace.shape[0])
    sampled_indices = np.random.choice(indices, num_particles)

    # Initialize all 4 dimensions [x, y, theta, weights]
    pos0_vals = freespace[sampled_indices]
    theta0_vals = np.random.uniform(-3.14, 3.14, (num_particles, 1))
    w0_vals = np.ones((num_particles, 1), dtype=np.float64)
    w0_vals = w0_vals / total_particles

    # Stack for dims (num_particles, 4) in freespace
    X_bar_init = np.hstack((pos0_vals[:, 1, None], pos0_vals[:, 0, None], theta0_vals, w0_vals))
    return X_bar_init

    return np.repeat(np.array([[3950, 4000, 3*np.pi/2, 1]]), num_particles, axis=0)

    # Particles in true location with some noise
    # pos_vals = np.random.uniform([4000, 3900], [4200, 4100], (num_particles, 2))
    # theta_vals = np.random.uniform(np.pi-0.05, np.pi+0.05, (num_particles, 1))
    # w_vals = np.ones((num_particles, 1), dtype=np.float64) / total_particles
    # return np.hstack((pos_vals, theta_vals, w_vals))

    # True particle location
    # return np.repeat(np.array([[4100, 4000, np.pi, 1]]), num_particles, axis=0)

    # return np.array([[4100, 4000, np.pi, 1/2], [4250, 2250, np.pi, 1/2]])


if __name__ == '__main__':
    """
    Description of variables used
    u_t0 : particle state odometry reading [x, y, theta] at time (t-1) [odometry_frame]
    u_t1 : particle state odometry reading [x, y, theta] at time t [odometry_frame]
    x_t0 : particle state belief [x, y, theta] at time (t-1) [world_frame]
    x_t1 : particle state belief [x, y, theta] at time t [world_frame]
    X_bar : [num_particles x 4] sized array containing [x, y, theta, wt] values for all particles
    z_t : array of 180 range measurements for each laser scan
    """
    """
    Initialize Parameters
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--path_to_map', default='../data/map/wean.dat')
    parser.add_argument('--path_to_log', default='../data/log/robotdata1.log')
    parser.add_argument('--output', default='results')
    parser.add_argument('--num_particles', default=500, type=int)
    parser.add_argument('--visualize', action='store_true')
    args = parser.parse_args()

    src_path_map = args.path_to_map
    src_path_log = args.path_to_log
    os.makedirs(args.output, exist_ok=True)

    map_obj = MapReader(src_path_map)
    occupancy_map = map_obj.get_map()
    logfile = open(src_path_log, 'r')

    motion_model = MotionModel()
    sensor_model = SensorModel(occupancy_map)
    resampler = Resampling()

    np.random.seed(42)
    num_particles = args.num_particles
    # X_bar = init_particles_random(num_particles, occupancy_map)
    X_bar = init_particles_freespace(num_particles, occupancy_map, num_particles)

    """
    Monte Carlo Localization Algorithm : Main Loop
    """
    if args.visualize:
        visualize_map(occupancy_map)
        visualize_timestep(X_bar, 0, args.output)

    first_time_idx = True
    for time_idx, line in enumerate(logfile):

        # Read a single 'line' from the log file (can be either odometry or laser measurement)
        # L : laser scan measurement, O : odometry measurement
        meas_type = line[0]

        # convert measurement values from string to double
        meas_vals = np.fromstring(line[2:], dtype=np.float64, sep=' ')

        # odometry reading [x, y, theta] in odometry frame
        odometry_robot = meas_vals[0:3]
        time_stamp = meas_vals[-1]

        #ignore pure odometry measurements for (faster debugging)
        # if ((time_stamp <= 0.0) | (meas_type == "O")):
        #     continue

        if (meas_type == "L"):
            # [x, y, theta] coordinates of laser in odometry frame
            odometry_laser = meas_vals[3:6]
            # 180 range measurement values from single laser scan
            ranges = meas_vals[6:-1]

        print("Processing time step {} at time {}s".format(
            time_idx, time_stamp))

        if first_time_idx:
            u_t0 = odometry_robot
            first_time_idx = False
            continue

        X_bar_new = np.zeros((num_particles, 4), dtype=np.float64)
        u_t1 = odometry_robot

        # Note: this formulation is intuitive but not vectorized; looping in python is SLOW.
        # Vectorized version will receive a bonus. i.e., the functions take all particles as the input and process them in a vector.

        """
        MOTION MODEL
        """
        X_bar_new = motion_model.update(u_t0, u_t1, X_bar)

        if (meas_type == "L"):
            z_t = ranges
            X_bar_new[:, 3] = sensor_model.beam_range_finder_model(z_t, X_bar_new)
        #     X_bar_new[m, :] = np.hstack((x_t1, w_t))
        # else:
        #     X_bar_new[m, :] = np.hstack((x_t1, X_bar[m, 3]))

        # for m in range(0, num_particles):
        #     """
        #     MOTION MODEL
        #     """
        #     x_t0 = X_bar[m, 0:3]
        #     x_t1 = motion_model.update(u_t0, u_t1, x_t0)

        #     """
        #     SENSOR MODEL
        #     """
        #     if (meas_type == "L"):
        #         z_t = ranges
        #         w_t = sensor_model.beam_range_finder_model(z_t, x_t1)
        #         X_bar_new[m, :] = np.hstack((x_t1, w_t))
        #     else:
        #         X_bar_new[m, :] = np.hstack((x_t1, X_bar[m, 3]))

        X_bar = X_bar_new
        u_t0 = u_t1

        """
        RESAMPLING
        """
        new_particles_percentage = 0
        X_bar_resampled = resampler.low_variance_sampler(X_bar, new_particles_percentage=new_particles_percentage)
        X_bar_new_particles = init_particles_freespace(X_bar.shape[0] - X_bar_resampled.shape[0], occupancy_map, total_particles=X_bar.shape[0])
        X_bar = np.vstack((X_bar_resampled, X_bar_new_particles))
        # X_bar = X_bar_resampled

        if args.visualize:
            subsampled = sensor_model.subsample_ranges(z_t) if (meas_type == "L") else None
            best_idx = int(np.argmax(X_bar[:, 3]))
            best_particle = X_bar[best_idx, :3]
            rays = sensor_model.raycast_debug(best_particle, z_sampled=subsampled) if (meas_type == "L") else None
            visualize_timestep_debug(
                X_bar,
                time_idx,
                args.output,
                subsampled_ranges=subsampled,
                raycast_debug=rays,
                particle_theta=best_particle[2],
                new_particle_count= X_bar_new_particles.shape[0],
            )