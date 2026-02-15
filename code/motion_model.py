'''
    Adapted from course 16831 (Statistical Techniques).
    Initially written by Paloma Sodhi (psodhi@cs.cmu.edu), 2018
    Updated by Wei Dong (weidong@andrew.cmu.edu), 2021
'''

import sys
import numpy as np
import math
from pathlib import Path

from matplotlib import pyplot as plt


class MotionModel:
    """
    References: Thrun, Sebastian, Wolfram Burgard, and Dieter Fox. Probabilistic robotics. MIT press, 2005.
    [Chapter 5]
    """
    def __init__(self):
        """
        TODO : Tune Motion Model parameters here
        The original numbers are for reference but HAVE TO be tuned.
        """
        # self._alpha1 = 0.002
        # self._alpha2 = 0.001
        # self._alpha3 = 0.002
        # self._alpha4 = 0.005

        self._alpha1 = 1e-5
        self._alpha2 = 1e-5
        self._alpha3 = 1e-5
        self._alpha4 = 1e-5
        self.epsilon = 1e-5

    def update(self, u_t0:np.ndarray, u_t1:np.ndarray, X_bar:np.ndarray) -> np.ndarray :
        """
        param[in] u_t0 : particle state odometry reading [x, y, theta] at time (t-1) [odometry_frame]
        param[in] u_t1 : particle state odometry reading [x, y, theta] at time t [odometry_frame]
        param[in] x_t0 : particle state belief [x, y, theta] at time (t-1) [world_frame]
        param[out] x_t1 : particle state belief [x, y, theta] at time t [world_frame]
        """
        """
        TODO : Add your code here
        """

        # TODO: Figure out why particle moves in only one direction
        # Using the odometry motion model from Probabilistic Robotics
        delta_u = u_t1 - u_t0
        
        rot1 = np.atan2(delta_u[1], delta_u[0]) - u_t0[2]
        trans = np.sqrt(delta_u[0]**2 + delta_u[1]**2)
        rot2 = delta_u[2] - rot1

        # Obtain "true" values
        rot1_hat = rot1 - np.random.normal(0, np.sqrt(self._alpha1 * rot1**2 + self._alpha2 * trans**2), X_bar.shape[0])
        trans_hat = trans - np.random.normal(0, np.sqrt(self._alpha3 * trans**2 + self._alpha4 * (rot1+rot2)**2), X_bar.shape[0])
        rot2_hat = rot2 - np.random.normal(0, np.sqrt(self._alpha1 * rot2**2 + self._alpha2 * trans**2), X_bar.shape[0])

        X_new = np.zeros_like(X_bar)
        X_new[:, 0] = X_bar[:, 0] + trans_hat * np.cos(X_bar[:, 2] + rot1_hat)
        X_new[:, 1] = X_bar[:, 1] + trans_hat * np.sin(X_bar[:, 2] + rot1_hat)
        X_new[:, 2] = X_bar[:, 2] + rot1_hat + rot2_hat
        X_new[:, 3] = X_bar[:, 3]
        
        # if trans < self.epsilon:
        #     return X_bar.copy()
        
        return X_new