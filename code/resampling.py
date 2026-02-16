'''
    Adapted from course 16831 (Statistical Techniques).
    Initially written by Paloma Sodhi (psodhi@cs.cmu.edu), 2018
    Updated by Wei Dong (weidong@andrew.cmu.edu), 2021
'''

import numpy as np


class Resampling:
    """
    References: Thrun, Sebastian, Wolfram Burgard, and Dieter Fox. Probabilistic robotics. MIT press, 2005.
    [Chapter 4.3]
    """
    def __init__(self):
        """
        TODO : Initialize resampling process parameters here
        """

    def multinomial_sampler(self, X_bar):
        """
        param[in] X_bar : [num_particles x 4] sized array containing [x, y, theta, wt] values for all particles
        param[out] X_bar_resampled : [num_particles x 4] sized array containing [x, y, theta, wt] values for resampled set of particles
        """
        """
        TODO : Add your code here
        """
        X_bar_resampled =  np.zeros_like(X_bar)
        weights = X_bar[:, 3]
        # Normalize weights
        weights /= np.sum(weights)

        # Prefix sum of array (CDF)
        cdf = np.cumsum(weights)

        # Sample uniformly from [0, 1) and find the corresponding index in the CDF for each sample
        random_samples = np.random.rand(X_bar.shape[0])
        indices = np.searchsorted(cdf, random_samples)

        # Create new set of particles and reset weights to uniform distribution
        X_bar_resampled = X_bar[indices]
        X_bar_resampled[:, 3] = 1.0 / X_bar.shape[0]

        return X_bar_resampled

    def low_variance_sampler(self, X_bar, new_particles_percentage=0.1):
        """
        param[in] X_bar : [num_particles x 4] sized array containing [x, y, theta, wt] values for all particles
        param[out] X_bar_resampled : [num_particles x 4] sized array containing [x, y, theta, wt] values for resampled set of particles
        """
        """
        TODO : Add your code here
        """
        # Normalize weights
        weights = X_bar[:, 3]
        weights /= np.sum(weights)

        # Prefix sum of array (CDF)
        cdf = np.cumsum(weights)

        # Create a range of N particles, and sample uniformly from [0, 1/N) for the first particle
        N = int(X_bar.shape[0] - new_particles_percentage*X_bar.shape[0])
        # N = X_bar.shape[0]
        random_start = np.random.rand() / N
        positions = (random_start + np.arange(N) / N) % 1
        indices = np.searchsorted(cdf, positions)
        # Create new set of particles and reset weights to uniform distribution
        X_bar_resampled = X_bar[indices]
        X_bar_resampled[:, 3] = 1.0 / X_bar_resampled.shape[0]
        return X_bar_resampled
