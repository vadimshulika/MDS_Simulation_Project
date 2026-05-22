"""
Module defining the molecular dynamics system configuration and initialization.

Handles the generation of initial spatial particle configurations (lattices) 
and random velocity distributions satisfying physical constraints.
"""

import numpy as np


class MDSystem:
    """
    Manages global simulation parameters and initializes system states.
    
    Attributes:
        N (int): Total number of particles in the simulation.
        L (float): Linear size of the cubic simulation box.
        dt (float): Integration time step.
        steps (int): Number of integration steps to perform.
        mass (float): Mass of a single particle.
        epsilon (float): Depth of the Lennard-Jones potential well.
        sigma (float): Collision diameter of the particles.
        cutoff2 (float): Squared cutoff distance for force calculations.
        r_core2 (float): Squared soft-core radius to mitigate exact overlaps.
        save_interval (int): Frequency of coordinate logging.
        base_positions (numpy.ndarray): Initial positions array (N, 3).
        base_velocities (numpy.ndarray): Initial velocities array (N, 3).
    """

    def __init__(
        self, N, L, dt, steps, mass, epsilon, sigma, save_interval
    ):
        """Initialize parameters and generate the base atomic ensemble."""
        self.N = N
        self.L = L
        self.dt = dt
        self.steps = steps
        self.mass = mass
        self.epsilon = epsilon
        self.sigma = sigma

        # Calculated optimization constants (squared distances)
        self.cutoff2 = (2.5 * sigma) ** 2
        self.r_core2 = (0.5 * sigma) ** 2
        self.save_interval = save_interval

        # Initialize internal states upon instantiation
        self.base_positions = self._init_lattice()
        self.base_velocities = self._init_velocities()

    def _init_lattice(self):
        """
        Generate a cubic lattice arrangement for the particles.

        Returns:
            numpy.ndarray: Centered particle coordinates of shape (N, 3).
        """
        n_side = int(np.ceil(self.N ** (1 / 3)))
        spacing = self.L / n_side
        positions = []
        for x in range(n_side):
            for y in range(n_side):
                for z in range(n_side):
                    positions.append([x * spacing, y * spacing, z * spacing])

        pos_array = np.array(positions[:self.N], dtype=np.float64)
        
        # Center the coordinate box around the origin
        pos_array -= np.mean(pos_array, axis=0)
        return pos_array

    def _init_velocities(self):
        """
        Generate a random velocity distribution with a zero net momentum.

        Returns:
            numpy.ndarray: Velocities array of shape (N, 3).
        """
        # Fix the seed to ensure strict test reproducibility across runs
        np.random.seed(42)
        velocities = np.random.randn(self.N, 3)
        
        # Eliminate overall systemic drift (zero net momentum)
        velocities -= velocities.mean(axis=0)
        return velocities

    def get_state_copy(self):
        """
        Provide deep copies of initial positions and velocities.

        Returns:
            tuple: Decoupled copies of (base_positions, base_velocities) 
                   to guarantee an isolated environment for each engine run.
        """
        return self.base_positions.copy(), self.base_velocities.copy()

    def get_params(self):
        """
        Extract simulation constraints structured for integration routines.

        Returns:
            tuple: Explicitly ordered configuration values expected by engines.
        """
        return (
            self.steps,
            self.dt,
            self.mass,
            self.L,
            self.epsilon,
            self.sigma,
            self.cutoff2,
            self.r_core2,
            self.save_interval,
        )