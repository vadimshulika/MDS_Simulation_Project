"""
Module for pure Python/NumPy implementation of molecular dynamics.

This engine serves as a baseline reference for the Velocity Verlet algorithm,
calculating Lennard-Jones forces and integrating equations of motion.
"""

import numpy as np


def apply_pbc(pos, L):
    """
    Apply periodic boundary conditions (PBC) to positions.

    Args:
        pos (numpy.ndarray): Current positions of particles.
        L (float): Size of the simulation box.

    Returns:
        numpy.ndarray: Updated positions wrapped within the domain [-L/2, L/2].
    """
    return pos - L * np.round(pos / L)


def compute_forces(pos, N, L, epsilon, sigma, cutoff2, r_core2):
    """
    Calculate forces and potential energy using the Lennard-Jones potential.

    Args:
        pos (numpy.ndarray): Array of particle positions.
        N (int): Number of particles.
        L (float): Box size.
        epsilon (float): Potential well depth.
        sigma (float): Effective particle diameter.
        cutoff2 (float): Squared cutoff radius.
        r_core2 (float): Squared soft-core radius for regularization.

    Returns:
        tuple: A tuple containing (forces_array, total_potential_energy).
    """
    forces = np.zeros_like(pos)
    potential_energy = 0.0

    for i in range(N):
        for j in range(i + 1, N):
            rij = pos[i] - pos[j]
            
            # Minimum image convention for Periodic Boundary Conditions
            rij -= L * np.round(rij / L)
            r2 = np.dot(rij, rij)

            if r2 < 1e-12:
                continue
            if r2 < r_core2:
                r2 = r_core2

            if r2 < cutoff2:
                r = np.sqrt(r2)
                sr6 = (sigma / r)**6
                sr12 = sr6**2

                potential_energy += 4 * epsilon * (sr12 - sr6)
                force_scalar = 24 * epsilon * (2 * sr12 - sr6) / r2
                fij = force_scalar * rij

                # Newton's Third Law: action equals reaction
                forces[i] += fij
                forces[j] -= fij

    return forces, potential_energy


def run_md_python(positions, velocities, steps, dt, mass, L,
                  epsilon, sigma, cutoff2, r_core2, save_interval):
    """
    Execute the main molecular dynamics simulation loop using NumPy.

    This method relies on the symplectic Velocity Verlet algorithm and 
    complies with the standard interface required by the MDRunner class.

    Args:
        positions (numpy.ndarray): Initial positions.
        velocities (numpy.ndarray): Initial velocities.
        steps (int): Total number of simulation steps.
        dt (float): Integration time step.
        mass (float): Particle mass.
        L (float): Box size.
        epsilon (float): Lennard-Jones energy parameter.
        sigma (float): Lennard-Jones distance parameter.
        cutoff2 (float): Squared cutoff distance.
        r_core2 (float): Squared soft-core distance.
        save_interval (int): Frequency of saving coordinate frames.

    Returns:
        tuple: Arrays containing (kinetic_energy, potential_energy, 
               total_energy, position_history).
    """
    N = positions.shape[0]

    # Preliminary calculation of initial forces at t=0
    forces, potential_energy = compute_forces(
        positions, N, L, epsilon, sigma, cutoff2, r_core2
    )

    # Allocation of arrays for statistics collection
    kinetic_energy_list = np.zeros(steps)
    potential_energy_list = np.zeros(steps)
    total_energy_list = np.zeros(steps)

    # List for storing position history
    pos_history = []

    # Main Velocity Verlet integration loop
    for step in range(steps):
        # 1. Update coordinates r(t + dt)
        positions += velocities * dt + 0.5 * forces / mass * dt**2
        positions = apply_pbc(positions, L)

        # 2. Save coordinate history at specified intervals
        if step % save_interval == 0:
            pos_history.append(positions.copy())

        # 3. Calculate new forces f(t + dt)
        new_forces, potential_energy = compute_forces(
            positions, N, L, epsilon, sigma, cutoff2, r_core2
        )

        # 4. Update velocities v(t + dt)
        velocities += 0.5 * (forces + new_forces) / mass * dt
        forces = new_forces

        # 5. Collect thermodynamic metrics
        kinetic_energy = 0.5 * mass * np.sum(velocities**2)

        kinetic_energy_list[step] = kinetic_energy
        potential_energy_list[step] = potential_energy
        total_energy_list[step] = kinetic_energy + potential_energy

    return (
        kinetic_energy_list,
        potential_energy_list,
        total_energy_list,
        np.array(pos_history)
    )