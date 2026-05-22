"""
Module for Numba-accelerated molecular dynamics simulation.

This engine utilizes Just-In-Time (JIT) compilation via Numba to achieve
C-like performance for the Velocity Verlet algorithm and Lennard-Jones
force calculations, bypassing standard Python overhead.
"""

import numpy as np
from numba import njit


@njit
def apply_pbc(pos, L):
    """
    Apply periodic boundary conditions (PBC) to the particle positions.

    Uses symmetric boundaries: if a particle moves beyond L/2,
    it reappears on the opposite side to maintain constant density.

    Args:
        pos (numpy.ndarray): Array of particle coordinates (N, 3).
        L (float): Size of the simulation box.
    """
    for i in range(pos.shape[0]):
        for d in range(3):
            # Symmetric boundaries: minimum image convention
            pos[i, d] -= L * np.round(pos[i, d] / L)


@njit
def compute_forces(pos, L, epsilon, sigma, cutoff2, r_core2):
    """
    Calculate forces and potential energy using the Lennard-Jones potential.

    Args:
        pos (numpy.ndarray): Array of particle positions.
        L (float): Size of the simulation box.
        epsilon (float): Potential well depth.
        sigma (float): Effective particle diameter.
        cutoff2 (float): Squared cutoff radius.
        r_core2 (float): Squared soft-core radius for collision protection.

    Returns:
        tuple: A tuple containing (forces_array, total_potential_energy).
    """
    N = pos.shape[0]
    forces = np.zeros_like(pos)
    potential_energy = 0.0

    for i in range(N):
        for j in range(i + 1, N):

            rij0 = pos[i, 0] - pos[j, 0]
            rij1 = pos[i, 1] - pos[j, 1]
            rij2 = pos[i, 2] - pos[j, 2]

            # Minimum image convention (symmetric PBC)
            rij0 -= L * np.round(rij0 / L)
            rij1 -= L * np.round(rij1 / L)
            rij2 -= L * np.round(rij2 / L)

            r2 = rij0 * rij0 + rij1 * rij1 + rij2 * rij2

            # Protection against exact overlap (division by zero)
            if r2 < 1e-12:
                continue

            # Hard-core repulsion (soft-core regularization)
            if r2 < r_core2:
                r2 = r_core2

            if r2 < cutoff2:
                inv_r2 = 1.0 / r2
                sr2 = (sigma * sigma) * inv_r2
                sr6 = sr2 * sr2 * sr2
                sr12 = sr6 * sr6

                potential_energy += 4 * epsilon * (sr12 - sr6)

                force_scalar = 24 * epsilon * (2 * sr12 - sr6) * inv_r2

                fij0 = force_scalar * rij0
                fij1 = force_scalar * rij1
                fij2 = force_scalar * rij2

                # Newton's Third Law
                forces[i, 0] += fij0
                forces[i, 1] += fij1
                forces[i, 2] += fij2

                forces[j, 0] -= fij0
                forces[j, 1] -= fij1
                forces[j, 2] -= fij2

    return forces, potential_energy


@njit
def run_md_numba(positions, velocities, steps, dt, mass, L,
                 epsilon, sigma, cutoff2, r_core2, save_intervals):
    """
    Execute the main molecular dynamics loop using Numba acceleration.

    Args:
        positions (numpy.ndarray): Initial particle positions.
        velocities (numpy.ndarray): Initial particle velocities.
        steps (int): Total number of simulation steps.
        dt (float): Integration time step.
        mass (float): Particle mass.
        L (float): Box size.
        epsilon (float): Lennard-Jones energy parameter.
        sigma (float): Lennard-Jones distance parameter.
        cutoff2 (float): Squared cutoff distance.
        r_core2 (float): Squared soft-core distance.
        save_intervals (int): Frequency of saving coordinate frames.

    Returns:
        tuple: Arrays containing (kinetic_energy, potential_energy,
               total_energy, position_history).
    """
    N = positions.shape[0]

    # 1. Determine the number of frames to be saved
    num_frames = steps // save_intervals
    
    # Create an array for history: (num_frames, num_atoms, 3_coordinates)
    pos_history = np.zeros((num_frames, N, 3))

    forces, potential_energy = compute_forces(
        positions, L, epsilon, sigma, cutoff2, r_core2
    )

    kinetic_energy_list = np.zeros(steps)
    potential_energy_list = np.zeros(steps)
    total_energy_list = np.zeros(steps)

    frame_idx = 0
    for step in range(steps):

        # Update coordinates r(t + dt)
        for i in range(N):
            for d in range(3):
                positions[i, d] += (
                    velocities[i, d] * dt
                    + 0.5 * forces[i, d] / mass * dt * dt
                )

        apply_pbc(positions, L)

        # 2. Record the current state into the history array
        if step % save_intervals == 0:
            if frame_idx < num_frames:
                # In Numba, direct assignment to a slice [frame_idx]
                # works efficiently as data copying
                pos_history[frame_idx] = positions
                frame_idx += 1

        # Calculate new forces f(t + dt)
        new_forces, potential_energy = compute_forces(
            positions, L, epsilon, sigma, cutoff2, r_core2
        )

        # Update velocities v(t + dt)
        for i in range(N):
            for d in range(3):
                velocities[i, d] += 0.5 * (
                    forces[i, d] + new_forces[i, d]
                ) / mass * dt

        forces = new_forces

        # Calculate kinetic energy
        kinetic_energy = 0.0
        for i in range(N):
            v2 = (
                velocities[i, 0] * velocities[i, 0]
                + velocities[i, 1] * velocities[i, 1]
                + velocities[i, 2] * velocities[i, 2]
            )
            kinetic_energy += 0.5 * mass * v2

        kinetic_energy_list[step] = kinetic_energy
        potential_energy_list[step] = potential_energy
        total_energy_list[step] = kinetic_energy + potential_energy

    # 3. Return the energy metrics and the history array
    return (
        kinetic_energy_list,
        potential_energy_list,
        total_energy_list,
        pos_history
    )