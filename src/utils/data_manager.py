"""
Module for handling simulation data persistence.

Follows SRP by isolating I/O operations from physics and visualization.
"""

import os
import numpy as np


class DataManager:
    """Class to manage saving and loading simulation results."""

    @staticmethod
    def save_simulation(file_name, pos_history, e_kin, e_pot, e_tot,
                        metadata=None):
        """
        Save simulation results to the data/results folder.

        Args:
            file_name (str): Name of the output file (without extension).
            pos_history (numpy.ndarray): Array of particle positions over time.
            e_kin (numpy.ndarray): Kinetic energy array.
            e_pot (numpy.ndarray): Potential energy array.
            e_tot (numpy.ndarray): Total energy array.
            metadata (dict, optional): Simulation parameters (N, L, dt, etc.)
        """
        directory = "data/results"
        if not os.path.exists(directory):
            os.makedirs(directory)

        path = os.path.join(directory, f"{file_name}.npz")

        # Compress and store all computed metric sequences into an NPZ archive
        np.savez_compressed(
            path,
            pos_history=pos_history,
            kinetic_energy=e_kin,
            potential_energy=e_pot,
            total_energy=e_tot,
            metadata=metadata
        )
        print(f"Данные успешно сохранены в: {path}")

    @staticmethod
    def load_simulation(file_name):
        """
        Load simulation results from an npz archive.

        Args:
            file_name (str): Name of the output file (without extension).

        Returns:
            numpy.lib.npyio.NpzFile: A dictionary-like object with arrays.

        Raises:
            FileNotFoundError: If the specified file does not exist.
        """
        path = os.path.join("data/results", f"{file_name}.npz")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Файл {path} не найден.")

        return np.load(path, allow_pickle=True)