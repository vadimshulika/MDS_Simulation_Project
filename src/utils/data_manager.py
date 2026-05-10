"""
Module for handling simulation data persistence.
Follows SRP by isolating I/O operations from physics and visualization.
"""
import numpy as np
import os

class DataManager:
    """Class to manage saving and loading simulation results."""

    @staticmethod
    def save_simulation(file_name, pos_history, e_kin, e_pot, e_tot, metadata=None):
        """
        Saves simulation results to the data/results folder.
        
        Args:
            file_name (str): Name of the output file (without extension).
            pos_history (np.ndarray): Array of particle positions over time.
            e_kin, e_pot, e_tot (np.ndarray): Energy arrays.
            metadata (dict): Optional simulation parameters (N, L, dt, etc.)
        """
        directory = "data/results"
        if not os.path.exists(directory):
            os.makedirs(directory)

        path = os.path.join(directory, f"{file_name}.npz")
        
        # Сохраняем все массивы в один сжатый архив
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
        Loads simulation results from a file.
        
        Returns:
            dict: A dictionary-like object containing the arrays.
        """
        path = os.path.join("data/results", f"{file_name}.npz")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Файл {path} не найден.")
        
        return np.load(path, allow_pickle=True)