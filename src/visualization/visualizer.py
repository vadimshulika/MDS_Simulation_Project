"""
Module for molecular dynamics simulation visualization.

Handles energy plots, interactive 3D particle viewers, and trajectory animations
using Matplotlib.
"""

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import CheckButtons, Slider


class MDVisualizer:
    """Visualizer class for rendering molecular dynamics trajectories and metrics."""

    def __init__(self, L):
        """
        Initialize the visualizer with simulation box boundaries.

        Args:
            L (float): Linear size of the simulation box.
        """
        self.L = L
        self.limit = L / 2
        # Coordinates of cube edges for drawing boundaries
        self.box_edges = self._generate_box_edges()

    def plot_energy(self, kinetic_list, potential_list, total_list):
        """
        Plot kinetic, potential, and total energy profiles over time steps.

        Args:
            kinetic_list (numpy.ndarray or list): Kinetic energy history.
            potential_list (numpy.ndarray or list): Potential energy history.
            total_list (numpy.ndarray or list): Total energy history.
        """
        plt.figure(figsize=(10, 5))
        steps = np.arange(len(total_list))
        plt.plot(steps, kinetic_list, label='Ek', color='blue')
        plt.plot(steps, potential_list, label='Ep', color='green')
        plt.plot(steps, total_list, label='Etot', color='red', linestyle='--')
        plt.title('Энергия системы')
        plt.xlabel('Шаг')
        plt.ylabel('Энергия')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

    def _generate_box_edges(self):
        """
        Generate line segments defining the 3D bounding box edges.

        Returns:
            list: A list of coordinate arrays for 3D lines.
        """
        r = [-self.limit, self.limit]
        edges = []
        for i in range(2):
            for j in range(2):
                edges.append([[r[i], r[i]], [r[j], r[j]], [r[0], r[1]]])
                edges.append([[r[i], r[i]], [r[0], r[1]], [r[j], r[j]]])
                edges.append([[r[0], r[1]], [r[i], r[i]], [r[j], r[j]]])
        return edges

    def _draw_box(self, ax):
        """
        Helper method to plot the bounding box lines on a 3D axis.

        Args:
            ax (mpl_toolkits.mplot3d.axes3d.Axes3D): The 3D subplot axis.

        Returns:
            list: Matplotlib Line3D objects representing the box edges.
        """
        lines = []
        for edge in self.box_edges:
            line, = ax.plot(
                edge[0], edge[1], edge[2],
                color='black', linewidth=1, alpha=0.5
            )
            lines.append(line)
        return lines

    def plot_interactive_history(self, history):
        """
        Create a 3D plot window with a slider to manually scrub through frames.

        Args:
            history (numpy.ndarray): Trajectory array of shape (frames, N, 3).
        """
        num_frames = len(history)
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        plt.subplots_adjust(bottom=0.2)  # Leave layout space for the slider

        # Define initial starting frame configuration
        curr_frame = 0
        points = ax.scatter(
            history[curr_frame, :, 0],
            history[curr_frame, :, 1],
            history[curr_frame, :, 2],
            c='royalblue', edgecolors='black', s=50
        )

        box_lines = self._draw_box(ax)

        # 3D plot viewport constraints
        ax.set_xlim([-self.limit, self.limit])
        ax.set_ylim([-self.limit, self.limit])
        ax.set_zlim([-self.limit, self.limit])
        ax.set_title("Просмотр кадров симуляции")

        # Interactive UI controls generation
        ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
        slider = Slider(
            ax_slider, 'Кадр', 0, num_frames - 1,
            valinit=0, valfmt='%0.0f'
        )

        ax_check = plt.axes([0.02, 0.05, 0.12, 0.08])
        check = CheckButtons(ax_check, ['Границы'], [True])

        def update(val):
            frame = int(slider.val)
            new_pos = history[frame]
            # Update coordinate data values on the fly
            points._offsets3d = (new_pos[:, 0], new_pos[:, 1], new_pos[:, 2])
            ax.set_title(f"Кадр: {frame} / {num_frames - 1}")
            fig.canvas.draw_idle()

        def toggle_box(label):
            for line in box_lines:
                line.set_visible(not line.get_visible())
            fig.canvas.draw_idle()

        slider.on_changed(update)
        check.on_clicked(toggle_box)
        plt.show()

    def create_animation(self, history, filename="md_simulation.mp4", fps=30):
        """
        Generate and run a smooth 3D animation loop of particle trajectories.

        Args:
            history (numpy.ndarray): Trajectory array of shape (frames, N, 3).
            filename (str): Target output file path. Defaults to "md_simulation.mp4".
            fps (int): Frame rate execution speed. Defaults to 30.
        """
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
        plt.subplots_adjust(left=0.2)

        ax.set_xlim([-self.limit, self.limit])
        ax.set_ylim([-self.limit, self.limit])
        ax.set_zlim([-self.limit, self.limit])

        # Initialize empty scatter object container
        graph = ax.scatter([], [], [], c='royalblue', edgecolors='black', s=50)
        box_lines = self._draw_box(ax)

        # Boundary checkbox toggle active during playback runtime
        ax_check = plt.axes([0.02, 0.45, 0.15, 0.1])
        check = CheckButtons(ax_check, ['Границы'], [True])

        def toggle_box(label):
            for line in box_lines:
                line.set_visible(not line.get_visible())

        check.on_clicked(toggle_box)

        def update_anim(num):
            ax.set_title(f"Анимация МД | Кадр: {num}")
            new_pos = history[num]
            graph._offsets3d = (new_pos[:, 0], new_pos[:, 1], new_pos[:, 2])
            return [graph] + box_lines

        # Core frame functional animator loop allocation
        ani = animation.FuncAnimation(
            fig, update_anim, frames=len(history),
            interval=1000 / fps, blit=False
        )

        print("Отображение анимации...")
        plt.show()

        # To write video files locally, uncomment line below (requires ffmpeg)
        # ani.save(filename, writer='ffmpeg', fps=fps)

    def plot_trajectories(self, history, atom_indices=None):
        """
        Plot continuous coordinate tracking for specified individual atoms.

        Args:
            history (numpy.ndarray or list): Trajectory array.
            atom_indices (list, optional): Specific atom indexes. Defaults to [0].
        """
        if atom_indices is None:
            atom_indices = [0]

        plt.figure(figsize=(10, 6))
        for idx in atom_indices:
            atom_data = np.array(history)[:, idx, :]
            plt.plot(atom_data[:, 0], label=f'Atom {idx} X')
            plt.plot(atom_data[:, 1], label=f'Atom {idx} Y')
            plt.plot(atom_data[:, 2], label=f'Atom {idx} Z')

        plt.title('Траектории выбранных атомов')
        plt.xlabel('Шаг')
        plt.ylabel('Координата')
        plt.legend()
        plt.show()

    def plot_velocity_distribution(self, velocities):
        """
        Plot the histogram of initial velocity components against the theoretical normal distribution.

        This visualization verifies that the generated particle velocities conform
        to the Maxwell-Boltzmann distribution components (Gaussian distribution).

        Args:
            velocities (numpy.ndarray): Particle velocities array of shape (N, 3).
        """
        # Flatten the (N, 3) array into a 1D array of 3N individual components
        v_all = velocities.flatten()

        # Calculate empirical parameters of the distribution
        mean = np.mean(v_all)
        std_dev = np.std(v_all)

        plt.figure(figsize=(8, 5))

        # 1. Plot empirical histogram (density=True normalizes the area to 1.0)
        plt.hist(
            v_all, bins=40, density=True, alpha=0.6,
            color='steelblue', edgecolor='white',
            label='Гистограмма компонент скоростей'
        )

        # 2. Generate points for the theoretical normal distribution curve
        x = np.linspace(np.min(v_all), np.max(v_all), 100)
        theoretical_pdf = (
            1 / (std_dev * np.sqrt(2 * np.pi))
            * np.exp(-0.5 * ((x - mean) / std_dev) ** 2)
        )

        # 3. Plot theoretical Gaussian curve
        plt.plot(
            x, theoretical_pdf, color='crimson', linewidth=2,
            linestyle='--', label='Теоретическая кривая Гаусса'
        )

        # Academic plot styling
        plt.title('Распределение компонент скоростей атомов (Инициализация)')
        plt.xlabel('Проекция скорости (v_x, v_y, v_z)')
        plt.ylabel('Плотность вероятности')
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.3)
        plt.show()