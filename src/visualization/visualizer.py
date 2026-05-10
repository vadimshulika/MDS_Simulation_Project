import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Slider, CheckButtons
import matplotlib.animation as animation
import numpy as np

class MDVisualizer:
    def __init__(self, L):
        self.L = L
        self.limit = L / 2
        # Координаты ребер куба для отрисовки границ
        self.box_edges = self._generate_box_edges()

    def plot_energy(self, kinetic_list, potential_list, total_list):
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
        """Генерирует набор отрезков для отрисовки границ коробки."""
        r = [-self.limit, self.limit]
        edges = []
        for i in range(2):
            for j in range(2):
                edges.append([ [r[i], r[i]], [r[j], r[j]], [r[0], r[1]] ])
                edges.append([ [r[i], r[i]], [r[0], r[1]], [r[j], r[j]] ])
                edges.append([ [r[0], r[1]], [r[i], r[i]], [r[j], r[j]] ])
        return edges
    
    def _draw_box(self, ax):
        """Вспомогательная функция для отрисовки линий коробки."""
        lines = []
        for edge in self.box_edges:
            line, = ax.plot(edge[0], edge[1], edge[2], color='black', linewidth=1, alpha=0.5)
            lines.append(line)
        return lines

    def plot_interactive_history(self, history):
        """
        Создает окно с ползунком (Slider) для перемещения по кадрам истории.
        """
        num_frames = len(history)
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        plt.subplots_adjust(bottom=0.2) # Оставляем место под слайдер

        # Начальный кадр
        curr_frame = 0
        points = ax.scatter(history[curr_frame, :, 0], 
                           history[curr_frame, :, 1], 
                           history[curr_frame, :, 2], 
                           c='royalblue', edgecolors='black', s=50)
        
        box_lines = self._draw_box(ax)

        # Настройка осей
        ax.set_xlim([-self.limit, self.limit])
        ax.set_ylim([-self.limit, self.limit])
        ax.set_zlim([-self.limit, self.limit])
        ax.set_title(f"Просмотр кадров симуляции")

        # Создание слайдера
        ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
        slider = Slider(ax_slider, 'Кадр', 0, num_frames - 1, valinit=0, valfmt='%0.0f')

        ax_check = plt.axes([0.02, 0.05, 0.12, 0.08])
        check = CheckButtons(ax_check, ['Границы'], [True])

        def update(val):
            frame = int(slider.val)
            # Обновляем координаты точек
            new_pos = history[frame]
            points._offsets3d = (new_pos[:, 0], new_pos[:, 1], new_pos[:, 2])
            ax.set_title(f"Кадр: {frame} / {num_frames-1}")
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
        Создает анимацию движения атомов и сохраняет её (или просто показывает).
        """
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
        plt.subplots_adjust(left=0.2)
        
        ax.set_xlim([-self.limit, self.limit])
        ax.set_ylim([-self.limit, self.limit])
        ax.set_zlim([-self.limit, self.limit])
        
        # Создаем пустой объект scatter
        graph = ax.scatter([], [], [], c='royalblue', edgecolors='black', s=50)
        box_lines = self._draw_box(ax)

        # Чекбокс работает и во время анимации
        ax_check = plt.axes([0.02, 0.45, 0.15, 0.1])
        check = CheckButtons(ax_check, ['Границы'], [True])

        def toggle_box(label):
            for line in box_lines:
                line.set_visible(not line.get_visible())

        check.on_clicked(toggle_box)

        def update_anim(num):
            # Обновление заголовка и данных
            ax.set_title(f"Анимация МД | Кадр: {num}")
            new_pos = history[num]
            graph._offsets3d = (new_pos[:, 0], new_pos[:, 1], new_pos[:, 2])
            return [graph] + box_lines

        # Создание анимации
        ani = animation.FuncAnimation(fig, update_anim, frames=len(history),
                                    interval=1000/fps, blit=False)
        
        print("Отображение анимации...")
        plt.show()
        
        # Если нужно сохранить файл (требуется установленный ffmpeg)
        # ani.save(filename, writer='ffmpeg', fps=fps)

    def plot_trajectories(self, history, atom_indices=[0]):
        """
        Дополнительный метод: вывод изменения координат конкретных атомов по времени.
        """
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