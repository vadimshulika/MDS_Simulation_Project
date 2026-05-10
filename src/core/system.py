import numpy as np

class MDSystem:
    """Класс для хранения параметров системы и генерации начальных условий."""
    
    def __init__(self, N, L, dt, steps, mass, epsilon, sigma, save_interval):
        self.N = N
        self.L = L
        self.dt = dt
        self.steps = steps
        self.mass = mass
        self.epsilon = epsilon
        self.sigma = sigma
        
        # Вычисляемые параметры (квадраты расстояний для оптимизации)
        self.cutoff2 = (2.5 * sigma)**2
        self.r_core2 = (0.5 * sigma)**2
        self.save_interval = save_interval
        
        # Инициализация состояний при создании объекта
        self.base_positions = self._init_lattice()
        self.base_velocities = self._init_velocities()

    def _init_lattice(self):
        n_side = int(np.ceil(self.N ** (1/3)))
        spacing = self.L / n_side
        positions = []
        for x in range(n_side):
            for y in range(n_side):
                for z in range(n_side):
                    positions.append([x * spacing, y * spacing, z * spacing])
        
        pos_array = np.array(positions[:self.N], dtype=np.float64)
        pos_array -= np.mean(pos_array, axis=0) # Центрирование ячейки
        return pos_array

    def _init_velocities(self):
        np.random.seed(42) # Фиксируем seed для воспроизводимости тестов
        velocities = np.random.randn(self.N, 3)
        velocities -= velocities.mean(axis=0)
        return velocities

    def get_state_copy(self):
        """Возвращает независимую копию начальных координат и скоростей."""
        return self.base_positions.copy(), self.base_velocities.copy()
        
    def get_params(self):
        """Возвращает кортеж параметров строго в том порядке, 
        в котором их ожидают вычислительные функции."""
        return (self.steps, self.dt, self.mass, self.L, 
                self.epsilon, self.sigma, self.cutoff2, 
                self.r_core2, self.save_interval)