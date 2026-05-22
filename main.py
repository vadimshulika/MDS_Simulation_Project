from src.core.system import MDSystem
from src.core.runner import MDRunner
from src.engines.python_engine import run_md_python
from src.engines.numba_engine import run_md_numba
from src.engines.cupy_engine import run_md_cupy
from src.engines.pycuda_engine import run_md_pycuda
from src.utils.data_manager import DataManager
from src.visualization.visualizer import MDVisualizer

def main():
    # ==============================
    # 1. ЗАДАНИЕ НАЧАЛЬНЫХ УСЛОВИЙ
    # ==============================
    system = MDSystem(
        N=128,             # Количество атомов
        L=10.0,              # Размер коробки
        dt=0.001,            # Шаг интегрирования
        steps=2000,           # Количество шагов
        mass=1.0,            # Масса атома
        epsilon=1.0,         # Параметр Леннарда-Джонса
        sigma=1.0,           # Параметр Леннарда-Джонса
        save_interval=10     # Частота сохранения кадров
    )

    # ==============================
    # 2. ИНИЦИАЛИЗАЦИЯ И ЗАПУСК
    # ==============================
    runner = MDRunner(system)
    
    # Передаем название и саму функцию для выполнения
    runner.execute('Python', run_md_python)
    runner.execute('Numba', run_md_numba)
    runner.execute('CuPy', run_md_cupy)
    runner.execute('PyCuda', run_md_pycuda)
    
    # ==============================
    # 3. ВЫВОД РЕЗУЛЬТАТОВ
    # ==============================
    runner.print_benchmark(reference='Python')

    # ==============================
    # 3. СОХРАНЕНИЕ ДАННЫХ
    # ==============================

    print("\nЗапуск графического модуля...")
    viz = MDVisualizer(system.L)

    # Получение гистограммы распределения начальных скоростей
    initial_positions, initial_velocities = system.get_state_copy()
    viz.plot_velocity_distribution(initial_velocities)

    #Ek, Ep, Etot = runner.get_energies('CuPy')
    #history = runner.get_history('CuPy')

    #viz.plot_energy(Ek, Ep, Etot)
    #viz.plot_interactive_history(history)

    #Ek, Ep, Etot = runner.get_energies('PyCuda')
    #history = runner.get_history('PyCuda')

    #viz.plot_energy(Ek, Ep, Etot)
    #viz.plot_interactive_history(history)

    #DataManager.save_simulation(
    #    "sim_CuPy_64at_2000step", 
    #    pos_history=history, 
    #    e_kin=Ek, 
    #    e_pot=Ep, 
    #    e_tot=Etot,
    #    metadata={'N': system.N, 'L': system.L, 'steps': system.steps}
    #)

    # ==============================
    # 4. ВИЗУАЛИЗАЦИЯ
    # ==============================
    
    
    # Извлекаем данные быстрого Numba-ядра для графиков
    #Ek, Ep, Etot = runner.get_energies('Numba')
    #history = runner.get_history('Numba')

    
    #viz.create_animation(history, fps=30)
    #viz.plot_trajectories(history)

    pass

if __name__ == "__main__":
    main()