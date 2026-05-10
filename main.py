from src.core.system import MDSystem
from src.core.runner import MDRunner
from src.engines.python_engine import run_md_python
from src.engines.numba_engine import run_md_numba
from src.visualization.visualizer import MDVisualizer

def main():
    # ==============================
    # 1. ЗАДАНИЕ НАЧАЛЬНЫХ УСЛОВИЙ
    # ==============================
    system = MDSystem(
        N=1024,               # Количество атомов
        L=10.0,              # Размер коробки
        dt=0.002,            # Шаг интегрирования
        steps=2000,          # Количество шагов
        mass=1.0,            # Масса атома
        epsilon=1.0,         # Параметр Леннарда-Джонса
        sigma=1.0,           # Параметр Леннарда-Джонса
        save_interval=50     # Частота сохранения кадров
    )

    # ==============================
    # 2. ИНИЦИАЛИЗАЦИЯ И ЗАПУСК
    # ==============================
    runner = MDRunner(system)
    
    # Передаем название и саму функцию для выполнения
    #runner.execute('Python', run_md_python)
    runner.execute('Numba', run_md_numba)
    
    # ==============================
    # 3. ВЫВОД РЕЗУЛЬТАТОВ
    # ==============================
    runner.print_benchmark(reference='Python')

    # ==============================
    # 4. ВИЗУАЛИЗАЦИЯ
    # ==============================
    print("\nЗапуск графического модуля...")
    viz = MDVisualizer(system.L)
    
    # Извлекаем данные быстрого Numba-ядра для графиков
    Ek, Ep, Etot = runner.get_energies('Numba')
    history = runner.get_history('Numba')
    
    viz.plot_energy(Ek, Ep, Etot)
    viz.plot_interactive_history(history)
    viz.create_animation(history, fps=30)
    viz.plot_trajectories(history)

    #Ek, Ep, Etot = runner.get_energies('Python')
    #history = runner.get_history('Python')

    #viz.plot_energy(Ek, Ep, Etot)
    #viz.plot_interactive_history(history)
    #viz.create_animation(history, fps=30)

    pass

if __name__ == "__main__":
    main()