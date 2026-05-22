"""
Module acting as a test harness and benchmarking utility for MD executions.

Facilitates runtime measurement, automated state injection, and data 
aggregation across diverse execution architectures (CPU, Numba, CUDA).
"""

import time


class MDRunner:
    """
    Orchestrates the benchmarking process and maintains calculation logs.
    
    Attributes:
        system (MDSystem): Instance of the active physical system model.
        results (dict): Storage mapping engine names to output metrics.
        timings (dict): Storage mapping engine names to execution runtimes.
    """

    def __init__(self, system):
        """Initialize the benchmarking wrapper with a given system model."""
        self.system = system
        self.results = {}
        self.timings = {}

    def execute(self, engine_name, engine_function):
        """
        Execute a specific molecular dynamics engine and collect metrics.

        Args:
            engine_name (str): Identifier label for the testing routine.
            engine_function (callable): Direct execution reference of the engine.
        """
        print(f"\n--- Запуск реализации: {engine_name} ---")

        # Fetch pristine initial configurations for decoupled execution
        pos, vel = self.system.get_state_copy()
        params = self.system.get_params()

        start_time = time.perf_counter()

        # Unpack the parameters tuple into functional arguments
        Ek, Ep, Etot, history = engine_function(pos, vel, *params)

        end_time = time.perf_counter()
        elapsed = end_time - start_time

        # Store isolated metrics and computational benchmarks
        self.timings[engine_name] = elapsed
        self.results[engine_name] = {
            "Ek": Ek,
            "Ep": Ep,
            "Etot": Etot,
            "history": history,
        }

        print(f"[{engine_name}] Завершено за {elapsed:.4f} сек.")

    def print_benchmark(self, reference="Python"):
        """
        Render a structured comparison matrix showcasing execution efficiency.

        Args:
            reference (str): Base engine to calculate relative speedup against.
        """
        print("\n======================================")
        print("ИТОГОВОЕ СРАВНЕНИЕ ПРОИЗВОДИТЕЛЬНОСТИ:")
        print("======================================")
        for name, t in self.timings.items():
            print(f"{name:10s} | {t:8.4f} сек.")

        if reference in self.timings and len(self.timings) > 1:
            ref_time = self.timings[reference]
            print(f"\nУскорение относительно {reference}:")
            for name, t in self.timings.items():
                if name != reference:
                    speedup = ref_time / t
                    print(f"- {name}: в {speedup:.1f} раз(а)")
        print("======================================")

    def get_history(self, engine_name):
        """
        Extract coordinate trajectory frames for a completed simulation run.

        Args:
            engine_name (str): Registered engine key identifier.

        Returns:
            numpy.ndarray: Trajectory positions array.
        """
        return self.results[engine_name]["history"]

    def get_energies(self, engine_name):
        """
        Extract thermodynamic energy arrays for statistical plotting.

        Args:
            engine_name (str): Registered engine key identifier.

        Returns:
            tuple: Sequences corresponding to (Kinetic, Potential, Total) energies.
        """
        res = self.results[engine_name]
        return res["Ek"], res["Ep"], res["Etot"]