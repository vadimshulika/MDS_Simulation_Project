import time

class MDRunner:
    """Класс для запуска различных реализаций МД и сбора метрик."""
    
    def __init__(self, system):
        self.system = system
        self.results = {}
        self.timings = {}

    def execute(self, engine_name, engine_function):
        print(f"\n--- Запуск реализации: {engine_name} ---")
        
        # Получаем чистые начальные данные для этого запуска
        pos, vel = self.system.get_state_copy()
        params = self.system.get_params()
        
        start_time = time.perf_counter()
        
        # Звездочка *params распаковывает кортеж в аргументы функции
        Ek, Ep, Etot, history = engine_function(pos, vel, *params)
        
        end_time = time.perf_counter()
        elapsed = end_time - start_time
        
        # Сохраняем результаты
        self.timings[engine_name] = elapsed
        self.results[engine_name] = {
            'Ek': Ek, 'Ep': Ep, 'Etot': Etot, 'history': history
        }
        
        print(f"[{engine_name}] Завершено за {elapsed:.4f} сек.")

    def print_benchmark(self, reference='Python'):
        """Выводит таблицу сравнения производительности."""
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
        return self.results[engine_name]['history']
        
    def get_energies(self, engine_name):
        res = self.results[engine_name]
        return res['Ek'], res['Ep'], res['Etot']