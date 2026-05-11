"""
Модуль для выполнения фоновых вычислений молекулярной динамики.
"""


from PyQt6.QtCore import QThread, pyqtSignal
from src.core.runner import MDRunner
#from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

class SimulationWorker(QThread):
    """
    Воркер для запуска MD-симуляции в отдельном потоке.
    
    Использует систему сигналов для связи с GUI, что предотвращает 
    зависание основного цикла событий.
    """
    
    # Сигналы для связи с контроллером
    finished = pyqtSignal(tuple)  # Передает (Ek, Ep, Etot, history)
    error = pyqtSignal(str)
    progress = pyqtSignal(int)    # Например, для ProgressBar

    def __init__(self, runner: MDRunner, ):
        """
        Args:
            runner: Экземпляр MDRunner или конкретный движок.
            params (dict): Параметры симуляции.
        """
        super().__init__()
        self.runner = runner
        self.is_running = True
        #self.logger = logging.getLogger("MDSimulation")

    def run(self):
        """Основной метод выполнения задачи."""
        try:
            #self.logger.info("Запуск фонового потока вычислений...")
            self.runner.execute
            # Предположим, ваш движок возвращает кортеж результатов
            results = self.runner.run(**self.params)
            
            #self.logger.info("Вычисления успешно завершены.")
            self.finished.emit(results)
            
        except Exception as e:
            #self.logger.error(f"Критическая ошибка в потоке: {e}")
            self.error.emit(str(e))