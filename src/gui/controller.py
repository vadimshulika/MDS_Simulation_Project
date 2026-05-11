"""
Модуль контроллера графического интерфейса для симуляции молекулярной динамики.
"""

import numpy as np
from PyQt6.QtWidgets import QMainWindow, QMessageBox
from src.gui.forms.mainWindow import Ui_MainWindow
from src.core.system import MDSystem
from src.core.runner import MDRunner

class MDSimulationApp(QMainWindow):
    """
    Главный класс приложения, связывающий UI и вычислительную логику.

    Следует принципу единственной ответственности (Single Responsibility):
    управляет состоянием виджетов и координирует запуск симуляции.
    """

    def __init__(self):
        """Инициализация окна, загрузка формы и привязка событий."""
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        # Инкапсулируем состояние симуляции
        params = self._get_parameters(self)
        self.system = MDSystem(
            N=params['N'],
            L=params['L'],              
            dt=params['dt'],            
            steps=params['steps'],           
            mass=params['mass'],            
            epsilon=params['epsilon'],         
            sigma=params['sigma'],           
            save_interval=params['save_interval']
        )
        runner = MDRunner(self.system)

        self._setup_connections()

    def _setup_connections(self):
        """Привязка обработчиков событий к элементам управления."""
        self.ui.start_simulation_btn.clicked.connect(self.run_simulation)

    def _get_parameters(self) -> dict:
        """
        Собирает параметры из полей ввода формы.

        Returns:
            dict: Словарь с физическими параметрами симуляции.
        """
        try:
            return {
                "N": int(self.ui.amount_atoms_sb.value()),
                "L": float(self.ui.space_size_dsb.value()),
                "dt": float(self.ui.integration_step_dsb.value()),
                "steps": int(self.ui.amount_steps_sb.value()),
                "mass": float(self.ui.mass_atoms_sb.value()),
                "epsilon": float(self.ui.epsilon_dsb.value()),
                "sigma": float(self.ui.sigma_dsb.value()),
                "save_interval": int(self.ui.save_interval_sb.value())
            }
        except ValueError as err:
            QMessageBox.critical(self, "Ошибка ввода", f"Некорректные данные: {err}")
            return None

    def run_simulation(self):
        """
        Запуск процесса вычислений.

        Выбирает нужный движок на основе состояния UI (RadioButtons)
        и обновляет графики после завершения.
        """
        params = self._get_parameters()
        if not params:
            return

        # Выбор стратегии (движка) — паттерн Strategy
        engine_name = self._get_selected_engine()
        
        # Блокируем интерфейс на время расчетов
        self.ui.btn_start.setEnabled(False)
        self.statusBar().showMessage(f"Вычисление через {engine_name}...")

        try:
            # Здесь вызывается логика вашего MDRunner
            # Для реального приложения лучше использовать QThread, 
            # чтобы GUI не "замерзал"
            results = self._execute_calculation(engine_name, params)
            self._update_plots(results)
            self.statusBar().showMessage("Готово", 5000)
        except Exception as e:
            QMessageBox.critical(self, "Ошибка симуляции", str(e))
        finally:
            self.ui.btn_start.setEnabled(True)

    def _get_selected_engine(self) -> str:
        """Определяет выбранный пользователем движок по RadioButton."""
        if self.ui.radio_cupy.isChecked():
            return "CuPy"
        if self.ui.radio_numba.isChecked():
            return "Numba"
        return "Python"

    def _update_plots(self, results):
        """
        Отрисовка результатов на встроенных графиках.
        
        Args:
            results: Кортеж (Ek, Ep, Etot, history).
        """
        ek, ep, etot, _ = results
        self.ui.plot_widget.canvas.axes.clear()
        self.ui.plot_widget.canvas.axes.plot(etot, label="Total Energy")
        self.ui.plot_widget.canvas.axes.legend()
        self.ui.plot_widget.canvas.draw()

    def _reset_inputs(self):
        """Сброс всех полей ввода к значениям по умолчанию."""
        self.ui.input_steps.setText("2000")
        self.ui.input_dt.setText("0.005")
        # ... и так далее