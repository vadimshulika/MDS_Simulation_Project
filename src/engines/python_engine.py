import numpy as np

def apply_pbc(pos, L):
    """Применение периодических граничных условий."""
    return pos - L * np.round(pos / L)

def compute_forces(pos, N, L, epsilon, sigma, cutoff2, r_core2):
    """Расчет сил и потенциальной энергии."""
    forces = np.zeros_like(pos)
    potential_energy = 0.0
    
    for i in range(N):
        for j in range(i + 1, N):
            rij = pos[i] - pos[j]
            # Минимальное изображение (PBC)
            rij -= L * np.round(rij / L)
            r2 = np.dot(rij, rij)
            
            if r2 < 1e-12: continue
            if r2 < r_core2: r2 = r_core2 
            
            if r2 < cutoff2:
                r = np.sqrt(r2)
                sr6 = (sigma / r)**6
                sr12 = sr6**2
                
                potential_energy += 4 * epsilon * (sr12 - sr6)
                force_scalar = 24 * epsilon * (2 * sr12 - sr6) / r2
                fij = force_scalar * rij
                
                forces[i] += fij
                forces[j] -= fij
                
    return forces, potential_energy

def run_md_python(positions, velocities, steps, dt, mass, L, 
                  epsilon, sigma, cutoff2, r_core2, save_interval):
    """
    Основной метод запуска вычислений (движок на чистом Python/NumPy).
    Соответствует интерфейсу для MDRunner.
    """
    N = positions.shape[0]
    
    # Предварительный расчет начальных сил
    forces, potential_energy = compute_forces(positions, N, L, epsilon, sigma, cutoff2, r_core2)

    # Инициализация массивов для сбора статистики
    kinetic_energy_list = np.zeros(steps)
    potential_energy_list = np.zeros(steps)
    total_energy_list = np.zeros(steps)
    
    # Список для хранения истории положений
    pos_history = []

    # ОСНОВНОЙ ЦИКЛ VERLET
    for step in range(steps):
        # 1. Обновление координат (r(t+dt))
        positions += velocities * dt + 0.5 * forces / mass * dt**2
        positions = apply_pbc(positions, L)

        # 2. Сохранение истории (с заданным интервалом)
        if step % save_interval == 0:
            pos_history.append(positions.copy())

        # 3. Новые силы (f(t+dt))
        new_forces, potential_energy = compute_forces(positions, N, L, epsilon, sigma, cutoff2, r_core2)

        # 4. Обновление скоростей (v(t+dt))
        velocities += 0.5 * (forces + new_forces) / mass * dt
        forces = new_forces

        # 5. Сбор метрик энергии
        kinetic_energy = 0.5 * mass * np.sum(velocities**2)
        
        kinetic_energy_list[step] = kinetic_energy
        potential_energy_list[step] = potential_energy
        total_energy_list[step] = kinetic_energy + potential_energy

    # Возвращаем кортеж результатов
    return kinetic_energy_list, potential_energy_list, total_energy_list, np.array(pos_history)