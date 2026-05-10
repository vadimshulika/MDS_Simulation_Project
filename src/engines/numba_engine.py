import numpy as np
from numba import njit

# ==============================
# ПЕРИОДИЧЕСКИЕ ГРАНИЦЫ (Симметричные)
# ==============================

@njit
def apply_pbc(pos, L):
    for i in range(pos.shape[0]):
        for d in range(3):
            # Симметричные границы: если частица вылетает за L/2, 
            # она появляется с противоположной стороны
            pos[i, d] -= L * np.round(pos[i, d] / L)

# ==============================
# СИЛЫ ЛЕННАРДА–ДЖОНСА
# ==============================

@njit
def compute_forces(pos, L, epsilon, sigma, cutoff2, r_core2):
    N = pos.shape[0]
    forces = np.zeros_like(pos)
    potential_energy = 0.0

    for i in range(N):
        for j in range(i + 1, N):

            rij0 = pos[i, 0] - pos[j, 0]
            rij1 = pos[i, 1] - pos[j, 1]
            rij2 = pos[i, 2] - pos[j, 2]

            # минимальное изображение (симметричное)
            rij0 -= L * np.round(rij0 / L)
            rij1 -= L * np.round(rij1 / L)
            rij2 -= L * np.round(rij2 / L)

            r2 = rij0 * rij0 + rij1 * rij1 + rij2 * rij2

            # защита от полного наложения (деления на ноль)
            if r2 < 1e-12:
                continue

            # Упругое отталкивание (Hard-core repulsion)
            if r2 < r_core2:
                r2 = r_core2

            if r2 < cutoff2:
                inv_r2 = 1.0 / r2
                sr2 = (sigma * sigma) * inv_r2
                sr6 = sr2 * sr2 * sr2
                sr12 = sr6 * sr6

                potential_energy += 4 * epsilon * (sr12 - sr6)

                force_scalar = 24 * epsilon * (2 * sr12 - sr6) * inv_r2

                fij0 = force_scalar * rij0
                fij1 = force_scalar * rij1
                fij2 = force_scalar * rij2

                forces[i, 0] += fij0
                forces[i, 1] += fij1
                forces[i, 2] += fij2

                forces[j, 0] -= fij0
                forces[j, 1] -= fij1
                forces[j, 2] -= fij2

    return forces, potential_energy

# ==============================
# ОСНОВНОЙ ЦИКЛ VELOCITY VERLET
# ==============================

@njit
def run_md_numba(positions, velocities, steps, dt, mass, L,
                 epsilon, sigma, cutoff2, r_core2, save_intervals):

    N = positions.shape[0]
    
    # 1. Определяем количество кадров, которые будут сохранены
    num_frames = steps // save_intervals
    # Создаем массив: (кол-во кадров, кол-во атомов, 3 координаты)
    pos_history = np.zeros((num_frames, N, 3))

    forces, potential_energy = compute_forces(
        positions, L, epsilon, sigma, cutoff2, r_core2
    )

    kinetic_energy_list = np.zeros(steps)
    potential_energy_list = np.zeros(steps)
    total_energy_list = np.zeros(steps)

    frame_idx = 0
    for step in range(steps):

        # Обновление координат
        for i in range(N):
            for d in range(3):
                positions[i, d] += (
                    velocities[i, d] * dt
                    + 0.5 * forces[i, d] / mass * dt * dt
                )

        apply_pbc(positions, L)

        # 2. Запись текущего состояния в историю
        if step % save_intervals == 0:
            if frame_idx < num_frames:
                # В Numba прямое присваивание среза [frame_idx] = positions 
                # работает эффективно как копирование данных
                pos_history[frame_idx] = positions
                frame_idx += 1

        # Новые силы
        new_forces, potential_energy = compute_forces(
            positions, L, epsilon, sigma, cutoff2, r_core2
        )

        # Обновление скоростей
        for i in range(N):
            for d in range(3):
                velocities[i, d] += 0.5 * (
                    forces[i, d] + new_forces[i, d]
                ) / mass * dt

        forces = new_forces

        # Кинетическая энергия
        kinetic_energy = 0.0
        for i in range(N):
            v2 = (
                velocities[i, 0] * velocities[i, 0]
                + velocities[i, 1] * velocities[i, 1]
                + velocities[i, 2] * velocities[i, 2]
            )
            kinetic_energy += 0.5 * mass * v2

        kinetic_energy_list[step] = kinetic_energy
        potential_energy_list[step] = potential_energy
        total_energy_list[step] = kinetic_energy + potential_energy

    # 3. Возвращаем также и массив истории
    return kinetic_energy_list, potential_energy_list, total_energy_list, pos_history


