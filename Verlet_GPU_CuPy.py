"""Данный код выполняет вычисления на GPU написав свою собственное CUDA-ядро (kernel). С помощью cp.RawKernel мы запускаем кусок кода на С++, 
который CuPy скомпилирует "на лету" и забросит прямо в графический чип."""

import cupy as cp
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# ПАРАМЕТРЫ
# ==============================

N = 256
L = 14.0            # Увеличили размер коробки для стабильности
dt = 0.005
steps = 2000
mass = 1.0

epsilon = 1.0
sigma = 1.0
cutoff = 2.5 * sigma
cutoff2 = cutoff**2

cp.random.seed(42)

# ==============================
# CUDA ЯДРО ДЛЯ РАСЧЕТА СИЛ
# ==============================
# Этот код на C++ будет выполняться прямо на ядрах видеокарты
cuda_source = '''
extern "C" __global__
void compute_forces_kernel(
    const double* pos, 
    double* forces, 
    double* pot_energies,
    int N, double L, double epsilon, double sigma, double cutoff2
) {
    // Получаем уникальный номер потока (каждый поток обрабатывает один атом 'i')
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    
    // Защита от выхода за пределы массива
    if (i >= N) return;

    double xi = pos[i * 3 + 0];
    double yi = pos[i * 3 + 1];
    double zi = pos[i * 3 + 2];

    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    double pe = 0.0;

    // Цикл по всем остальным атомам 'j'
    for (int j = 0; j < N; j++) {
        if (i == j) continue;

        double dx = xi - pos[j * 3 + 0];
        double dy = yi - pos[j * 3 + 1];
        double dz = zi - pos[j * 3 + 2];

        // Минимальное изображение (PBC)
        dx -= L * round(dx / L);
        dy -= L * round(dy / L);
        dz -= L * round(dz / L);

        double r2 = dx*dx + dy*dy + dz*dz;

        // Считаем физику ТОЛЬКО если атом близко
        if (r2 > 1e-12 && r2 < cutoff2) {
            double inv_r2 = 1.0 / r2;
            double sr2 = (sigma * sigma) * inv_r2;
            double sr6 = sr2 * sr2 * sr2;
            double sr12 = sr6 * sr6;

            pe += 4.0 * epsilon * (sr12 - sr6);

            double f_scalar = 24.0 * epsilon * (2.0 * sr12 - sr6) * inv_r2;
            fx += f_scalar * dx;
            fy += f_scalar * dy;
            fz += f_scalar * dz;
        }
    }

    // Записываем итоговую силу для атома 'i'
    forces[i * 3 + 0] = fx;
    forces[i * 3 + 1] = fy;
    forces[i * 3 + 2] = fz;
    
    // Энергия считается дважды (пара i-j и j-i), поэтому делим пополам
    pot_energies[i] = pe * 0.5;
}
'''

# Компилируем ядро
force_kernel = cp.RawKernel(cuda_source, 'compute_forces_kernel')

# ==============================
# ИНИЦИАЛИЗАЦИЯ
# ==============================

def init_lattice(N, L):
    n_side = int(np.ceil(N ** (1/3)))
    spacing = L / n_side
    pos = []
    for x in range(n_side):
        for y in range(n_side):
            for z in range(n_side):
                pos.append([x*spacing, y*spacing, z*spacing])
    # Очень важно использовать float64 для совпадения типов с C++ ядром
    return cp.array(pos[:N], dtype=cp.float64)

positions = init_lattice(N, L)
velocities = cp.random.randn(N, 3, dtype=cp.float64)
velocities -= cp.mean(velocities, axis=0)

# ==============================
# ФУНКЦИИ ВЫЗОВА
# ==============================

def apply_pbc(pos):
    return pos % L

def compute_forces_gpu(pos):
    forces = cp.zeros_like(pos)
    pot_energies = cp.zeros(N, dtype=cp.float64)
    
    # Настраиваем сетку потоков для GPU (по 256 потоков в блоке)
    threads_per_block = 256
    blocks_per_grid = (N + threads_per_block - 1) // threads_per_block
    
    # Запускаем C++ код на видеокарте
    force_kernel(
        (blocks_per_grid,), (threads_per_block,),
        (pos, forces, pot_energies, N, L, epsilon, sigma, cutoff2)
    )
    
    potential_energy = cp.sum(pot_energies) * 0.5
    return forces, potential_energy

# ==============================
# ПОДГОТОВКА И ГЛАВНЫЙ ЦИКЛ
# ==============================

forces, potential_energy = compute_forces_gpu(positions)

Ek_array = cp.zeros(steps, dtype=cp.float64)
Ep_array = cp.zeros(steps, dtype=cp.float64)
Etot_array = cp.zeros(steps, dtype=cp.float64)

# Холостой прогон для компиляции JIT (чтобы не портить замеры скорости)
_, _ = compute_forces_gpu(positions) 

import time
start_time = time.time()

for step in range(steps):
    positions += velocities*dt + 0.5*forces/mass*dt**2
    positions = apply_pbc(positions)

    new_forces, potential_energy = compute_forces_gpu(positions)

    velocities += 0.5*(forces + new_forces)/mass*dt
    forces = new_forces

    kinetic_energy = 0.5 * mass * cp.sum(velocities**2)
    total_energy = kinetic_energy + potential_energy

    Ek_array[step] = kinetic_energy
    Ep_array[step] = potential_energy
    Etot_array[step] = total_energy

cp.cuda.Stream.null.synchronize() # Ждем завершения всех вычислений GPU
print(f"Время симуляции (GPU Kernel): {time.time() - start_time:.3f} сек")

# Переносим данные на CPU
Ek_list = Ek_array.get()
Ep_list = Ep_array.get()
Etot_list = Etot_array.get()

# ==============================
# ГРАФИК
# ==============================

plt.plot(Etot_list, label="Total Energy")
plt.plot(Ek_list, label="Kinetic Energy")
plt.plot(Ep_list, label="Potential Energy")
plt.legend()
plt.title("GPU Molecular Dynamics (Raw CUDA Kernel)")
plt.show()

print("Средняя энергия:", np.mean(Etot_list))
print("Флуктуации:", np.std(Etot_list))