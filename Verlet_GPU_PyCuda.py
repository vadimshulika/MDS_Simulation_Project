import os

# Укажите путь к бинарникам CUDA
os.environ['PATH'] += os.pathsep + r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin'

# Укажите путь к компилятору Visual Studio (cl.exe)
# Путь может отличаться в зависимости от вашей версии VS
os.environ['PATH'] += os.pathsep + r'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.43.34808\bin\Hostx64\x64'

import pycuda.autoinit
import pycuda.driver as cuda
import pycuda.gpuarray as gpuarray
from pycuda.compiler import SourceModule
from pycuda.elementwise import ElementwiseKernel
from pycuda.reduction import ReductionKernel
import numpy as np
import matplotlib.pyplot as plt
import time

# ==============================
# ПАРАМЕТРЫ СИСТЕМЫ
# ==============================

N = 256
L = 14.0            # Используем стабильный размер ячейки
dt = 0.005
steps = 2000
mass = 1.0

epsilon = 1.0
sigma = 1.0
cutoff = 2.5 * sigma
cutoff2 = cutoff**2

np.random.seed(42)

# ==============================
# ИНИЦИАЛИЗАЦИЯ (на CPU)
# ==============================

def init_lattice(N, L):
    n_side = int(np.ceil(N ** (1/3)))
    spacing = L / n_side
    pos = []
    for x in range(n_side):
        for y in range(n_side):
            for z in range(n_side):
                pos.append([x*spacing, y*spacing, z*spacing])
    return np.array(pos[:N], dtype=np.float64)

positions_cpu = init_lattice(N, L)
velocities_cpu = np.random.randn(N, 3).astype(np.float64)
velocities_cpu -= np.mean(velocities_cpu, axis=0)

# ==============================
# ПЕРЕНОС ДАННЫХ НА GPU (PyCUDA)
# ==============================
# gpuarray.to_gpu копирует numpy-массивы в память видеокарты
pos_gpu = gpuarray.to_gpu(positions_cpu)
vel_gpu = gpuarray.to_gpu(velocities_cpu)

# Выделяем пустые массивы под силы и энергию прямо на GPU
force_gpu = gpuarray.zeros_like(pos_gpu)
new_force_gpu = gpuarray.zeros_like(pos_gpu)
pot_energy_gpu = gpuarray.zeros(N, dtype=np.float64)

# ==============================
# CUDA ЯДРО: РАСЧЕТ СИЛ (O(N^2))
# ==============================

mod = SourceModule("""
extern "C" __global__
void compute_forces(
    const double* pos, 
    double* forces, 
    double* pot_energies,
    int N, double L, double epsilon, double sigma, double cutoff2
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= N) return;

    double xi = pos[i * 3 + 0];
    double yi = pos[i * 3 + 1];
    double zi = pos[i * 3 + 2];

    double fx = 0.0; double fy = 0.0; double fz = 0.0;
    double pe = 0.0;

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

    forces[i * 3 + 0] = fx;
    forces[i * 3 + 1] = fy;
    forces[i * 3 + 2] = fz;
    pot_energies[i] = pe * 0.5;
}
""")

force_kernel = mod.get_function("compute_forces")

# Настройка сетки потоков
block_size = 256
grid_size = (N + block_size - 1) // block_size

def get_forces(pos_array, force_array):
    # Запускаем ядро. Важно передавать типы данных строго через numpy (np.int32, np.float64)
    force_kernel(
        pos_array, force_array, pot_energy_gpu,
        np.int32(N), np.float64(L), np.float64(epsilon), 
        np.float64(sigma), np.float64(cutoff2),
        block=(block_size, 1, 1), grid=(grid_size, 1)
    )
    # Суммируем энергию с помощью встроенной редукции PyCUDA
    return gpuarray.sum(pot_energy_gpu).get()

# ==============================
# СМАРТ-ЯДРА ДЛЯ VELOCITY VERLET (O(N))
# ==============================
# ElementwiseKernel позволяет выполнять векторные операции без создания лишних копий в VRAM

# 1. Обновление позиций и применение PBC
update_pos_pbc = ElementwiseKernel(
    "double *pos, double *vel, double *force, double dt, double mass, double L",
    """
    pos[i] += vel[i] * dt + 0.5 * (force[i] / mass) * dt * dt;
    pos[i] = fmod(pos[i], L);
    if (pos[i] < 0) pos[i] += L;
    """,
    "update_pos_pbc"
)

# 2. Обновление скоростей
update_vel = ElementwiseKernel(
    "double *vel, double *force, double *new_force, double dt, double mass",
    "vel[i] += 0.5 * (force[i] + new_force[i]) / mass * dt;",
    "update_vel"
)

# ==============================
# ПОДГОТОВКА К ЦИКЛУ
# ==============================

initial_pot = get_forces(pos_gpu, force_gpu)

Ek_list = np.zeros(steps)
Ep_list = np.zeros(steps)
Etot_list = np.zeros(steps)

start_time = time.time()

# ==============================
# ЯДРА ДЛЯ ПОДСЧЕТА И СОХРАНЕНИЯ ЭНЕРГИЙ НА GPU
# ==============================
# Сверхбыстрые функции суммирования прямо в видеопамяти
sum_pot = ReductionKernel(np.float64, neutral="0", reduce_expr="a+b", map_expr="x[i]", arguments="double *x")
dot_vel = ReductionKernel(np.float64, neutral="0", reduce_expr="a+b", map_expr="x[i]*y[i]", arguments="double *x, double *y")

# Выделяем массивы для хранения истории на самой видеокарте
Ek_gpu_history = gpuarray.zeros(steps, dtype=np.float64)
Ep_gpu_history = gpuarray.zeros(steps, dtype=np.float64)
Etot_gpu_history = gpuarray.zeros(steps, dtype=np.float64)

# Микро-ядро, которое запишет энергии в массивы истории без участия CPU
save_energies_mod = SourceModule("""
__global__ void save_energies(double* Ek_hist, double* Ep_hist, double* Etot_hist, 
                              double* v2_val, double* ep_val, int step, double mass) {
    // v2_val и ep_val - это массивы из 1 элемента, полученные после ReductionKernel
    double ek = 0.5 * mass * v2_val[0];
    double ep = ep_val[0];
    
    Ek_hist[step] = ek;
    Ep_hist[step] = ep;
    Etot_hist[step] = ek + ep;
}
""")
save_energies = save_energies_mod.get_function("save_energies")

# ==============================
# ГЛАВНЫЙ ЦИКЛ (100% Изоляция от CPU)
# ==============================
start_time = time.time()

for step in range(steps):
    
    # 1. r(t + dt)
    update_pos_pbc(pos_gpu, vel_gpu, force_gpu, dt, mass, L)

    # 2. f(t + dt)
    force_kernel(
        pos_gpu, new_force_gpu, pot_energy_gpu,
        np.int32(N), np.float64(L), np.float64(epsilon), 
        np.float64(sigma), np.float64(cutoff2),
        block=(block_size, 1, 1), grid=(grid_size, 1)
    )

    # 3. v(t + dt)
    update_vel(vel_gpu, force_gpu, new_force_gpu, dt, mass)

    # 4. Перекидываем указатели
    force_gpu, new_force_gpu = new_force_gpu, force_gpu

    # 5. Считаем энергии (результат остается на GPU)
    ep_scalar_gpu = sum_pot(pot_energy_gpu)
    v2_scalar_gpu = dot_vel(vel_gpu, vel_gpu)

    # 6. Сохраняем значения в историю (работает 1 поток на видеокарте)
    save_energies(
        Ek_gpu_history, Ep_gpu_history, Etot_gpu_history,
        v2_scalar_gpu, ep_scalar_gpu, np.int32(step), np.float64(mass),
        block=(1, 1, 1), grid=(1, 1)
    )

# Ждем, пока видеокарта закончит все 2000 шагов
cuda.Context.synchronize()
print(f"Время симуляции (PyCUDA): {time.time() - start_time:.3f} сек")

# Скачиваем готовые массивы на процессор ОДИН РАЗ
Ek_list = Ek_gpu_history.get()
Ep_list = Ep_gpu_history.get()
Etot_list = Etot_gpu_history.get()

print(f"Время симуляции (PyCUDA): {time.time() - start_time:.3f} сек")

# ==============================
# ГРАФИК
# ==============================

plt.plot(Etot_list, label="Total Energy")
plt.plot(Ek_list, label="Kinetic Energy")
plt.plot(Ep_list, label="Potential Energy")
plt.legend()
plt.title("PyCUDA Molecular Dynamics")
plt.xlabel("Step")
plt.ylabel("Energy")
plt.show()

print("Средняя энергия:", np.mean(Etot_list))
print("Флуктуации (Std):", np.std(Etot_list))