"""
Module for CUDA-accelerated molecular dynamics using CuPy.
Optimized for consumer GPUs (FP32) with asynchronous memory transfers.
"""
import cupy as cp
import numpy as np

# ==============================
# CUDA ЯДРО ДЛЯ РАСЧЕТА СИЛ (ОПТИМИЗИРОВАНО ПОД FP32)
# ==============================
cuda_source = '''
extern "C" __global__
void compute_forces_kernel(
    const float* pos, 
    float* forces, 
    float* pot_energies,
    int N, float L, float epsilon, float sigma, float cutoff2, float r_core2
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    
    if (i >= N) return;

    float xi = pos[i * 3 + 0];
    float yi = pos[i * 3 + 1];
    float zi = pos[i * 3 + 2];

    float fx = 0.0f;
    float fy = 0.0f;
    float fz = 0.0f;
    float pe = 0.0f;

    for (int j = 0; j < N; j++) {
        if (i == j) continue;

        float dx = xi - pos[j * 3 + 0];
        float dy = yi - pos[j * 3 + 1];
        float dz = zi - pos[j * 3 + 2];

        // Симметричное минимальное изображение (PBC)
        dx -= L * roundf(dx / L);
        dy -= L * roundf(dy / L);
        dz -= L * roundf(dz / L);

        float r2 = dx*dx + dy*dy + dz*dz;

        // Защита от деления на ноль
        if (r2 < 1e-12f) continue;
        
        // Упругое отталкивание (Hard-core)
        if (r2 < r_core2) r2 = r_core2;

        if (r2 < cutoff2) {
            float inv_r2 = 1.0f / r2;
            float sr2 = (sigma * sigma) * inv_r2;
            float sr6 = sr2 * sr2 * sr2;
            float sr12 = sr6 * sr6;

            pe += 4.0f * epsilon * (sr12 - sr6);

            float f_scalar = 24.0f * epsilon * (2.0f * sr12 - sr6) * inv_r2;
            fx += f_scalar * dx;
            fy += f_scalar * dy;
            fz += f_scalar * dz;
        }
    }

    forces[i * 3 + 0] = fx;
    forces[i * 3 + 1] = fy;
    forces[i * 3 + 2] = fz;
    pot_energies[i] = pe;
}
'''

force_kernel = cp.RawKernel(cuda_source, 'compute_forces_kernel')

def run_md_cupy(positions, velocities, steps, dt, mass, L, 
                epsilon, sigma, cutoff2, r_core2, save_interval):
    
    device = cp.cuda.Device(0)
    device.use()
    
    N = positions.shape[0]
    if N == 0:
        raise ValueError("Количество частиц N не может быть нулевым.")
    
    # 1. Приведение типов
    f_L = np.float32(L)
    f_eps = np.float32(epsilon)
    f_sig = np.float32(sigma)
    f_cut2 = np.float32(cutoff2)
    f_rcore2 = np.float32(r_core2)
    f_dt = np.float32(dt)
    f_mass = np.float32(mass)
    
    # 2. Перенос данных в VRAM
    d_pos = cp.array(positions, dtype=cp.float32, copy=True)
    d_vel = cp.array(velocities, dtype=cp.float32, copy=True)
    
    # Принудительное центрирование системы при инициализации (симметричные PBC)
    d_pos -= f_L * cp.round(d_pos / f_L)

    # Буферы для сил: текущие и предыдущего шага
    d_forces = cp.zeros((N, 3), dtype=cp.float32)
    d_old_forces = cp.zeros((N, 3), dtype=cp.float32)
    d_pot_energies = cp.zeros(N, dtype=cp.float32)
    
    threads_per_block = 256
    blocks_per_grid = (N + threads_per_block - 1) // threads_per_block
    
    # 3. Настройка асинхронной передачи
    num_frames = max(1, steps // save_interval)

    # Аллокация pinned памяти
    mem_size = int(num_frames * N * 3 * 4)
    pinned_mem = cp.cuda.alloc_pinned_memory(mem_size)
    host_history = np.ndarray((num_frames, N, 3), dtype=np.float32, buffer=pinned_mem)
    transfer_stream = cp.cuda.Stream(non_blocking=True)

    def compute_forces_gpu():
        d_forces.data.memset(0, d_forces.nbytes)
        d_pot_energies.data.memset(0, d_pot_energies.nbytes)
        force_kernel(
            (blocks_per_grid,), (threads_per_block,),
            (d_pos, d_forces, d_pot_energies, N, f_L, f_eps, f_sig, f_cut2, f_rcore2)
        )
        return cp.sum(d_pot_energies) * 0.5

    # Первичный расчет сил (до начала цикла)
    potential_energy = compute_forces_gpu()

    Ek_array = cp.zeros(steps, dtype=cp.float32)
    Ep_array = cp.zeros(steps, dtype=cp.float32)
    Etot_array = cp.zeros(steps, dtype=cp.float32)

    frame_idx = 0

    # ОСНОВНОЙ ЦИКЛ 
    for step in range(steps):
        # Сохраняем старые силы до их обновления ядром
        d_old_forces[:] = d_forces

        # 1. Обновление координат 
        d_pos += d_vel * f_dt + 0.5 * d_forces / f_mass * (f_dt * f_dt)
        
        # Симметричные PBC
        d_pos -= f_L * cp.round(d_pos / f_L)

        # 2. Асинхронное сохранение
        if step % save_interval == 0 and frame_idx < num_frames:
            d_pos.get(out=host_history[frame_idx], stream=transfer_stream)
            frame_idx += 1

        # 3. Новые силы (перезаписывает d_forces)
        new_potential_energy = compute_forces_gpu()

        # 4. Обновление скоростей с использованием старых и новых сил
        d_vel += 0.5 * (d_old_forces + d_forces) / f_mass * f_dt 
        
        # Расчет энергий
        kinetic_energy = 0.5 * f_mass * cp.sum(d_vel**2)
        
        Ek_array[step] = kinetic_energy
        Ep_array[step] = new_potential_energy
        Etot_array[step] = kinetic_energy + new_potential_energy

    # Синхронизация потоков
    cp.cuda.Stream.null.synchronize()
    transfer_stream.synchronize()

    return (
        cp.asnumpy(Ek_array), 
        cp.asnumpy(Ep_array), 
        cp.asnumpy(Etot_array), 
        host_history.copy()
    )