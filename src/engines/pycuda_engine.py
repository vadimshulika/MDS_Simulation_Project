"""
Module for PyCUDA-accelerated molecular dynamics.

Optimized for consumer GPUs (FP32) with asynchronous memory transfers
and isolated context execution.
"""

import atexit
import numpy as np
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pycuda.elementwise import ElementwiseKernel
import pycuda.gpuarray as gpuarray
from pycuda.reduction import ReductionKernel

# Initialize PyCUDA and primary context
cuda.init()
cu_device = cuda.Device(0)

cu_context = cu_device.retain_primary_context()
cu_context.push()


def cleanup_context():
    """Pop and release the primary CUDA context on application exit."""
    cu_context.pop()
    if hasattr(cuda.device_attribute, 'RELEASE_PRIMARY_CONTEXT'):
        cu_device.release_primary_context()


atexit.register(cleanup_context)

# ==============================================================================
# C++ KERNEL COMPILATION (GPU)
# ==============================================================================

# 1. Main force calculation kernel (FP32)
mod_forces = SourceModule("""
extern "C" __global__
void compute_forces(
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

    float fx = 0.0f; float fy = 0.0f; float fz = 0.0f;
    float pe = 0.0f;

    for (int j = 0; j < N; j++) {
        if (i == j) continue;

        float dx = xi - pos[j * 3 + 0];
        float dy = yi - pos[j * 3 + 1];
        float dz = zi - pos[j * 3 + 2];

        // Symmetric minimum image convention (Periodic Boundary Conditions)
        dx -= L * roundf(dx / L);
        dy -= L * roundf(dy / L);
        dz -= L * roundf(dz / L);

        float r2 = dx * dx + dy * dy + dz * dz;

        if (r2 < 1e-12f) continue;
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
""")
force_kernel = mod_forces.get_function("compute_forces")

# 2. Vectorized elementwise kernels for the Velocity Verlet algorithm
update_pos_pbc = ElementwiseKernel(
    "float *pos, float *vel, float *force, float dt, float mass, float L",
    """
    pos[i] += vel[i] * dt + 0.5f * (force[i] / mass) * dt * dt;
    pos[i] -= L * roundf(pos[i] / L); // Symmetric PBC mapping
    """,
    "update_pos_pbc"
)

update_vel = ElementwiseKernel(
    "float *vel, float *force, float *new_force, float dt, float mass",
    "vel[i] += 0.5f * (force[i] + new_force[i]) / mass * dt;",
    "update_vel"
)

# 3. Reduction and specialized kernels for energy tracking within VRAM
sum_pot = ReductionKernel(
    np.float32, neutral="0", reduce_expr="a+b", map_expr="x[i]",
    arguments="float *x"
)
dot_vel = ReductionKernel(
    np.float32, neutral="0", reduce_expr="a+b", map_expr="x[i]*y[i]",
    arguments="float *x, float *y"
)

mod_save = SourceModule("""
__global__ void save_energies(float* Ek_hist, float* Ep_hist, float* Etot_hist, 
                              float* v2_val, float* ep_val, int step, float mass) {
    float ek = 0.5f * mass * v2_val[0];
    float ep = ep_val[0] * 0.5f; // Adjustment for double-counted pairs
    
    Ek_hist[step] = ek;
    Ep_hist[step] = ep;
    Etot_hist[step] = ek + ep;
}
""")
save_energies_kernel = mod_save.get_function("save_energies")


# ==============================================================================
# ISOLATED EXECUTION INTERFACE
# ==============================================================================

def run_md_pycuda(positions, velocities, steps, dt, mass, L,
                  epsilon, sigma, cutoff2, r_core2, save_interval):
    """
    Execute the molecular dynamics loop using PyCUDA acceleration.

    Args:
        positions (numpy.ndarray): Initial particle positions on host.
        velocities (numpy.ndarray): Initial particle velocities on host.
        steps (int): Total number of simulation steps.
        dt (float): Integration time step.
        mass (float): Particle mass.
        L (float): Box size.
        epsilon (float): Lennard-Jones energy parameter.
        sigma (float): Lennard-Jones distance parameter.
        cutoff2 (float): Squared cutoff distance.
        r_core2 (float): Squared soft-core distance.
        save_interval (int): Frequency of saving coordinate frames.

    Returns:
        tuple: Arrays containing (kinetic_energy, potential_energy,
               total_energy, position_history).
    """
    N = positions.shape[0]

    # Strict type casting for float32 compatibility
    f_L = np.float32(L)
    f_eps = np.float32(epsilon)
    f_sig = np.float32(sigma)
    f_cut2 = np.float32(cutoff2)
    f_rcore2 = np.float32(r_core2)
    f_dt = np.float32(dt)
    f_mass = np.float32(mass)

    # Allocate GPU arrays and transfer data
    pos_gpu = gpuarray.to_gpu(positions.astype(np.float32))
    vel_gpu = gpuarray.to_gpu(velocities.astype(np.float32))
    
    # Symmetrically center initial positions
    update_pos_pbc(
        pos_gpu, gpuarray.zeros_like(vel_gpu), gpuarray.zeros_like(vel_gpu),
        np.float32(0.0), f_mass, f_L
    )

    force_gpu = gpuarray.zeros_like(pos_gpu)
    new_force_gpu = gpuarray.zeros_like(pos_gpu)
    pot_energy_gpu = gpuarray.zeros(N, dtype=np.float32)

    Ek_hist_gpu = gpuarray.zeros(steps, dtype=np.float32)
    Ep_hist_gpu = gpuarray.zeros(steps, dtype=np.float32)
    Etot_hist_gpu = gpuarray.zeros(steps, dtype=np.float32)

    # Grid parameters
    block_size = 256
    grid_size = (N + block_size - 1) // block_size

    # Prepare asynchronous transfer infrastructure
    num_frames = max(1, steps // save_interval)
    host_history = cuda.pagelocked_empty((num_frames, N, 3), dtype=np.float32)
    transfer_stream = cuda.Stream()

    # Initial force calculation (t = 0)
    force_kernel(
        pos_gpu, force_gpu, pot_energy_gpu,
        np.int32(N), f_L, f_eps, f_sig, f_cut2, f_rcore2,
        block=(block_size, 1, 1), grid=(grid_size, 1)
    )

    frame_idx = 0

    # Main Verlet Loop
    for step in range(steps):
        
        # 1. Update coordinates r(t + dt)
        update_pos_pbc(pos_gpu, vel_gpu, force_gpu, f_dt, f_mass, f_L)

        # 2. Asynchronous trajectory streaming to host pinned memory
        if step % save_interval == 0 and frame_idx < num_frames:
            cuda.memcpy_dtoh_async(
                host_history[frame_idx], pos_gpu.gpudata,
                stream=transfer_stream
            )
            frame_idx += 1

        # 3. Calculate new forces f(t + dt)
        force_kernel(
            pos_gpu, new_force_gpu, pot_energy_gpu,
            np.int32(N), f_L, f_eps, f_sig, f_cut2, f_rcore2,
            block=(block_size, 1, 1), grid=(grid_size, 1)
        )

        # 4. Update velocities v(t + dt)
        update_vel(vel_gpu, force_gpu, new_force_gpu, f_dt, f_mass)

        # Swap pointers (Velocity Verlet symplecticity)
        force_gpu, new_force_gpu = new_force_gpu, force_gpu

        # 5. Compute and log thermodynamic metrics directly on the GPU
        ep_scalar_gpu = sum_pot(pot_energy_gpu)
        v2_scalar_gpu = dot_vel(vel_gpu, vel_gpu)

        save_energies_kernel(
            Ek_hist_gpu, Ep_hist_gpu, Etot_hist_gpu,
            v2_scalar_gpu, ep_scalar_gpu, np.int32(step), f_mass,
            block=(1, 1, 1), grid=(1, 1)
        )

    # Synchronize GPU operations before transferring data back
    cuda.Context.synchronize()
    transfer_stream.synchronize()

    return (
        Ek_hist_gpu.get(),
        Ep_hist_gpu.get(),
        Etot_hist_gpu.get(),
        np.copy(host_history)  # Copy from page-locked memory to standard RAM
    )