#include <md/integrators/IntegrationKernels.cuh>

#include <md/core/State.hpp>

namespace md::integrators {
    template <StateMode mode>
    __global__ void velocity_verlet_stepone_kernel(
        const float dt, 
        const float dt_half_conv, 
        const int n_atoms, 
        DevicePointer3<float> pos, 
        DevicePointer3<float> vel, 
        const DevicePointer3<float> force, 
        const float* __restrict__ mass_inv
    ) {
        int idx = threadIdx.x + blockIdx.x * blockDim.x;
        if (idx >= n_atoms) return;

        float coeff = dt_half_conv;

        if constexpr (mode != StateMode::LJ) {
            coeff *= mass_inv[idx];
        }

        // 速度の更新
        const auto vx = vel.x[idx] + force.x[idx] * coeff;
        const auto vy = vel.y[idx] + force.y[idx] * coeff;
        const auto vz = vel.z[idx] + force.z[idx] * coeff;

        vel.x[idx] = vx;
        vel.y[idx] = vy;
        vel.z[idx] = vz;

        // 位置の更新
        pos.x[idx] += vx * dt;
        pos.y[idx] += vy * dt;
        pos.z[idx] += vz * dt;
    }

    template <StateMode mode>
    __global__ void velocity_verlet_update_velocity(
        const float dt_half_conv, 
        const int n_atoms, 
        md::DevicePointer3<float> vel, 
        const md::DevicePointer3<float> force, 
        const float* __restrict__ mass_inv
    ) {
        int idx = threadIdx.x + blockIdx.x * blockDim.x;
        if (idx >= n_atoms) return;

        float coeff = dt_half_conv;
        
        if constexpr (mode != StateMode::LJ) {
            coeff *= mass_inv[idx];
        }

        // 速度の更新
        vel.x[idx] += force.x[idx] * coeff;
        vel.y[idx] += force.y[idx] * coeff;
        vel.z[idx] += force.z[idx] * coeff;
    }

    __global__ void velocity_verlet_update_position(
        const float dt, 
        const int n_atoms, 
        md::DevicePointer3<float> pos, 
        const md::DevicePointer3<float> vel
    ) {
        int idx = threadIdx.x + blockIdx.x * blockDim.x;
        if (idx >= n_atoms) return;

        // 位置の更新
        pos.x[idx] += vel.x[idx] * dt;
        pos.y[idx] += vel.y[idx] * dt;
        pos.z[idx] += vel.z[idx] * dt;
    }

    INSTANTIATE_KERNEL(velocity_verlet_stepone_kernel<md::StateMode::LJ>)
    INSTANTIATE_KERNEL(velocity_verlet_stepone_kernel<md::StateMode::NORMAL>)
    INSTANTIATE_KERNEL(velocity_verlet_update_velocity<md::StateMode::LJ>)
    INSTANTIATE_KERNEL(velocity_verlet_update_velocity<md::StateMode::NORMAL>)
}