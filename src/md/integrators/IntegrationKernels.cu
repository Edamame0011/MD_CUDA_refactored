#include <md/integrators/IntegrationKernels.cuh>

#include <md/core/State.hpp>

namespace md::integrators {
    template <StateMode mode>
    __global__ void velocity_verlet_stepone_kernel(
        const float dt, 
        const float dt_half_conv, 
        const int n_atoms, 
        DeviceVec3 pos, 
        DeviceVec3 vel, 
        const DeviceVec3 force, 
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
    __global__ void velocity_verlet_steptwo_kernel(
        const float dt_half_conv, 
        const int n_atoms, 
        DeviceVec3 vel, 
        const DeviceVec3 force, 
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

    template __global__ void velocity_verlet_stepone_kernel<md::StateMode::LJ>(const float, const float, const int, DeviceVec3, DeviceVec3, const DeviceVec3, const float*);
    template __global__ void velocity_verlet_stepone_kernel<md::StateMode::NORMAL>(const float, const float, const int, DeviceVec3, DeviceVec3, const DeviceVec3, const float*);
    template __global__ void velocity_verlet_steptwo_kernel<md::StateMode::LJ>(const float, const int, DeviceVec3, const DeviceVec3, const float*);
    template __global__ void velocity_verlet_steptwo_kernel<md::StateMode::NORMAL>(const float, const int, DeviceVec3, const DeviceVec3, const float*);
}