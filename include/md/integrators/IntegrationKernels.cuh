#pragma once

#include <curand_kernel.h>
#include <thrust/device_vector.h>
#include <md/integrators/Integrator.hpp>
#include <md/core/constant.h>

namespace md {
    namespace integrators {
        template <StateMode mode>
        __global__ void velocity_verlet_stepone_kernel(
            const float dt, 
            const float dt_half_conv, 
            const int n_atoms, 
            md::DevicePointer3<float> pos, 
            md::DevicePointer3<float> vel, 
            const md::DevicePointer3<float> force, 
            const float* __restrict__ mass_inv
        );

        template <StateMode mode>
        __global__ void velocity_verlet_update_velocity(
            const float dt_half_conv, 
            const int n_atoms, 
            md::DevicePointer3<float> vel, 
            const md::DevicePointer3<float> force, 
            const float* __restrict__ mass_inv
        );

        __global__ void velocity_verlet_update_position(
            const float dt, 
            const int n_atoms, 
            md::DevicePointer3<float> pos, 
            const md::DevicePointer3<float> vel
        );
    }
}