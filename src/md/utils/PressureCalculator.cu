#include <md/utils/PressureCalculator.hpp>

#include <md/core/State.hpp>
#include <md/core/constant.h>
#include <md/core/device_constant.cuh>

namespace {
    __global__ void calc_pressure_kernel(
        const float* __restrict__ virial, 
        const float* __restrict__ lattice_inv, 
        const float boltzmann_constant, 
        const int n_atoms, 
        float* __restrict__ pressure
    ) {
        const float volume_inv = lattice_inv[0] * lattice_inv[1] * lattice_inv[2];
        float p = n_atoms * boltzmann_constant * md::c_target_temperature;
        *pressure = (p + *virial) * volume_inv;
    }
}

namespace md::utils {
    PressureCalculator::PressureCalculator() {
        CUDA_CHECK(cudaMalloc(&pressure_, sizeof(float)));
    }
    PressureCalculator::~PressureCalculator() {
        CUDA_CHECK(cudaFree(pressure_));
    }
    void PressureCalculator::calc_pressure(State* state, SimState& simstate) {
        calc_pressure_kernel<<<1, 1, 0, simstate.stream>>>(
            state->virial_, 
            state->cell_.lattice_inv, 
            boltzmann_constant, 
            state->n_atoms_, 
            this->pressure_
        );
    }
}