#include <md/thermostats/KinEnergyCalculator.hpp>

#include <md/core/State.hpp>
#include <md/core/constant.h>

#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace {
    struct ParticleKineticEnergy {
        md::DevicePointer3<float> velocity;
        const float* mass;
        float inverse_conversion_factor;

        __device__ float operator()(int index) const {
            const float vx = velocity.x[index];
            const float vy = velocity.y[index];
            const float vz = velocity.z[index];
            const float particle_mass = mass[index];
            return 0.5f * particle_mass * (vx * vx + vy * vy + vz * vz) * inverse_conversion_factor;
        }
    };
}

namespace md::thermostats {
    KinEnergyCalculator::KinEnergyCalculator(const State* state)
        : capacity_(state->n_atoms_) {
        if (capacity_ <= 0) {
            throw std::invalid_argument("kinetic energy requires at least one atom");
        }
        if (!std::isfinite(conversion_factor) || conversion_factor <= 0.0f) {
            throw std::invalid_argument("conversion_factor must be finite and positive");
        }

        try {
            CUDA_CHECK(cudaMalloc(&d_kinetic_energy_, sizeof(*d_kinetic_energy_)));
            const ParticleKineticEnergy transform{
                state->particle_.vel,
                state->particle_.mass,
                1.0f / conversion_factor
            };
            const auto input = thrust::make_transform_iterator(
                thrust::counting_iterator<int>(0), transform);
            cub::DeviceReduce::Sum(nullptr, temp_storage_bytes_, input, d_kinetic_energy_, capacity_);
            CUDA_CHECK(cudaMalloc(&d_temp_storage_, temp_storage_bytes_));
        } catch (...) {
            CUDA_CHECK(cudaFree(d_temp_storage_));
            CUDA_CHECK(cudaFree(d_kinetic_energy_));
            throw;
        }
    }

    KinEnergyCalculator::~KinEnergyCalculator() {
        CUDA_CHECK(cudaFree(d_temp_storage_));
        CUDA_CHECK(cudaFree(d_kinetic_energy_));
    }

    void KinEnergyCalculator::calc_kinetic_energy(const State* state, SimState& simstate) {
        if (state->n_atoms_ != capacity_) {
            throw std::invalid_argument("State atom count differs from calculator capacity");
        }
        if (!std::isfinite(conversion_factor) || conversion_factor <= 0.0f) {
            throw std::invalid_argument("conversion_factor must be finite and positive");
        }

        const ParticleKineticEnergy transform{
            state->particle_.vel,
            state->particle_.mass,
            1.0f / conversion_factor
        };
        const auto input = thrust::make_transform_iterator(thrust::counting_iterator<int>(0), transform);

        cub::DeviceReduce::Sum(
            d_temp_storage_,
            temp_storage_bytes_,
            input,
            d_kinetic_energy_,
            state->n_atoms_,
            simstate.stream
        );

    }

    float KinEnergyCalculator::calc_kinetic_energy_host(
        const State* state, SimState& simstate) {
        calc_kinetic_energy(state, simstate);

        float result = 0.0f;
        cudaMemcpyAsync(
            &result,
            d_kinetic_energy_,
            sizeof(result),
            cudaMemcpyDeviceToHost,
            simstate.stream
        );
        cudaStreamSynchronize(simstate.stream);
        return result;
    }
}
