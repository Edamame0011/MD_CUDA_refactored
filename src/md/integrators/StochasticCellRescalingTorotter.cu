#include <md/integrators/StochasticCellRescalingTrotter.hpp>
#include <md/pressure_schedulers/PressureScheduler.hpp>
#include <md/core/State.hpp>
#include <md/core/device_constant.cuh>
#include <md/integrators/IntegrationKernels.cuh>
#include <md/thermostats/Thermostat.hpp>

namespace {
    // ラムダを計算しスケールする
    __global__ void scale_cell_kernel(
        float* __restrict__ lattice, 
        float* __restrict__ lattice_inv, 
        float* __restrict__ scale, 
        const float* __restrict__ current_pressure, 
        const float dtp, 
        const float beta_over_two_tau, 
        const float boltzmann_constant, 
        const float random
    ) {
        const float volume = lattice[0] * lattice[1] * lattice[2];
        const float lambda = sqrtf(volume);

        float kBT = boltzmann_constant * md::c_target_temperature;

        const float lambda_new = lambda - lambda * beta_over_two_tau * dtp
                    * (md::c_target_pressure - *current_pressure - kBT / (2 * lambda * lambda))
                    + sqrtf(boltzmann_constant * md::c_target_temperature * beta_over_two_tau * dtp) * random;

        float s = powf(lambda_new / lambda, 2.0f / 3.0f);
        *scale = s;

        for (int i = 0; i < 3; i ++) {
            lattice[i] *= s;
            lattice_inv[i] = 1.0f / lattice[i];
        }
    }

    __global__ void scale_and_update_position_kernel(
        const float* __restrict__ scale, 
        md::DevicePointer3<float> pos, 
        const md::DevicePointer3<float> vel, 
        const float dt, 
        const int n_atoms
    ) {
        int idx = threadIdx.x + blockIdx.x * blockDim.x;
        if (idx >= n_atoms) return;

        const float s = *scale;
        const float coeff = 0.5f * dt * (s + 1.0f);

        pos.x[idx] = s * pos.x[idx] + coeff * vel.x[idx];
        pos.y[idx] = s * pos.y[idx] + coeff * vel.y[idx];
        pos.z[idx] = s * pos.z[idx] + coeff * vel.z[idx];
    }
}

namespace md::integrators {
    template <StateMode mode>
    StochasticCellRescalingTrotter<mode>::StochasticCellRescalingTrotter(int Np, float tau, Thermostat* thermostat, PressureScheduler* scheduler, State* state) : Np_(Np), tau_(tau), thermostat_(thermostat), scheduler_(scheduler){
        CUDA_CHECK(cudaMalloc(&scale_, sizeof(float)));
    }

    template <StateMode mode>
    StochasticCellRescalingTrotter<mode>::~StochasticCellRescalingTrotter() {
        CUDA_CHECK(cudaFree(scale_));
    }

    template <StateMode mode>
    StepFlags StochasticCellRescalingTrotter<mode>::getStepFlags(SimState& simstate) const { 
        StepFlags flags;

        flags.rescale_cell = simstate.current_steps % Np_ == 0;
        flags.calc_virial = (simstate.current_steps + 1) % Np_ == 0;

        return flags;
    }

    template <StateMode mode>
    void StochasticCellRescalingTrotter<mode>::integrateStepOne(State* state, SimState& simstate, StepFlags flags) {
        thermostat_->stepOne(state, simstate);

        const auto n_atoms = state->n_atoms_;
        const auto dt = simstate.dt;
        const auto dt_half_conv = dt * 0.5f * conversion_factor;

        // 更新
        int num_blocks = (n_atoms + NUM_THREADS - 1) / NUM_THREADS;

        // 速度の半ステップ更新
        velocity_verlet_update_velocity<mode><<<num_blocks, NUM_THREADS, 0, simstate.stream>>>(
            dt_half_conv, 
            n_atoms, 
            state->particle_.vel, 
            state->particle_.force, 
            state->particle_.mass_inv
        );

        if (simstate.current_steps % Np_ == 0) {
            scheduler_->get_pressure(state, simstate);
            calculator_.calc_pressure(state, simstate);

            const float dtp = dt * Np_;

            scale_cell_kernel<<<1, 1, 0, simstate.stream>>>(
                state->cell_.lattice, 
                state->cell_.lattice_inv, 
                scale_, 
                calculator_.get_current_device_pressure(), 
                dtp, 
                beta_ / (2 * tau_), 
                boltzmann_constant, 
                rand_
            );

            scale_and_update_position_kernel<<<num_blocks, NUM_THREADS, 0, simstate.stream>>>(
                scale_, 
                state->particle_.pos, 
                state->particle_.vel, 
                simstate.dt, 
                state->n_atoms_
            );
        } else {
            velocity_verlet_update_position<<<num_blocks, NUM_THREADS, 0, simstate.stream>>>(
                dt, 
                n_atoms, 
                state->particle_.pos, 
                state->particle_.vel
            );
        }
    }

    template <StateMode mode>
    void StochasticCellRescalingTrotter<mode>::integrateStepTwo(State* state, SimState& simstate) {
        const auto dt_half_conv = simstate.dt * 0.5f * conversion_factor;
        const auto n_atoms = state->n_atoms_;

        // 更新
        int num_blocks = (n_atoms + NUM_THREADS - 1) / NUM_THREADS;

        velocity_verlet_update_velocity<mode><<<num_blocks, NUM_THREADS, 0, simstate.stream>>>(
            dt_half_conv, 
            n_atoms, 
            state->particle_.vel, 
            state->particle_.force, 
            state->particle_.mass_inv
        );

        // 熱浴の更新
        thermostat_->stepTwo(state, simstate);
    }

    template class StochasticCellRescalingTrotter<md::StateMode::LJ>;
    template class StochasticCellRescalingTrotter<md::StateMode::NORMAL>;
}