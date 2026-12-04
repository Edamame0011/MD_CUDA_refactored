#include <md/integrators/StochasticCellRescalingTorotter.hpp>
#include <md/pressure_schedulers/PressureScheduler.hpp>
#include <md/core/State.hpp>
#include <md/core/device_constant.cuh>
#include <md/integrators/IntegrationKernels.cuh>

namespace {

}

namespace md::integrators {
    template <StateMode mode>
    void StochasticCellRescalingTorotter<mode>::integrateStepOne(State* state, SimState& simstate) {
        thermsotat_->stepOne(state, simstate);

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
            const float dtp = dt * Np_;
            const std::vector<float> h_lattice(3);
            CUDA_CHECK(cudaMemcpyAsync(h_lattice.get(), state->cell_.lattice, 3 * sizeof(float), cudaMemcpyDeviceToHost, simstate.stream));
            const float lambda = std::sqrtf(h_lattice[0] * h_lattice[1] * h_lattice[2])

            // 目標圧力の更新
            scheduler_->get_pressure(state, simstate);

            
        }
    }

    template <StateMode mode>
    void StochasticCellRescalingTorotter<mode>::integrateStepTwo(State* state, SimState& simstate) {

    }
}