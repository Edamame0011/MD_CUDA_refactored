#include <md/integrators/ConstantVolume.hpp>

#include <md/core/constant.h>
#include <md/core/State.hpp>
#include <md/thermostats/Thermostat.hpp>

#include <md/integrators/IntegrationKernels.cuh>

namespace md::integrators { 
    template <StateMode mode>   
    void ConstantVolume<mode>::integrateStepOne(State* state, SimState& simstate, StepFlags flags) {
        // 熱浴の更新
        this->thermostat->stepOne(state, simstate);

        const auto n_atoms = state->n_atoms_;
        const auto dt = simstate.dt;
        const auto dt_half_conv = dt * 0.5f * conversion_factor;

        // 更新
        int num_blocks = (n_atoms + NUM_THREADS - 1) / NUM_THREADS;

        velocity_verlet_stepone_kernel<mode><<<num_blocks, NUM_THREADS, 0, simstate.stream>>>(
            dt, 
            dt_half_conv, 
            n_atoms, 
            state->particle_.pos, 
            state->particle_.vel, 
            state->particle_.force, 
            state->particle_.mass_inv
        );
    }

    template <StateMode mode>  
    void ConstantVolume<mode>::integrateStepTwo(State* state, SimState& simstate) {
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
        this->thermostat->stepTwo(state, simstate);
    }

    template class ConstantVolume<md::StateMode::LJ>;
    template class ConstantVolume<md::StateMode::NORMAL>;
}