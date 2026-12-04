#pragma once

#include <md/integrators/Integrator.hpp>

namespace md {
    class Thermostat;
    class PressureScheduler;

    namespace integrators {
        template <StateMode mode>
        class StochasticCellRescalingTorotter : public Integrator {
            public: 
                StochasticCellRescalingTorotter(int Np, float tau, Thermostat* thermostat, PressureScheduler* scheduler)
                 : Np_(Np), tau_(tau), thermostat_(thermostat), scheduler_(scheduler){}

                void integrateStepOne(State* state, SimState& simstate) override;
                void integrateStepTwo(State* state, SimState& simstate) override;

                StochasticCellRescalingTorotter(const StochasticCellRescalingTorotter&) = delete;
                StochasticCellRescalingTorotter& operator=(const StochasticCellRescalingTorotter&) = delete;
            private:
                Thermostat* thermostat_;
                PressureScheduler* scheduler_;

                int Np_ = 1;
                float tau_ = 1.0f;
        };
    }
}