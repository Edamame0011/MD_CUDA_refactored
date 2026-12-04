#pragma once

#include <md/integrators/Integrator.hpp>
#include <md/utils/PressureCalculator.hpp>

namespace md {
    class Thermostat;
    class PressureScheduler;

    namespace integrators {
        template <StateMode mode>
        class StochasticCellRescalingTrotter : public Integrator {
            public: 
                StochasticCellRescalingTrotter(int Np, float tau, Thermostat* thermostat, PressureScheduler* scheduler, State* state);
                ~StochasticCellRescalingTrotter();

                void integrateStepOne(State* state, SimState& simstate, StepFlags flags) override;
                void integrateStepTwo(State* state, SimState& simstate) override;

                StepFlags getStepFlags(SimState& simstate) const override;

                StochasticCellRescalingTrotter(const StochasticCellRescalingTrotter&) = delete;
                StochasticCellRescalingTrotter& operator=(const StochasticCellRescalingTrotter&) = delete;

            private:
                Thermostat* thermostat_;
                PressureScheduler* scheduler_;
                utils::PressureCalculator calculator_;

                int Np_ = 1;
                float tau_ = 1.0f;
                float beta_ = 1.0f;
                float rand_ = 0.0f;

                float* scale_ = nullptr;
        };
    }
}