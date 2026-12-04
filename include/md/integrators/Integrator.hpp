#pragma once

#include <md/core/constant.h>

namespace md {
    class State;
    class SimState;
    enum class StateMode;

    class Integrator {
        public:
            virtual ~Integrator() = default;
    
            virtual void integrateStepOne(State* state, SimState& simstate, StepFlags flags) = 0;    // 1段目の更新
            virtual void integrateStepTwo(State* state, SimState& simstate) = 0;    // 2段目の更新

            virtual StepFlags getStepFlags(SimState& simstate) const {
                return {};
            }

        protected:
            Integrator() = default;
    };
}