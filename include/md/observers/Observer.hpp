#pragma once

#include <md/core/constant.h>

namespace md{
    class State;
    class SimState;

    class Observer {
        public:
            virtual ~Observer () = default;

            virtual void output(State* state, SimState& simstate) = 0;

            virtual StepFlags getStepFlags(SimState& simstate) {
                return {};
            }

        protected:
            Observer() = default;
    };
}