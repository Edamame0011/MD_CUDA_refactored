#pragma once

#include <md/core/constant.h>

namespace md {
    class State;
    class SimState;

    class Interaction {
        public:
            virtual ~Interaction () = default;

            virtual void calc_force(State* state, SimState& simstate, StepFlags flags) = 0;
            virtual void calc_potential(State* state, SimState& simstate) = 0;

        protected:
            Interaction() = default;
    };
}