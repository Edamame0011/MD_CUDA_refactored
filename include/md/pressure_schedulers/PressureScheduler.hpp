#pragma once

namespace md {
    class State;
    class SimState;

    class PressureScheduler {
        public:
            virtual ~PressureScheduler() = default;

            virtual void get_pressure(State* state, SimState& simstate) = 0;

        protected:
            PressureScheduler() = default;
    };
}
