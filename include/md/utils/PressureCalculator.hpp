#pragma once

namespace md {
    class State;
    class SimState;

    namespace utils {
        class PressureCalculator {
            public:
                PressureCalculator();
                ~PressureCalculator();
                void calc_pressure(State* state, SimState& simstate);
                float* get_current_device_pressure() const { return pressure_; }

            private:
                float* pressure_;
        };
    }
}