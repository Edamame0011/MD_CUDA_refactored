#pragma once

namespace md {
    class State;
    class SimState;
    class Cell;

    extern __constant__ float c_target_pressure;

    class Barostat {
        public:
            virtual ~Barostat() = default;

            virtual void stepOne(State* state, SimState& simstate, Cell& cell) = 0;
            virtual void stepTwo(State* state, SimState& simstate, Cell& cell) = 0;

            Barostat(const Barostat&) = delete;
            Barostat& operator=(const Barostat&) = delete;
        protected:
            Barostat() = default;
    };
}