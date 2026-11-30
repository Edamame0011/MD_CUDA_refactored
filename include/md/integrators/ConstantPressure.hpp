#pragma once

#include <md/integrators/Integrator.hpp>

namespace md {
    class Thermostat;
    class Barostat;
    class Cell;

    namespace integrators {
        template <StateMode mode>
        class ConstantPressure : public Integrator {
            public: 
                ConstantPressure(Thermostat* thermostat, Barostat* barostat, Cell& cell) : thermostat_(thermostat), barostat_(barostat), cell_(cell) {}

                void integrateStepOne(State* state, SimState& simstate) override;
                void integrateStepTwo(State* state, SimState& simstate) override;

                ConstantPressure(const ConstantPressure&) = delete;
                ConstantPressure& operator=(const ConstantPressure&) = delete;
            private:
                Thermostat* thermostat_;
                Barostat* barostat_;
                Cell& cell_;
        };
    }
}