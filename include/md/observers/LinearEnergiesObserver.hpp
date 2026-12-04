#pragma once

#include <md/observers/Observer.hpp>
#include <memory>

namespace md{    
    class Interaction;
    
    namespace observers{
        class EnergiesPrinter;
    
        class LinearEnergiesObserver : public Observer {
            public:
                LinearEnergiesObserver(int interval, const std::string& output_path);
                ~LinearEnergiesObserver();
                void output(State* state, SimState& simstate) override;

                StepFlags getStepFlags(SimState& simstate) override;
            private:
                int output_interval;
                bool output_flag;
                std::unique_ptr<EnergiesPrinter> printer;
        };
    }
}