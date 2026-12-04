#pragma once

#include <md/observers/Observer.hpp>
#include <memory>
#include <string>

namespace md{
    class Interaction;
    
    namespace observers {
        class EnergiesPrinter;

        class LogEnergiesObserver : public Observer {
            public:
                LogEnergiesObserver(float _interval, int _counter, const std::string& output_path);
                ~LogEnergiesObserver();
                void output(State* state, SimState& simstate) override;

                StepFlags getStepFlags(SimState& simstate) override;

            private:
                float log_interval;
                int counter;
                float checker;
                bool output_flag;
                std::unique_ptr<EnergiesPrinter> printer;
        };
    }
}