#include <md/observers/LinearEnergiesObserver.hpp>

#include <md/core/constant.h>
#include <md/core/State.hpp>
#include <md/observers/EnergiesPrinter.hpp>

#include <iomanip>

using namespace md::observers;

LinearEnergiesObserver::LinearEnergiesObserver(int interval, const std::string& output_path)
: output_interval(interval), printer(std::make_unique<EnergiesPrinter>(output_path)) {}

LinearEnergiesObserver::~LinearEnergiesObserver() = default;

void LinearEnergiesObserver::output(State* state, SimState& simstate) {
    if (simstate.current_steps == 0 || output_flag) {
        printer->print_energies(state, simstate);
    }
}

md::StepFlags LinearEnergiesObserver::getStepFlags(SimState& simstate) {
    StepFlags flags;
    output_flag = (simstate.current_steps + 1) % output_interval == 0;
    flags.calc_energy = output_flag;
    return flags;
}