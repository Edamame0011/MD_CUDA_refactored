#include <md/barostats/Barostat.cuh>

namespace md::barostats {
    class StochasticCellRescaling : public Barostat {
        public:
            StochasticCellRescaling();
            ~StochasticCellRescaling();
            void stepOne(State* state, SimState& simstate, Cell& cell) override;
            void stepTwo(State* state, SimState& simstate, Cell& cell) override;
    };
}