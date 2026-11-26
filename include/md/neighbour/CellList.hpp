#pragma once

#include <array>
#include <thrust/device_vector.h>
#include <md/neighbour/NeighbourUtils.cuh>

namespace md {
    class State;
    class SimState;
    class Cell;

    class CellList {
        public:
            virtual ~CellList();
            virtual void generate(State* state, SimState& simstate, Cell& cell, bool* flag) = 0;
            virtual void sort(State* state, SimState& simstate, bool* flag) = 0;

            int* get_cell_id() { return thrust::raw_pointer_cast(sorted_cell_id_.data()); }
            int* get_perm() { return thrust::raw_pointer_cast(sorted_perm_.data()); }
            int* get_cell_start_idx() { return thrust::raw_pointer_cast(cell_start_idx_.data()); }
            int get_num_cells() const { return num_cells_; }
            std::array<int, 3> get_M() const { return M_; }

            CellList(const CellList&) = delete;
            CellList& operator=(const CellList&) = delete;
        protected:
            CellList(std::array<int, 3> M, State* state, Cell& cell);

            std::array<int, 3> M_;               // セル分割数
            std::array<float, 3> cell_size_;     // セルサイズ
            int num_cells_;                      // セルの数

            thrust::device_vector<int> cell_id_, perm_, sorted_cell_id_, sorted_perm_, cell_start_idx_;

            // cub用のバッファとそのサイズ
            void* d_temp_storage = nullptr;
            size_t temp_storage_bytes = 0;
    };

    namespace neighbour {
        template <bool use_graph>
        class CellListImpl : public CellList {
            public:
                CellListImpl(std::array<int, 3> M, State* state, Cell& cell);
                void generate(State* state, SimState& simstate, Cell& cell, bool* flag) override;
                void sort(State* state, SimState& simstate, bool* flag) override;
        };
    }
}