#pragma once

#include <thrust/device_vector.h>
#include <md/neighbour/NeighbourUtils.cuh>

namespace md {
    class CellList;

    class NeighbourList {
        public:
            virtual void generate(State* state, SimState& simstate, Cell& cell) = 0;
            virtual void check(State* state, SimState& simstate, Cell& cell) = 0;

            int* get_list() { return thrust::raw_pointer_cast(list_.data()); }
            int* get_count() { return thrust::raw_pointer_cast(count_.data()); }
            int get_max_neighbours() const { return this->max_neighbours_; }

            virtual ~NeighbourList();

        protected:
            bool* flag_;
            thrust::device_vector<int> list_, count_;
            thrust::device_vector<float> cutoff_margin_sq_;
            int max_neighbours_, num_species_;
            float margin_;
            DevicePointer3<float> nl_conf_;
            md::neighbour::Top2* top2_;

            void* d_temp_storage_ = nullptr;
            size_t temp_storage_bytes_ = 0;

            NeighbourList(int n_atoms, int n_species, int max_neighbours, float margin);
            void init_cutoff(const std::vector<float>& cutoff_);
    };

    namespace neighbour {
        template <bool use_cell_list>
        struct CellListHolder {};

        template <>
        struct CellListHolder<true> {
            CellList* cell_list_ = nullptr;
        };

        template <bool use_graph, bool use_cell_list>
        class NeighbourListImpl : public NeighbourList, private CellListHolder<use_cell_list> {
            public: 
                NeighbourListImpl(int n_atoms, int n_species, int max_neighbours, std::vector<float> cutoff, float margin);
                ~NeighbourListImpl();

                void generate(State* state, SimState& simstate, Cell& cell) override;
                void check(State* state, SimState& simstate, Cell& cell) override;

                void init_cell_list(CellList* cell_list) {
                    if constexpr (use_cell_list) this->cell_list_ = cell_list; 
                }
        };
    }
}