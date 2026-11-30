#pragma once

#include <cuda_runtime.h>
#include <md/core/constant.h>

namespace md {
    struct ParticleStorage {
        DevicePointer3<float> pos, vel, force;
        DevicePointer3<int> image;
        int* species = nullptr;
        int* particle_id = nullptr;
        float* mass = nullptr;
        float* mass_inv = nullptr;
        int* atomic_number = nullptr;
    };

    struct VirialStorage {
        float* xx = nullptr;
        float* yy = nullptr;
        float* zz = nullptr;
        float* xy = nullptr;
        float* xz = nullptr;
        float* yz = nullptr;
    };

    enum class StateMode {
        LJ, 
        NORMAL
    };

    struct State {
        // 必須なメンバ
        ParticleStorage particle_;
        ParticleStorage buffer_;
        VirialStorage virial_;
        int n_atoms_, n_species_;

        State(int n_atoms, int n_species) : n_atoms_(n_atoms), n_species_(n_species) {}
        virtual ~State() = default;
        
        void init(
            const float *h_pos_x, const float *h_pos_y, const float *h_pos_z, 
            const float *h_vel_x, const float *h_vel_y, const float *h_vel_z, 
            const float *h_force_x, const float *h_force_y, const float *h_force_z, 
            const int *species
        );

        void init(
            const float *h_pos_x, const float *h_pos_y, const float *h_pos_z, 
            const float *h_vel_x, const float *h_vel_y, const float *h_vel_z, 
            const float *h_force_x, const float *h_force_y, const float *h_force_z, 
            const int *species, const float *h_mass, const int* atomic_number
        );

        void copy_vel(const float *h_vel_x, const float *h_vel_y, const float *h_vel_z);

        virtual void reorder(const int* perm, cudaStream_t stream, const bool use_graph, const bool *flag) = 0;
        virtual void overwrite_buffer(bool *flag, cudaStream_t stream) = 0;
        virtual void swap_buffer();

        virtual void malloc_virial() = 0;
        virtual void malloc_buffer() = 0;

        State(const State&) = delete;
        State& operator=(const State&) = delete;
    };

    template <StateMode mode>
    struct StateImpl : public State {
        StateImpl(int n_atoms, int n_species);
        ~StateImpl();
        void reorder(const int* perm, cudaStream_t stream, const bool use_graph, const bool *flag) override;
        void swap_buffer() override;
        void overwrite_buffer(bool *flag, cudaStream_t stream) override;

        void malloc_virial() override;
        void malloc_buffer() override;

        bool buffer_allocated_ = false;
        bool virial_allocated_ = false;
        
        private:
            template <bool use_graph>
            void reorder_impl(const int* perm, cudaStream_t stream, const bool *flag);
    };

    struct SimState {
        float dt = 0.0f;
        int current_steps = 0;
        cudaStream_t stream;

        SimState();
        ~SimState();

        SimState(const SimState&) = delete;
        SimState& operator=(const SimState&) = delete;
    };
}