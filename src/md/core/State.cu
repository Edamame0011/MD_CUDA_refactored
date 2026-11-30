#include <md/core/State.hpp>

#include <md/core/constant.h>

#include <thrust/transform.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>

using DeviceVec3 = md::DevicePointer3<float>;
using DeviceInt3 = md::DevicePointer3<int>;

namespace {
    template <md::StateMode mode, bool use_graph>
    __global__ void reorder_kernel(
        const bool* __restrict__ flag, 
        const int* __restrict__ perm, 
        const DeviceVec3 pos, 
        const DeviceVec3 vel, 
        const DeviceInt3 image, 
        const float* __restrict__ mass, 
        const float* __restrict__ mass_inv, 
        const int* __restrict__ species, 
        const int* __restrict__ particle_id, 
        const int* __restrict__ atomic_number, 
        DeviceVec3 pos_buffer, 
        DeviceVec3 vel_buffer, 
        DeviceInt3 image_buffer, 
        float* __restrict__ mass_buffer, 
        float* __restrict__ mass_inv_buffer, 
        int* __restrict__ species_buffer, 
        int* __restrict__ particle_id_buffer, 
        int* __restrict__ atomic_number_buffer, 
        const int num_atoms
    ) {
        if constexpr (use_graph) {
            if (!*flag) return;
        }

        int idx = threadIdx.x + blockDim.x * blockIdx.x;
        if (idx >= num_atoms) return;

        auto old_idx = perm[idx];

        pos_buffer.x[idx] = pos.x[old_idx];
        pos_buffer.y[idx] = pos.y[old_idx];
        pos_buffer.z[idx] = pos.z[old_idx];
        vel_buffer.x[idx] = vel.x[old_idx];
        vel_buffer.y[idx] = vel.y[old_idx];
        vel_buffer.z[idx] = vel.z[old_idx];
        image_buffer.x[idx] = image.x[old_idx];
        image_buffer.y[idx] = image.y[old_idx];
        image_buffer.z[idx] = image.z[old_idx];
        species_buffer[idx] = species[old_idx];
        particle_id_buffer[idx] = particle_id[old_idx];

        if constexpr (mode == md::StateMode::NORMAL) {
            mass_buffer[idx] = mass[old_idx];
            mass_inv_buffer[idx] = mass_inv[old_idx];
            atomic_number_buffer[idx] = atomic_number[old_idx];
        }
    }

    template <md::StateMode mode>
    __global__ void overwrite_kernel(
        const bool* flag, 
        DeviceVec3 pos, 
        DeviceVec3 vel, 
        DeviceInt3 image,
        float* __restrict__ mass, 
        float* __restrict__ mass_inv, 
        int* __restrict__ species, 
        int* __restrict__ particle_id, 
        int* __restrict__ atomic_number, 
        const DeviceVec3 pos_buffer, 
        const DeviceVec3 vel_buffer, 
        const DeviceInt3 image_buffer,
        const float* __restrict__ mass_buffer, 
        const float* __restrict__ mass_inv_buffer, 
        const int* __restrict__ species_buffer, 
        const int* __restrict__ particle_id_buffer, 
        const int* __restrict__ atomic_number_buffer, 
        const int num_atoms
    ) {
        if (!*flag) return;

        int idx = threadIdx.x + blockDim.x * blockIdx.x;
        if (idx >= num_atoms) return;

        pos.x[idx] = pos_buffer.x[idx];
        pos.y[idx] = pos_buffer.y[idx];
        pos.z[idx] = pos_buffer.z[idx];
        vel.x[idx] = vel_buffer.x[idx];
        vel.y[idx] = vel_buffer.y[idx];
        vel.z[idx] = vel_buffer.z[idx];
        image.x[idx] = image_buffer.x[idx];
        image.y[idx] = image_buffer.y[idx];
        image.z[idx] = image_buffer.z[idx];
        species[idx] = species_buffer[idx];
        particle_id[idx] = particle_id_buffer[idx];

        if constexpr (mode == md::StateMode::NORMAL) {
            mass[idx] = mass_buffer[idx];
            mass_inv[idx] = mass_inv_buffer[idx];
            atomic_number[idx] = atomic_number_buffer[idx];
        }
    }

    void malloc_particle(md::ParticleStorage& p, int n_atoms) {
        p.pos.malloc(n_atoms);
        p.vel.malloc(n_atoms);
        p.force.malloc(n_atoms);
        p.image.malloc(n_atoms);

        CUDA_CHECK(cudaMalloc(&p.species, n_atoms * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&p.particle_id, n_atoms * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&p.mass, n_atoms * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&p.mass_inv, n_atoms * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&p.atomic_number, n_atoms * sizeof(int)));
    }

    void free_particle(md::ParticleStorage& p) {
        p.pos.free();
        p.vel.free();
        p.force.free();
        p.image.free();

        CUDA_CHECK(cudaFree(p.species));
        CUDA_CHECK(cudaFree(p.particle_id));
        CUDA_CHECK(cudaFree(p.mass));
        CUDA_CHECK(cudaFree(p.mass_inv));
        CUDA_CHECK(cudaFree(p.atomic_number));
    }
}

namespace md {
    void State::init(
        const float *h_pos_x, const float *h_pos_y, const float *h_pos_z, 
        const float *h_vel_x, const float *h_vel_y, const float *h_vel_z, 
        const float *h_force_x, const float *h_force_y, const float *h_force_z, 
        const int *h_species
    ) {
        // データの転送
        particle_.pos.copy(h_pos_x, h_pos_y, h_pos_z, n_atoms_);
        particle_.vel.copy(h_vel_x, h_vel_y, h_vel_z, n_atoms_);
        particle_.force.copy(h_force_x, h_force_y, h_force_z, n_atoms_);

        CUDA_CHECK(cudaMemcpy(particle_.species, h_species, n_atoms_ * sizeof(int), cudaMemcpyHostToDevice));

        thrust::sequence(
            thrust::device, 
            particle_.particle_id, 
            particle_.particle_id + n_atoms_
        );

        CUDA_CHECK(cudaMemset(particle_.image.x, 0, n_atoms_ * sizeof(int)));
        CUDA_CHECK(cudaMemset(particle_.image.y, 0, n_atoms_ * sizeof(int)));
        CUDA_CHECK(cudaMemset(particle_.image.z, 0, n_atoms_ * sizeof(int)));

        thrust::fill(thrust::device, particle_.mass, particle_.mass + n_atoms_, 1.0f);
        thrust::fill(thrust::device, particle_.mass_inv, particle_.mass_inv + n_atoms_, 1.0f);
    }

    void State::init(
        const float *h_pos_x, const float *h_pos_y, const float *h_pos_z, 
        const float *h_vel_x, const float *h_vel_y, const float *h_vel_z, 
        const float *h_force_x, const float *h_force_y, const float *h_force_z, 
        const int *h_species, const float *h_mass, const int* h_atomic_number
    ) {
        this->init(
            h_pos_x, h_pos_y, h_pos_z, 
            h_vel_x, h_vel_y, h_vel_z, 
            h_force_x, h_force_y, h_force_z, 
            h_species
        );

        if (particle_.mass == nullptr) throw std::runtime_error("massが未確保です。");
        if (particle_.mass_inv == nullptr) throw std::runtime_error("mass_invが未確保です。");

        cudaMemcpy(particle_.mass, h_mass, n_atoms_ * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(particle_.atomic_number, h_atomic_number, n_atoms_ * sizeof(int), cudaMemcpyHostToDevice);
        // mass_inv = 1 / mass
        thrust::transform(
            thrust::device, 
            particle_.mass, 
            particle_.mass + n_atoms_, 
            particle_.mass_inv, 
            [] __device__ (float mass) {
                return 1.0f / mass;
            } 
        );
    }

    void State::copy_vel(const float *h_vel_x, const float *h_vel_y, const float *h_vel_z) {
        particle_.vel.copy(h_vel_x, h_vel_y, h_vel_z, n_atoms_);
    }

    void State::swap_buffer() {
        std::swap(particle_.pos, buffer_.pos);
        std::swap(particle_.vel, buffer_.vel);
        std::swap(particle_.species, buffer_.species);
        std::swap(particle_.particle_id, buffer_.particle_id);
        std::swap(particle_.image, buffer_.image);
    }

    template <StateMode mode>
    StateImpl<mode>::StateImpl(int n_atoms, int n_species)
     : State(n_atoms, n_species) {
        malloc_particle(particle_, n_atoms);
    }

    template <StateMode mode>
    StateImpl<mode>::~StateImpl() {
        free_particle(particle_);

        if (buffer_allocated_) {
            free_particle(buffer_);
        }

        if (virial_allocated_) {
            CUDA_CHECK(cudaFree(virial_.xx));
            CUDA_CHECK(cudaFree(virial_.yy));
            CUDA_CHECK(cudaFree(virial_.zz));
            CUDA_CHECK(cudaFree(virial_.xy));
            CUDA_CHECK(cudaFree(virial_.xz));
            CUDA_CHECK(cudaFree(virial_.yz));
        }
    }

    template <StateMode mode>
    void StateImpl<mode>::malloc_buffer() {
        if (!buffer_allocated_) {
            malloc_particle(buffer_, n_atoms_);
        }
        buffer_allocated_ = true;
    }

    template <StateMode mode>
    void StateImpl<mode>::malloc_virial() {
        if (!virial_allocated_) {
            CUDA_CHECK(cudaMalloc(&virial_.xx, n_atoms_ * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&virial_.yy, n_atoms_ * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&virial_.zz, n_atoms_ * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&virial_.xy, n_atoms_ * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&virial_.xz, n_atoms_ * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&virial_.yz, n_atoms_ * sizeof(float)));
        }
        virial_allocated_ = true;
    }

    template <StateMode mode>
    void StateImpl<mode>::swap_buffer() {
        State::swap_buffer();

        if constexpr (mode == StateMode::NORMAL) {
            std::swap(particle_.mass, buffer_.mass);
            std::swap(particle_.mass_inv, buffer_.mass_inv);
            std::swap(particle_.atomic_number, buffer_.atomic_number);
        }
    }

    template <StateMode mode>
    void StateImpl<mode>::reorder(const int* perm, cudaStream_t stream, const bool use_graph, const bool *flag) {
        if (use_graph) {
            reorder_impl<true>(perm, stream, flag);
        } else {
            reorder_impl<false>(perm, stream, flag);
        }
    }

    template <StateMode mode>
    void StateImpl<mode>::overwrite_buffer(bool *flag, cudaStream_t stream) {
        const int num_blocks = (n_atoms_ + NUM_THREADS - 1) / NUM_THREADS;

        overwrite_kernel<mode><<<num_blocks, NUM_THREADS, 0, stream>>>(
            flag, 
            particle_.pos, 
            particle_.vel, 
            particle_.image, 
            particle_.mass, 
            particle_.mass_inv, 
            particle_.species, 
            particle_.particle_id, 
            particle_.atomic_number, 
            buffer_.pos, 
            buffer_.vel, 
            buffer_.image, 
            buffer_.mass, 
            buffer_.mass_inv, 
            buffer_.species, 
            buffer_.particle_id, 
            buffer_.atomic_number, 
            n_atoms_
        );
    }

    template <StateMode mode>
    template <bool use_graph>
    void StateImpl<mode>::reorder_impl(const int* perm, cudaStream_t stream, const bool *flag) {
        const int num_blocks = (n_atoms_ + NUM_THREADS - 1) / NUM_THREADS;

        reorder_kernel<mode, use_graph><<<num_blocks, NUM_THREADS, 0, stream>>>(
            flag, 
            perm, 
            particle_.pos, 
            particle_.vel, 
            particle_.image, 
            particle_.mass, 
            particle_.mass_inv, 
            particle_.species, 
            particle_.particle_id, 
            particle_.atomic_number, 
            buffer_.pos, 
            buffer_.vel, 
            buffer_.image, 
            buffer_.mass, 
            buffer_.mass_inv, 
            buffer_.species, 
            buffer_.particle_id, 
            buffer_.atomic_number, 
            n_atoms_
        );
    }

    SimState::SimState() {
        CUDA_CHECK(cudaStreamCreate(&stream));
    }

    SimState::~SimState() {
        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    template class StateImpl<StateMode::LJ>;
    template class StateImpl<StateMode::NORMAL>;
}
