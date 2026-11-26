#pragma once

namespace md {
    extern float boltzmann_constant;
    extern float conversion_factor;

    constexpr int NUM_THREADS = 256;
    constexpr int WARP_SIZE = 32;
    constexpr int TILE_SIZE = 8;
}