#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>

extern "C" int reserve_lightning_philox(
    int device,
    std::uint64_t advance,
    std::uint64_t* seed,
    std::uint64_t* offset,
    std::uint64_t* intra,
    char* error,
    std::size_t error_size) noexcept {
  if (device < 0 || advance == 0 || advance % 4 != 0 || !seed || !offset ||
      !error || error_size == 0) {
    return -2;
  }
  try {
    const auto& generator = at::cuda::detail::getDefaultCUDAGenerator(device);
    auto* implementation = generator.get<at::CUDAGeneratorImpl>();
    std::lock_guard<std::mutex> lock(implementation->mutex_);
    // In replayable graphs the default generator owns two device words.
    // Capturing their current values would replay the same mask on every update.
    if (intra != nullptr) {
      const auto state = implementation->philox_cuda_state(advance);
      if (state.captured_) {
        *seed = reinterpret_cast<std::uintptr_t>(state.seed_.ptr);
        *offset = reinterpret_cast<std::uintptr_t>(state.offset_.ptr);
        *intra = state.offset_intragraph_;
        return 1;
      }
      *seed = state.seed_.val;
      *offset = state.offset_.val;
      *intra = 0;
      return 0;
    }
    const auto [initial_seed, word_offset] =
        implementation->philox_engine_inputs(advance);
    *seed = initial_seed;
    *offset = word_offset;
    return 0;
  } catch (const std::exception& exc) {
    std::snprintf(error, error_size, "%s", exc.what());
    return -1;
  }
}
