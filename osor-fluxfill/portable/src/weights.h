// GGUF weight index (tools/convert_gguf.py layout) and the streaming file reader.
#pragma once

#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common.h"

// A contiguous, 4096-aligned byte range of the GGUF data section: the head
// (prompt embedding, embedders, output head, VAE) or one DiT block.
struct Unit {
    std::string name;   // "head", "double.0" .. "double.18", "single.0" .. "single.37"
    size_t off = 0;     // relative to the GGUF data section
    size_t size = 0;    // bytes (multiple of 4096)
    std::unordered_map<std::string, ggml_tensor *> t;   // name without the unit prefix
    std::unordered_map<std::string, size_t> rel;        // tensor offset inside the unit

    ggml_tensor * get(const std::string & n) const;     // fails if missing
    ggml_tensor * find(const std::string & n) const;    // nullptr if missing
};

struct Model {
    std::wstring path;
    gguf_context * gguf = nullptr;
    ggml_context * meta = nullptr;   // tensor metadata only (no_alloc)
    size_t data_offset = 0;          // absolute file offset of the data section
    size_t file_size = 0;
    std::vector<Unit> units;         // units[0] = head, then double.*, then single.*

    int n_double = 19, n_single = 38, heads = 24, head_dim = 128;
    int axes[3] = {16, 56, 56};
    float lora_scaling = 1.0f;
    int vae_levels = 4, vae_layers = 2, vae_groups = 32, latent_channels = 16;
    float vae_scale = 0.3611f, vae_shift = 0.1159f;

    void open(const std::wstring & file);
    size_t max_block_size() const;
};

// Bind every tensor of a unit to `base` (the unit's first byte) inside `buf`.
void bind_unit(const Unit & u, ggml_backend_buffer_t buf, uint8_t * base);

// Reads units in order with several threads (unbuffered, 16 MiB requests by default)
// into a bounded host ring that the consumer recycles unit by unit (release() in order).
class RingReader {
  public:
    RingReader(const Model & m, uint8_t * ring, size_t ring_size, int threads, size_t chunk, bool unbuffered);
    ~RingReader();
    void start();
    uint8_t * get(int unit);    // blocks until the unit is fully read; returns its address in the ring
    void release(int unit);     // units must be released in order
    void stop();
    double consumer_wait_s = 0;  // time get() spent waiting
    double reader_wait_s = 0;    // time readers waited for ring space
    double first_byte_s = -1, last_byte_s = -1;

  private:
    bool try_alloc(size_t size, size_t & pos);
    void worker();

    const Model & m_;
    uint8_t * ring_;
    size_t ring_size_;
    int n_threads_;
    size_t chunk_;
    bool unbuffered_;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_ready_, cv_space_;
    struct UState { uint8_t * place = nullptr; size_t done = 0; bool ready = false; };
    std::vector<UState> us_;
    std::deque<std::pair<size_t, size_t>> live_;   // ring allocations [start, end) in unit order
    int next_alloc_ = 0, cur_ = -1, released_ = 0;
    size_t cur_next_ = 0;
    bool stop_ = false;
    std::string error_;
};
