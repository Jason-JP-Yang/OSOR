// GGUF index and the multi-threaded streaming reader (see weights.h).
#include "weights.h"

#include <windows.h>

#include <algorithm>
#include <cstring>

static size_t pad4k(size_t n) { return (n + 4095) & ~(size_t) 4095; }

ggml_tensor * Unit::find(const std::string & n) const {
    auto it = t.find(n);
    return it == t.end() ? nullptr : it->second;
}

ggml_tensor * Unit::get(const std::string & n) const {
    ggml_tensor * r = find(n);
    OSOR_CHECK(r, "weight %s.%s missing from the model file", name.c_str(), n.c_str());
    return r;
}

void Model::open(const std::wstring & file) {
    path = file;
    gguf_init_params p = {/*no_alloc*/ true, /*ctx*/ &meta};
    gguf = gguf_init_from_file(to_utf8(file).c_str(), p);
    OSOR_CHECK(gguf, "cannot read model %s (run portable/tools/convert_gguf.py?)", to_utf8(file).c_str());
    data_offset = gguf_get_data_offset(gguf);
    OSOR_CHECK(gguf_get_alignment(gguf) % 4096 == 0, "model file must use 4096-byte alignment");
    WIN32_FILE_ATTRIBUTE_DATA fa;
    GetFileAttributesExW(file.c_str(), GetFileExInfoStandard, &fa);
    file_size = ((size_t) fa.nFileSizeHigh << 32) | fa.nFileSizeLow;

    auto u32 = [&](const char * k, int def) {
        const int64_t id = gguf_find_key(gguf, k);
        return id < 0 ? def : (int) gguf_get_val_u32(gguf, id);
    };
    auto f32 = [&](const char * k, float def) {
        const int64_t id = gguf_find_key(gguf, k);
        return id < 0 ? def : gguf_get_val_f32(gguf, id);
    };
    n_double = u32("osor.num_layers", 19);
    n_single = u32("osor.num_single_layers", 38);
    heads = u32("osor.num_attention_heads", 24);
    head_dim = u32("osor.attention_head_dim", 128);
    lora_scaling = f32("osor.lora_scaling", 1.0f);
    vae_layers = u32("osor.vae.layers_per_block", 2);
    vae_groups = u32("osor.vae.norm_num_groups", 32);
    latent_channels = u32("osor.vae.latent_channels", 16);
    vae_scale = f32("osor.vae.scaling_factor", 0.3611f);
    vae_shift = f32("osor.vae.shift_factor", 0.1159f);
    if (int64_t id = gguf_find_key(gguf, "osor.axes_dims_rope"); id >= 0) {
        const int32_t * a = (const int32_t *) gguf_get_arr_data(gguf, id);
        for (int i = 0; i < 3; i++) axes[i] = a[i];
    }
    if (int64_t id = gguf_find_key(gguf, "osor.vae.block_out_channels"); id >= 0) {
        vae_levels = (int) gguf_get_arr_n(gguf, id);
    }

    const int64_t n = gguf_get_n_tensors(gguf);
    for (int64_t i = 0; i < n; i++) {
        const std::string name = gguf_get_tensor_name(gguf, i);
        const size_t off = gguf_get_tensor_offset(gguf, i);
        const size_t sz = gguf_get_tensor_size(gguf, i);
        std::string uname = "head", sub = name;
        if (name.rfind("double.", 0) == 0 || name.rfind("single.", 0) == 0) {
            const size_t dot = name.find('.', 7);
            uname = name.substr(0, dot);
            sub = name.substr(dot + 1);
        }
        if (units.empty() || units.back().name != uname) {
            Unit u;
            u.name = uname;
            u.off = off;
            units.push_back(std::move(u));
        }
        Unit & u = units.back();
        u.t[sub] = ggml_get_tensor(meta, name.c_str());
        u.rel[sub] = off - u.off;
        u.size = pad4k(off + sz) - u.off;
    }
    OSOR_CHECK((int) units.size() == 1 + n_double + n_single && units[0].name == "head",
               "unexpected unit layout in %s", to_utf8(file).c_str());
}

size_t Model::max_block_size() const {
    size_t m = 0;
    for (size_t i = 1; i < units.size(); i++) m = std::max(m, units[i].size);
    return m;
}

void bind_unit(const Unit & u, ggml_backend_buffer_t buf, uint8_t * base) {
    for (auto & kv : u.t) {
        ggml_tensor * t = kv.second;
        const ggml_status st = ggml_backend_tensor_alloc(buf, t, base + u.rel.at(kv.first));
        OSOR_CHECK(st == GGML_STATUS_SUCCESS, "cannot place %s.%s", u.name.c_str(), kv.first.c_str());
    }
}

// ---------------------------------------------------------------------------------------

RingReader::RingReader(const Model & m, uint8_t * ring, size_t ring_size, int threads, size_t chunk, bool unbuffered)
    : m_(m), ring_(ring), ring_size_(ring_size), n_threads_(threads), chunk_(chunk), unbuffered_(unbuffered),
      us_(m.units.size()) {
    for (auto & u : m.units) OSOR_CHECK(u.size <= ring_size, "host ring (%zu MiB) smaller than unit %s (%zu MiB)",
                                          ring_size >> 20, u.name.c_str(), u.size >> 20);
}

RingReader::~RingReader() { stop(); }

void RingReader::start() {
    for (int i = 0; i < n_threads_; i++) threads_.emplace_back([this] { worker(); });
}

void RingReader::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_space_.notify_all();
    cv_ready_.notify_all();
    for (auto & t : threads_) t.join();
    threads_.clear();
}

bool RingReader::try_alloc(size_t size, size_t & pos) {
    if (live_.empty()) {
        pos = 0;
        return true;
    }
    const size_t head = live_.back().second, tail = live_.front().first;
    if (live_.back().first >= live_.front().first) {  // not wrapped: free = [head, end) + [0, tail)
        if (head + size <= ring_size_) { pos = head; return true; }
        if (size <= tail) { pos = 0; return true; }
        return false;
    }
    if (head + size <= tail) { pos = head; return true; }  // wrapped: free = [head, tail)
    return false;
}

void RingReader::worker() {
    const DWORD flags = FILE_FLAG_SEQUENTIAL_SCAN | (unbuffered_ ? FILE_FLAG_NO_BUFFERING : 0);
    HANDLE h = CreateFileW(m_.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        std::lock_guard<std::mutex> lk(mu_);
        error_ = "cannot open model file for reading";
        cv_ready_.notify_all();
        return;
    }
    for (;;) {
        int unit;
        size_t off, len;
        {
            std::unique_lock<std::mutex> lk(mu_);
            for (;;) {
                if (stop_) { CloseHandle(h); return; }
                if (cur_ >= 0 && cur_next_ < m_.units[cur_].size) {
                    unit = cur_;
                    off = cur_next_;
                    len = std::min(chunk_, m_.units[cur_].size - cur_next_);
                    cur_next_ += len;
                    break;
                }
                if (next_alloc_ == (int) m_.units.size()) { CloseHandle(h); return; }
                size_t pos;
                if (!try_alloc(m_.units[next_alloc_].size, pos)) {
                    const double t0 = now_s();
                    cv_space_.wait(lk);
                    reader_wait_s += now_s() - t0;
                    continue;
                }
                live_.emplace_back(pos, pos + m_.units[next_alloc_].size);
                us_[next_alloc_].place = ring_ + pos;
                cur_ = next_alloc_++;
                cur_next_ = 0;
            }
        }
        if (first_byte_s < 0) first_byte_s = now_s();
        uint8_t * dst = us_[unit].place + off;
        size_t got_total = 0;
        while (got_total < len) {
            const uint64_t fo = m_.data_offset + m_.units[unit].off + off + got_total;
            OVERLAPPED ov = {};
            ov.Offset = (DWORD) fo;
            ov.OffsetHigh = (DWORD) (fo >> 32);
            DWORD got = 0;
            const DWORD want = (DWORD) std::min<size_t>(len - got_total, (size_t) 1 << 30);
            if (!ReadFile(h, dst + got_total, want, &got, &ov) || got == 0) {
                std::lock_guard<std::mutex> lk(mu_);
                error_ = "read error in model file (error " + std::to_string(GetLastError()) + ")";
                cv_ready_.notify_all();
                CloseHandle(h);
                return;
            }
            got_total += got;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            us_[unit].done += len;
            if (us_[unit].done == m_.units[unit].size) {
                us_[unit].ready = true;
                last_byte_s = now_s();
                cv_ready_.notify_all();
            }
        }
    }
}

uint8_t * RingReader::get(int unit) {
    std::unique_lock<std::mutex> lk(mu_);
    const double t0 = now_s();
    cv_ready_.wait(lk, [&] { return us_[unit].ready || !error_.empty(); });
    consumer_wait_s += now_s() - t0;
    OSOR_CHECK(error_.empty(), "%s", error_.c_str());
    return us_[unit].place;
}

void RingReader::release(int unit) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        OSOR_CHECK(unit == released_ && !live_.empty(), "units must be released in order");
        live_.pop_front();
        released_++;
    }
    cv_space_.notify_all();
}
