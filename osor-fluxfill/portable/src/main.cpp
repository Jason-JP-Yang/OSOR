// osor.exe - portable OSOR-FLUX Phase II object removal (one image + mask -> result + alpha).
//
// Runs on any Windows x64 machine: a Vulkan GPU (NVIDIA / AMD / Intel) if one is present,
// otherwise the CPU (the best ggml CPU variant for the processor is picked at start-up).
// Same pipeline as fast/osor_fast.py: PIL-compatible preprocessing, VAE encode, one FLUX
// Fill forward pass at t = 400 with the OSOR Phase II head, latent-space composite with the
// predicted alpha, VAE decode, resize back. Weights: tools/convert_gguf.py output.
//
// Weights are streamed: several threads read the GGUF file with unbuffered I/O into a
// bounded host ring; on a GPU an uploader thread copies each DiT block into a small ring
// of device slots while the previous block computes, so neither RAM nor VRAM has to hold
// the 12 GB model.
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>

#include "common.h"
#include "flux.h"
#include "image_io.h"
#include "vae.h"
#include "weights.h"

namespace {

struct Args {
    std::wstring input, mask, output = L"outputs\\portable", model, noise_file, dump_dir;
    std::string device = "auto", cpu_matmul = "f16";
    int t = 400, max_length = 1024, slots = 0, io_threads = 6, threads = 0;
    float g = 30.0f;
    uint64_t seed = 42;
    double host_ring_gb = 3.0, reserve_gb = 0.5;
    bool paste_back = false, save_alpha = false, buffered_io = false, list_devices = false, no_fa = false,
         dump_blocks = false, profile = false;
};

void usage() {
    printf(
        "osor.exe -i IMAGE -m MASK [-o OUTDIR] [options]\n"
        "  --model FILE        weights (.gguf from portable/tools/convert_gguf.py)\n"
        "  --device NAME       auto (default: best GPU, else CPU) | cpu | Vulkan0 | Vulkan1 | <index>\n"
        "  --list-devices      print the devices ggml found and exit\n"
        "  --threads N         CPU threads (default: physical cores)\n"
        "  -t N  -g G  --seed S  --max_length N  --paste_back  --save_alpha\n"
        "  --slots K           GPU weight slots (default: up to 4 that fit in free VRAM)\n"
        "  --host_ring_gb X    host RAM the weights stream through (default 3.0)\n"
        "  --io_threads N      parallel file readers (default 6)   --buffered_io\n"
        "  --cpu_matmul f16|f8 CPU: widen fp8 weights to fp16 for tiled GEMM (default) or use fp8 dot products\n"
        "  --no_fa             disable flash attention\n"
        "  --noise FILE        debug: fp32 VAE-sample noise then DiT noise (tools/ref_dump.py)\n"
        "  --dump DIR          debug: write intermediate tensors   --dump_blocks   --profile\n");
}

Args parse(int argc, wchar_t ** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::wstring k = argv[i];
        auto next = [&]() -> std::wstring {
            if (i + 1 >= argc) fail("missing value after %s", to_utf8(k).c_str());
            return argv[++i];
        };
        if (k == L"-i" || k == L"--input") a.input = next();
        else if (k == L"-m" || k == L"--mask") a.mask = next();
        else if (k == L"-o" || k == L"--output") a.output = next();
        else if (k == L"--model") a.model = next();
        else if (k == L"--device") a.device = to_utf8(next());
        else if (k == L"--list-devices") a.list_devices = true;
        else if (k == L"--threads") a.threads = std::stoi(next());
        else if (k == L"-t" || k == L"--t") a.t = std::stoi(next());
        else if (k == L"-g" || k == L"--g") a.g = std::stof(next());
        else if (k == L"--seed") a.seed = std::stoull(next());
        else if (k == L"--max_length") a.max_length = std::stoi(next());
        else if (k == L"--paste_back") a.paste_back = true;
        else if (k == L"--save_alpha") a.save_alpha = true;
        else if (k == L"--slots") a.slots = std::stoi(next());
        else if (k == L"--host_ring_gb") a.host_ring_gb = std::stod(next());
        else if (k == L"--reserve_gb") a.reserve_gb = std::stod(next());
        else if (k == L"--io_threads") a.io_threads = std::stoi(next());
        else if (k == L"--buffered_io") a.buffered_io = true;
        else if (k == L"--cpu_matmul") a.cpu_matmul = to_utf8(next());
        else if (k == L"--no_fa") a.no_fa = true;
        else if (k == L"--noise") a.noise_file = next();
        else if (k == L"--dump") a.dump_dir = next();
        else if (k == L"--dump_blocks") a.dump_blocks = true;
        else if (k == L"--profile") a.profile = true;
        else if (k == L"-h" || k == L"--help") { usage(); ExitProcess(0); }
        else fail("unknown option %s (see --help)", to_utf8(k).c_str());
    }
    return a;
}

std::wstring exe_dir() {
    wchar_t buf[MAX_PATH];
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    std::wstring p = buf;
    return p.substr(0, p.find_last_of(L"\\/"));
}

bool file_exists(const std::wstring & p) { return GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES; }

int physical_cores() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) {
        return (int) std::max(1u, std::thread::hardware_concurrency());
    }
    int n = 0;
    for (DWORD off = 0; off < len;) {
        auto * p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (buf.data() + off);
        n++;
        off += p->Size;
    }
    return std::max(1, n);
}

float bf16r(float x) {  // round to bfloat16 (nearest even), as torch .to(bfloat16)
    uint32_t u;
    memcpy(&u, &x, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    u &= 0xFFFF0000u;
    memcpy(&x, &u, 4);
    return x;
}

// diffusers get_timestep_embedding(t, 256, flip_sin_to_cos=True, downscale_freq_shift=0), fp32 math,
// then rounded to bf16 as the model input (te.to(pooled.dtype))
std::vector<float> timestep_proj(float t) {
    const int half = 128;
    std::vector<float> out(2 * half);
    const float c = (float) -std::log(10000.0);
    for (int j = 0; j < half; j++) {
        const float e = std::exp(c * (float) j / (float) half);
        const float arg = t * e;
        out[j] = bf16r(std::cos(arg));
        out[half + j] = bf16r(std::sin(arg));
    }
    return out;
}

// torch.randn with a CPU generator (torch.manual_seed): mt19937, 24-bit uniforms,
// Box-Muller in blocks of 16 (aten normal_fill). Deterministic on every machine.
struct TorchCpuRandn {
    std::mt19937 gen;
    explicit TorchCpuRandn(uint64_t seed) : gen((uint32_t) seed) {}
    float uniform() { return (float) ((double) (gen() & ((1u << 24) - 1)) * (1.0 / 16777216.0)); }
    static void fill16(float * d) {
        for (int j = 0; j < 8; j++) {
            const float u1 = 1 - d[j], u2 = d[j + 8];
            const float r = std::sqrt(-2 * std::log(u1));
            const float th = (float) (2.0f * 3.14159265358979323846 * u2);
            d[j] = r * std::cos(th);
            d[j + 8] = r * std::sin(th);
        }
    }
    void fill(float * d, size_t n) {
        for (size_t i = 0; i < n; i++) d[i] = uniform();
        for (size_t i = 0; i + 16 <= n; i += 16) fill16(d + i);
        if (n % 16) {
            float * e = d + n - 16;
            for (int j = 0; j < 16; j++) e[j] = uniform();
            fill16(e);
        }
    }
};

struct Graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    explicit Graph(size_t n = 4096) {
        ggml_init_params p = {ggml_tensor_overhead() * n + ggml_graph_overhead_custom(n, false), nullptr, true};
        ctx = ggml_init(p);
        gf = ggml_new_graph_custom(ctx, n, false);
    }
    ~Graph() { ggml_free(ctx); }
};

void check_ops(ggml_backend_t be, ggml_cgraph * gf, const char * what) {
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        ggml_tensor * n = ggml_graph_node(gf, i);
        if (!ggml_backend_supports_op(be, n)) {
            fail("%s: %s on %s [%lld,%lld,%lld,%lld] is not supported by %s", what, ggml_op_desc(n), ggml_type_name(n->type),
                 (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], (long long) n->ne[3], ggml_backend_name(be));
        }
    }
}

void compute(ggml_backend_t be, ggml_gallocr_t ga, ggml_cgraph * gf, const char * what, bool check) {
    OSOR_CHECK(ggml_gallocr_alloc_graph(ga, gf), "%s: out of device memory for activations", what);
    if (check) check_ops(be, gf, what);
}

void run(ggml_backend_t be, ggml_cgraph * gf, const char * what) {
    OSOR_CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "%s: compute failed", what);
}

bool fa_supported(ggml_backend_t be, int64_t D, int64_t H, int64_t L, ggml_type kv) {
    ggml_init_params p = {ggml_tensor_overhead() * 8, nullptr, true};
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, L, H);
    ggml_tensor * k = ggml_new_tensor_3d(ctx, kv, D, L, H);
    ggml_tensor * v = ggml_new_tensor_3d(ctx, kv, D, L, H);
    ggml_tensor * o = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f, 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    const bool ok = ggml_backend_supports_op(be, o);
    ggml_free(ctx);
    return ok;
}

// x [c, h, w] (latent layout) <-> packed [h/2 * w/2, c*4] (flux_lean.pack_latents / unpack_latents)
void pack(const float * x, int c, int h, int w, float * out, int stride, int off) {
    for (int i = 0; i < h / 2; i++)
        for (int j = 0; j < w / 2; j++) {
            float * o = out + (size_t) (i * (w / 2) + j) * stride + off;
            for (int ch = 0; ch < c; ch++)
                for (int dy = 0; dy < 2; dy++)
                    for (int dx = 0; dx < 2; dx++) o[ch * 4 + dy * 2 + dx] = x[((size_t) ch * h + 2 * i + dy) * w + 2 * j + dx];
        }
}
void unpack(const float * in, int stride, int off, int c, int h, int w, float * x) {
    for (int i = 0; i < h / 2; i++)
        for (int j = 0; j < w / 2; j++) {
            const float * p = in + (size_t) (i * (w / 2) + j) * stride + off;
            for (int ch = 0; ch < c; ch++)
                for (int dy = 0; dy < 2; dy++)
                    for (int dx = 0; dx < 2; dx++) x[((size_t) ch * h + 2 * i + dy) * w + 2 * j + dx] = p[ch * 4 + dy * 2 + dx];
        }
}

// F.interpolate(mode="bilinear", align_corners=False), fp32 as torch
std::vector<float> upsample_bilinear(const std::vector<float> & in, int ih, int iw, int oh, int ow) {
    std::vector<float> out((size_t) oh * ow);
    const float sh = (float) ih / oh, sw = (float) iw / ow;
    for (int y = 0; y < oh; y++) {
        float sy = sh * (y + 0.5f) - 0.5f;
        if (sy < 0) sy = 0;
        const int y0 = (int) sy, yp = y0 < ih - 1 ? 1 : 0;
        const float ly = sy - y0, hy = 1.0f - ly;
        for (int x = 0; x < ow; x++) {
            float sx = sw * (x + 0.5f) - 0.5f;
            if (sx < 0) sx = 0;
            const int x0 = (int) sx, xp = x0 < iw - 1 ? 1 : 0;
            const float lx = sx - x0, hx = 1.0f - lx;
            const float * r0 = &in[(size_t) y0 * iw];
            const float * r1 = &in[(size_t) (y0 + yp) * iw];
            out[(size_t) y * ow + x] = hy * (hx * r0[x0] + lx * r0[x0 + xp]) + ly * (hx * r1[x0] + lx * r1[x0 + xp]);
        }
    }
    return out;
}

ggml_backend_dev_t pick_device(const std::string & want) {
    const size_t n = ggml_backend_dev_count();
    if (want != "auto") {
        if (want == "cpu" || want == "CPU") return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!want.empty() && std::all_of(want.begin(), want.end(), ::isdigit)) {
            const size_t i = std::stoul(want);
            OSOR_CHECK(i < n, "device index %zu out of range", i);
            return ggml_backend_dev_get(i);
        }
        ggml_backend_dev_t d = ggml_backend_dev_by_name(want.c_str());
        OSOR_CHECK(d, "device %s not found (see --list-devices)", want.c_str());
        return d;
    }
    ggml_backend_dev_t best = nullptr;
    size_t best_mem = 0;
    for (int pass = 0; pass < 2 && !best; pass++) {
        const auto type = pass == 0 ? GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_IGPU;
        for (size_t i = 0; i < n; i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) != type) continue;
            size_t fr, tot;
            ggml_backend_dev_memory(d, &fr, &tot);
            if (!best || tot > best_mem) { best = d; best_mem = tot; }
        }
    }
    return best ? best : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
}

}  // namespace

int wmain(int argc, wchar_t ** argv) {
    Args a = parse(argc, argv);
    olog("osor.exe start");

    // ---- backends -----------------------------------------------------------------------
    ggml_backend_load_all_from_path(to_utf8(exe_dir()).c_str());
    if (a.list_devices) {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            size_t fr, tot;
            ggml_backend_dev_memory(d, &fr, &tot);
            static const char * types[] = {"CPU", "GPU", "IGPU", "ACCEL", "META"};
            printf("%zu: %-10s %-5s %s (%.1f / %.1f GiB free)\n", i, ggml_backend_dev_name(d),
                   types[std::min<int>(ggml_backend_dev_type(d), 4)], ggml_backend_dev_description(d), fr / 1073741824.0,
                   tot / 1073741824.0);
        }
        return 0;
    }
    if (a.input.empty() || a.mask.empty()) { usage(); return 2; }

    // ---- model index + start streaming the weights at once ------------------------------
    if (a.model.empty()) {
        a.model = exe_dir() + L"\\osor-flux-phase2-f8.gguf";
        if (!file_exists(a.model)) a.model = exe_dir() + L"\\..\\..\\..\\pretrained_weights\\osor-flux-phase2-f8.gguf";
    }
    Model model;
    model.open(a.model);
    const size_t max_unit = std::max(model.units[0].size, model.max_block_size());
    size_t ring_size = std::max((size_t) (a.host_ring_gb * 1073741824.0), 2 * max_unit);
    ring_size = (ring_size + 4095) & ~(size_t) 4095;
    uint8_t * ring = (uint8_t *) VirtualAlloc(nullptr, ring_size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    OSOR_CHECK(ring, "cannot allocate %.2f GiB host ring", ring_size / 1073741824.0);
    RingReader reader(model, ring, ring_size, a.io_threads, (size_t) 16 << 20, !a.buffered_io);
    reader.start();
    olog("reading weights: %.2f GiB, %zu units through a %.2f GiB host ring, %d threads%s",
         (model.file_size - model.data_offset) / 1073741824.0, model.units.size(), ring_size / 1073741824.0, a.io_threads,
         a.buffered_io ? " (buffered)" : "");

    ggml_backend_dev_t dev = pick_device(a.device);
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    OSOR_CHECK(be, "cannot initialise device %s", ggml_backend_dev_name(dev));
    const bool is_cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
    int n_threads = 0;
    if (is_cpu) {
        n_threads = a.threads > 0 ? a.threads : physical_cores();
        auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_backend_set_n_threads");
        if (set_threads) set_threads(be, n_threads);
    }
    size_t vfree = 0, vtotal = 0;
    ggml_backend_dev_memory(dev, &vfree, &vtotal);
    olog("device: %s (%s), %.2f of %.2f GiB free%s", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
         vfree / 1073741824.0, vtotal / 1073741824.0,
         is_cpu ? (", " + std::to_string(n_threads) + " threads").c_str() : "");

    // ---- inputs (PIL-compatible) --------------------------------------------------------
    Image8 image = load_rgb(a.input);
    Image8 mask = rgb_to_l(load_rgb(a.mask));
    int nw = image.w, nh = image.h;
    if (std::max(nw, nh) > a.max_length) {
        const double s = a.max_length / (double) std::max(nw, nh);
        nw = std::max(1, (int) (nw * s));
        nh = std::max(1, (int) (nh * s));
    }
    nw = std::max(16, nw / 16 * 16);
    nh = std::max(16, nh / 16 * 16);
    Image8 img_r = pil_resize(image, nw, nh, PIL_BICUBIC);
    Image8 mask_r = pil_resize(mask, nw, nh, PIL_NEAREST);
    const int H8 = nh / 8, W8 = nw / 8, ph = H8 / 2, pw = W8 / 2, L_img = ph * pw, LC = model.latent_channels;
    olog("inputs loaded: %dx%d -> %dx%d (%d image tokens)", image.w, image.h, nw, nh, L_img);

    FluxOpts fo;
    fo.H = model.heads;
    fo.Dh = model.head_dim;
    fo.D = fo.H * fo.Dh;
    fo.lora_scaling = model.lora_scaling;
    fo.f8_via_f16 = is_cpu && a.cpu_matmul == "f16";
    const Unit & head = model.units[0];
    const int L_txt = (int) head.get("prompt.embeds")->ne[1];
    fo.use_fa = !a.no_fa && fa_supported(be, fo.Dh, fo.H, L_txt + L_img, GGML_TYPE_F16);
    // VAE mid-block attention (one 512-dim head): chunked softmax(QK^T)V is ~6x faster than the
    // backends' flash attention at this head size
    const bool vae_fa = getenv("OSOR_VAE_FA") && !a.no_fa && fa_supported(be, 512, 1, (int64_t) H8 * W8, GGML_TYPE_F32);

    // ---- head weights (embedders, output head, VAE, prompt) onto the device ----------------
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(be);
    ggml_backend_buffer_t head_buf = ggml_backend_buft_alloc_buffer(buft, head.size);
    OSOR_CHECK(head_buf, "cannot allocate %.0f MiB for the head weights", head.size / 1048576.0);
    ggml_init_params bp = {ggml_tensor_overhead() * 64, nullptr, true};
    ggml_context * blob_ctx = ggml_init(bp);
    auto make_blob = [&](ggml_backend_buffer_t buf, size_t size) {
        ggml_tensor * b = ggml_new_tensor_1d(blob_ctx, GGML_TYPE_I8, (int64_t) size);
        OSOR_CHECK(ggml_backend_tensor_alloc(buf, b, ggml_backend_buffer_get_base(buf)) == GGML_STATUS_SUCCESS, "blob");
        return b;
    };
    {
        uint8_t * src = reader.get(0);
        bind_unit(head, head_buf, (uint8_t *) ggml_backend_buffer_get_base(head_buf));
        ggml_backend_tensor_set(make_blob(head_buf, head.size), src, 0, head.size);
        reader.release(0);
    }
    olog("head weights on device (%.0f MiB); flash attention: DiT %s, VAE %s", head.size / 1048576.0,
         fo.use_fa ? "yes" : "no", vae_fa ? "yes" : "no");

    // ---- noise ------------------------------------------------------------------------------
    std::vector<float> eps((size_t) LC * H8 * W8), noise((size_t) L_img * 64);
    if (!a.noise_file.empty()) {
        FILE * f = _wfopen(a.noise_file.c_str(), L"rb");
        OSOR_CHECK(f, "cannot open noise file");
        OSOR_CHECK(fread(eps.data(), 4, eps.size(), f) == eps.size() && fread(noise.data(), 4, noise.size(), f) == noise.size(),
                   "noise file too short");
        fclose(f);
    } else {
        TorchCpuRandn rng(a.seed);
        rng.fill(eps.data(), eps.size());
        rng.fill(noise.data(), noise.size());
    }

    // ---- transformer setup first, so the block uploads overlap the VAE encode ------------------
    FluxState st;
    st.init(be, fo, L_txt, L_img);
    st.upload_rope(model.axes, ph, pw);
    fo.iota = st.iota;
    // GPU GEMMs: widen fp8 rows to fp32 with get_rows and let the backend run its fp16 tensor-core
    // GEMM (2x faster than its fused fp8 kernel here; same values, fp8 -> fp16 is exact)
    fo.f8_getrows = !is_cpu;
    if (const char * e = getenv("OSOR_F8")) fo.f8_getrows = !is_cpu && std::string(e) == "getrows";
    if (const char * e = getenv("OSOR_ACC")) g_mm_acc_f16 = std::string(e) == "f16";
    ggml_gallocr_t ga = ggml_gallocr_new(buft);
    const int n_blocks = model.n_double + model.n_single;
    const size_t slot_size = ((model.max_block_size() + ((size_t) 1 << 20)) + 4095) & ~(size_t) 4095;
    std::vector<ggml_backend_buffer_t> slots;
    std::vector<ggml_tensor *> slot_blob;
    std::vector<double> blk_s(n_blocks, 0.0);
    double upload_s = 0, compute_wait_s = 0, upload_wait_slot_s = 0;
    ggml_backend_buffer_t ring_cpu_buf = nullptr;
    int K = 0;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<char> ready(n_blocks, 0);
    int computed = -1;
    std::thread uploader;

    Graph genc(8192);
    ggml_tensor * enc_in = ggml_new_tensor_3d(genc.ctx, GGML_TYPE_F32, nw, nh, 3);
    ggml_set_input(enc_in);
    ggml_tensor * enc_out = vae_encode(genc.ctx, head, model, enc_in, vae_fa);
    ggml_set_output(enc_out);
    ggml_build_forward_expand(genc.gf, enc_out);
    ggml_gallocr_t ga_enc = ggml_gallocr_new(buft);
    compute(be, ga_enc, genc.gf, "VAE encode", true);

    Graph ghead;
    ggml_tensor * hid_in = ggml_new_tensor_2d(ghead.ctx, GGML_TYPE_F32, 384, L_img);
    ggml_tensor * tp_in = ggml_new_tensor_1d(ghead.ctx, GGML_TYPE_F32, 256);
    ggml_tensor * gp_in = ggml_new_tensor_1d(ghead.ctx, GGML_TYPE_F32, 256);
    ggml_set_input(hid_in);
    ggml_set_input(tp_in);
    ggml_set_input(gp_in);
    flux_head_in(ghead.ctx, ghead.gf, head, st, fo, hid_in, tp_in, gp_in);

    // GPU: reserve activations for the block graphs (block weights bound to a first slot for the
    // measurement), size the slot ring from the VRAM that is left and start uploading. Runs on a
    // helper thread while the main thread does the VAE encode (allocation and pipeline set-up are
    // CPU-side work that would otherwise leave the GPU idle).
    auto dit_setup = [&] {
        slots.push_back(ggml_backend_buft_alloc_buffer(buft, slot_size));
        OSOR_CHECK(slots[0], "cannot allocate a %.0f MiB weight slot", slot_size / 1048576.0);
        for (int probe : {model.n_double, 0}) {
            const Unit & u = model.units[1 + probe];
            bind_unit(u, slots[0], (uint8_t *) ggml_backend_buffer_get_base(slots[0]));
            if (a.profile) olog("  bound %s", u.name.c_str());
            Graph g;
            if (probe == 0) flux_double(g.ctx, g.gf, u, st, fo);
            else flux_single(g.ctx, g.gf, u, st, fo);
            OSOR_CHECK(ggml_gallocr_reserve(ga, g.gf), "out of device memory for transformer activations");
            if (a.profile) olog("  reserved %s", u.name.c_str());
            check_ops(be, g.gf, u.name.c_str());
            if (a.profile) olog("  checked %s", u.name.c_str());
            for (auto & kv : u.t) { kv.second->buffer = nullptr; kv.second->data = nullptr; kv.second->extra = nullptr; }
        }
        {
            Graph g;
            flux_head_out(g.ctx, g.gf, head, st, fo);
            OSOR_CHECK(ggml_gallocr_reserve(ga, g.gf), "out of device memory for transformer output");
        }
        OSOR_CHECK(ggml_gallocr_reserve(ga, ghead.gf), "out of device memory for transformer input");
        if (a.profile) olog("  activations reserved");
        ggml_backend_dev_memory(dev, &vfree, &vtotal);
        const double reserve = a.reserve_gb * 1073741824.0;
        const int fit = (int) std::max(0.0, ((double) vfree - reserve) / (double) slot_size) + 1;
        K = a.slots > 0 ? a.slots : std::min(fit, 4);
        K = std::max(1, std::min(K, n_blocks));
        for (int s = 1; s < K; s++) {
            ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(buft, slot_size);
            if (!b) { K = s; break; }
            slots.push_back(b);
        }
        for (auto * b : slots) slot_blob.push_back(make_blob(b, slot_size));
        olog("transformer: %d image + %d text tokens, %d weight slots x %.0f MiB, activations %.0f MiB",
             L_img, L_txt, K, slot_size / 1048576.0, ggml_gallocr_get_buffer_size(ga, 0) / 1048576.0);
        uploader = std::thread([&] {
            for (int i = 0; i < n_blocks; i++) {
                const Unit & u = model.units[1 + i];
                uint8_t * src = reader.get(1 + i);
                {
                    std::unique_lock<std::mutex> lk(mu);
                    const double t0 = now_s();
                    cv.wait(lk, [&] { return computed >= i - K; });
                    upload_wait_slot_s += now_s() - t0;
                }
                const int s = i % K;
                bind_unit(u, slots[s], (uint8_t *) ggml_backend_buffer_get_base(slots[s]));
                const double t0 = now_s();
                ggml_backend_tensor_set(slot_blob[s], src, 0, u.size);
                upload_s += now_s() - t0;
                reader.release(1 + i);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    ready[i] = 1;
                }
                cv.notify_all();
            }
        });
    };
    std::thread setup_thread;
    if (!is_cpu) {
        if (getenv("OSOR_SERIAL_SETUP")) dit_setup();
        else setup_thread = std::thread(dit_setup);
    }

    const double t_start = now_s();
    // ---- VAE encode -------------------------------------------------------------------------
    std::vector<float> moments((size_t) 2 * LC * H8 * W8);
    {
        std::vector<float> xin((size_t) 3 * nw * nh);
        for (int c = 0; c < 3; c++)
            for (size_t p = 0; p < (size_t) nw * nh; p++) xin[(size_t) c * nw * nh + p] = (float) img_r.px[p * 3 + c] / 255.0f * 2.0f - 1.0f;
        ggml_backend_tensor_set(enc_in, xin.data(), 0, xin.size() * 4);
        if (a.profile) olog("  encode input set");
        run(be, genc.gf, "VAE encode");
        if (a.profile) olog("  encode computed");
        if (getenv("OSOR_ENC_TWICE")) { run(be, genc.gf, "VAE encode"); olog("  encode computed again"); }
        ggml_backend_tensor_get(enc_out, moments.data(), 0, moments.size() * 4);
        olog("vae encode done (compute buffer %.0f MiB)", ggml_gallocr_get_buffer_size(ga_enc, 0) / 1048576.0);
        ggml_gallocr_free(ga_enc);
    }
    const double t_enc = now_s();

    // ---- latents, mask, noisy input (host) ---------------------------------------------------
    const float sf = model.vae_scale, shf = model.vae_shift;
    const size_t NL = (size_t) LC * H8 * W8;
    std::vector<float> lat(NL);
    for (size_t i = 0; i < NL; i++) {
        const float mean = moments[i];
        const float logvar = std::min(20.0f, std::max(-30.0f, moments[NL + i]));
        lat[i] = (mean + std::exp(0.5f * logvar) * eps[i] - shf) * sf;
    }
    std::vector<float> m64((size_t) 64 * H8 * W8);
    for (int py = 0; py < 8; py++)
        for (int px = 0; px < 8; px++)
            for (int y = 0; y < H8; y++)
                for (int x = 0; x < W8; x++)
                    m64[((size_t) (py * 8 + px) * H8 + y) * W8 + x] = bf16r(mask_r.px[(size_t) (8 * y + py) * nw + 8 * x + px] / 255.0f);
    const float tv = a.t / 1000.0f;
    std::vector<float> hidden((size_t) L_img * 384), packed_shot((size_t) L_img * 64), zt((size_t) L_img * 64);
    pack(lat.data(), LC, H8, W8, packed_shot.data(), 64, 0);
    for (size_t i = 0; i < zt.size(); i++) zt[i] = (float) (1.0 - a.t / 1000.0) * packed_shot[i] + tv * noise[i];
    pack(m64.data(), 64, H8, W8, hidden.data(), 384, 128);
    for (int tk = 0; tk < L_img; tk++) {
        memcpy(&hidden[(size_t) tk * 384], &zt[(size_t) tk * 64], 64 * 4);
        memcpy(&hidden[(size_t) tk * 384 + 64], &packed_shot[(size_t) tk * 64], 64 * 4);
    }
    const float t_bf = bf16r(tv);                       // timestep tensor is bf16
    const std::vector<float> tproj = timestep_proj(bf16r(t_bf * 1000.0f));
    const std::vector<float> gproj = timestep_proj(bf16r(bf16r(a.g) * 1000.0f));
    dump_f32(a.dump_dir, "moments", moments.data(), moments.size());
    dump_f32(a.dump_dir, "hidden", hidden.data(), hidden.size());

    // ---- transformer --------------------------------------------------------------------------
    if (setup_thread.joinable()) setup_thread.join();
    compute(be, ga, ghead.gf, "transformer input", true);
    ggml_backend_tensor_set(hid_in, hidden.data(), 0, hidden.size() * 4);
    ggml_backend_tensor_set(tp_in, tproj.data(), 0, 256 * 4);
    ggml_backend_tensor_set(gp_in, gproj.data(), 0, 256 * 4);
    run(be, ghead.gf, "transformer input");
    if (a.profile) olog("  transformer input computed");

    if (is_cpu) {
        // blocks are used in place from the host ring
        ring_cpu_buf = ggml_backend_cpu_buffer_from_ptr(ring, ring_size);
        for (int i = 0; i < n_blocks; i++) {
            const Unit & u = model.units[1 + i];
            uint8_t * src = reader.get(1 + i);
            bind_unit(u, ring_cpu_buf, src);
            const double t0 = now_s();
            Graph g;
            if (i < model.n_double) flux_double(g.ctx, g.gf, u, st, fo);
            else flux_single(g.ctx, g.gf, u, st, fo);
            compute(be, ga, g.gf, u.name.c_str(), i == 0 || i == model.n_double);
            run(be, g.gf, u.name.c_str());
            blk_s[i] = now_s() - t0;
            reader.release(1 + i);
            if (a.profile) olog("  %s %.3fs", u.name.c_str(), blk_s[i]);
        }
    } else {
        for (int i = 0; i < n_blocks; i++) {
            const Unit & u = model.units[1 + i];
            {
                std::unique_lock<std::mutex> lk(mu);
                const double t0 = now_s();
                cv.wait(lk, [&] { return ready[i] != 0; });
                compute_wait_s += now_s() - t0;
            }
            const double t0 = now_s();
            Graph g;
            if (i < model.n_double) flux_double(g.ctx, g.gf, u, st, fo);
            else flux_single(g.ctx, g.gf, u, st, fo);
            compute(be, ga, g.gf, u.name.c_str(), false);
            run(be, g.gf, u.name.c_str());
            blk_s[i] = now_s() - t0;
            {
                std::lock_guard<std::mutex> lk(mu);
                computed = i;
            }
            cv.notify_all();
            if (a.profile) olog("  %s %.3fs", u.name.c_str(), blk_s[i]);
            if (a.dump_blocks) {
                std::vector<float> h((size_t) fo.D * st.L);
                ggml_backend_tensor_get(st.hs, h.data(), 0, h.size() * 4);
                dump_f32(a.dump_dir, ("hs_" + u.name).c_str(), h.data(), h.size());
            }
        }
        uploader.join();
    }

    std::vector<float> out((size_t) L_img * 68);
    {
        Graph g;
        ggml_tensor * o = flux_head_out(g.ctx, g.gf, head, st, fo);
        compute(be, ga, g.gf, "transformer output", true);
        run(be, g.gf, "transformer output");
        ggml_backend_tensor_get(o, out.data(), 0, out.size() * 4);
    }
    const double t_dit = now_s();
    double dsum = 0, ssum = 0;
    for (int i = 0; i < n_blocks; i++) (i < model.n_double ? dsum : ssum) += blk_s[i];
    olog("transformer done: blocks %.2fs (double %.2fs, single %.2fs); waited for weights %.3fs, reader waited for ring "
         "%.3fs; uploads %.2fs (uploader waited for slots %.2fs); disk read %.2fs..%.2fs",
         dsum + ssum, dsum, ssum, is_cpu ? reader.consumer_wait_s : compute_wait_s, reader.reader_wait_s, upload_s,
         upload_wait_slot_s, reader.first_byte_s, reader.last_byte_s);
    dump_f32(a.dump_dir, "dit_out", out.data(), out.size());
    reader.stop();

    // free transformer memory before the decoder
    ggml_gallocr_free(ga);
    for (auto * b : slots) ggml_backend_buffer_free(b);
    slots.clear();
    if (ring_cpu_buf) ggml_backend_buffer_free(ring_cpu_buf);
    st.free();
    VirtualFree(ring, 0, MEM_RELEASE);

    // ---- velocity -> clean latents, alpha, latent composite (host) ---------------------------
    std::vector<float> x0p((size_t) L_img * 64);
    for (int tk = 0; tk < L_img; tk++)
        for (int f = 0; f < 64; f++) x0p[(size_t) tk * 64 + f] = zt[(size_t) tk * 64 + f] - t_bf * out[(size_t) tk * 68 + f];
    std::vector<float> pred(NL), alpha((size_t) H8 * W8);
    unpack(x0p.data(), 64, 0, LC, H8, W8, pred.data());
    unpack(out.data(), 68, 64, 1, H8, W8, alpha.data());
    for (auto & v : alpha) v = 1.0f / (1.0f + std::exp(-v));
    std::vector<float> comp(NL);
    for (size_t i = 0; i < NL; i++) {
        const float al = alpha[i % ((size_t) H8 * W8)];
        comp[i] = (pred[i] / sf + shf) * al + (lat[i] / sf + shf) * (1.0f - al);
    }
    dump_f32(a.dump_dir, "composite", comp.data(), comp.size());

    // ---- VAE decode ---------------------------------------------------------------------------
    std::vector<float> dec((size_t) 3 * nw * nh);
    {
        Graph g(8192);
        ggml_tensor * z = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, W8, H8, LC);
        ggml_set_input(z);
        ggml_tensor * y = vae_decode(g.ctx, head, model, z, vae_fa);
        ggml_set_output(y);
        ggml_build_forward_expand(g.gf, y);
        ggml_gallocr_t gd = ggml_gallocr_new(buft);
        compute(be, gd, g.gf, "VAE decode", true);
        if (a.profile) olog("  decode graph allocated");
        ggml_backend_tensor_set(z, comp.data(), 0, comp.size() * 4);
        run(be, g.gf, "VAE decode");
        if (a.profile) olog("  decode computed");
        ggml_backend_tensor_get(y, dec.data(), 0, dec.size() * 4);
        olog("vae decode done (compute buffer %.0f MiB)", ggml_gallocr_get_buffer_size(gd, 0) / 1048576.0);
        ggml_gallocr_free(gd);
    }
    const double t_dec = now_s();
    dump_f32(a.dump_dir, "decoded", dec.data(), dec.size());
    olog("timeline: vae encode done @ %.3fs; transformer done @ %.3fs; vae decode done @ %.3fs (encode %.3fs, DiT %.3fs, "
         "decode %.3fs)", t_enc, t_dit, t_dec, t_enc - t_start, t_dit - t_enc, t_dec - t_dit);

    ggml_backend_buffer_free(head_buf);
    ggml_free(blob_ctx);
    ggml_backend_free(be);

    // ---- outputs ------------------------------------------------------------------------------
    Image8 res;
    res.w = nw;
    res.h = nh;
    res.c = 3;
    res.px.resize((size_t) nw * nh * 3);
    for (int c = 0; c < 3; c++)
        for (size_t p = 0; p < (size_t) nw * nh; p++) {
            float v = std::min(1.0f, std::max(0.0f, (dec[(size_t) c * nw * nh + p] + 1.0f) / 2.0f));
            res.px[p * 3 + c] = (uint8_t) (v * 255.0f);
        }
    std::vector<float> av = upsample_bilinear(alpha, H8, W8, nh, nw);
    Image8 a8;
    a8.w = nw;
    a8.h = nh;
    a8.c = 1;
    a8.px.resize((size_t) nw * nh);
    for (size_t p = 0; p < av.size(); p++) a8.px[p] = (uint8_t) (av[p] * 255.0f);
    Image8 res_full = pil_resize(res, image.w, image.h, PIL_BICUBIC);
    Image8 alpha_full = pil_resize(a8, image.w, image.h, PIL_BILINEAR);
    if (a.paste_back) res_full = pil_composite(res_full, image, alpha_full);
    make_dirs(a.output);
    std::wstring stem = a.input.substr(a.input.find_last_of(L"\\/") + 1);
    stem = stem.substr(0, stem.find_last_of(L'.'));
    const std::wstring out_path = a.output + L"\\" + stem + L".png";
    save_png(out_path, res_full);
    if (a.save_alpha) {
        CreateDirectoryW((a.output + L"\\alpha").c_str(), nullptr);
        save_png(a.output + L"\\alpha\\" + stem + L".png", alpha_full);
    }
    olog("saved %s", to_utf8(out_path).c_str());
    fflush(stdout);
    TerminateProcess(GetCurrentProcess(), 0);  // skip DLL teardown (GPU memory is already freed)
    return 0;
}
