// FLUX.1 Fill transformer (OSOR Phase II: 68-channel head, unmerged fp32 LoRA) as ggml
// graphs, one graph per stage so DiT blocks can be streamed: head-in, 19 double blocks,
// 38 single blocks, head-out. Same operations and order as fast/flux_lean.py (diffusers
// 0.32.2); activations stay fp32 between ops, matmuls accumulate in fp32.
#pragma once

#include "weights.h"

struct FluxOpts {
    int D = 3072, H = 24, Dh = 128;
    float lora_scaling = 1.0f;
    bool use_fa = true;          // flash attention (falls back to softmax(QK^T)V)
    bool f8_via_f16 = false;     // CPU: widen fp8 weights to fp16 in-graph and use tiled fp16 GEMM
    bool f8_getrows = false;     // GPU: widen fp8 weights to fp32 with get_rows (backend GEMMs them as fp16)
    bool acc_f16 = false;        // experiment: allow fp16 accumulation
    ggml_tensor * iota = nullptr; // I32 0..n-1 (for f8_getrows)
};

// Device tensors that live across stage graphs.
struct FluxState {
    int L_txt = 0, L_img = 0, L = 0;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * hs = nullptr;     // [D, L]  tokens: text (L_txt) then image (L_img)
    ggml_tensor * stemb = nullptr;  // [D]     silu(temb)
    ggml_tensor * cos = nullptr;    // [1, Dh/2, 1, L] RoPE tables (fp64-computed, as diffusers)
    ggml_tensor * sin = nullptr;
    ggml_tensor * iota = nullptr;   // I32 [32768] = 0, 1, 2, ... (row ids for get_rows)

    void init(ggml_backend_t be, const FluxOpts & o, int L_txt, int L_img);
    void upload_rope(const int (&axes)[3], int ph, int pw);
    void free();
};

// Graph builders. The stage writes its result back into FluxState (in place).
// head-in inputs: hidden [384, L_img], tproj/gproj [256] (timestep / guidance sinusoids)
void flux_head_in(ggml_context * ctx, ggml_cgraph * gf, const Unit & head, FluxState & st, const FluxOpts & o,
                  ggml_tensor * hidden, ggml_tensor * tproj, ggml_tensor * gproj);
void flux_double(ggml_context * ctx, ggml_cgraph * gf, const Unit & u, FluxState & st, const FluxOpts & o);
void flux_single(ggml_context * ctx, ggml_cgraph * gf, const Unit & u, FluxState & st, const FluxOpts & o);
// returns [68, L_img]: 64 packed velocity channels + 4 packed alpha logits
ggml_tensor * flux_head_out(ggml_context * ctx, ggml_cgraph * gf, const Unit & head, FluxState & st, const FluxOpts & o);

// shared with vae.cpp
ggml_tensor * attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, bool use_fa,
                        ggml_type kv_type);
ggml_tensor * dense(ggml_context * ctx, const Unit & u, const std::string & n, ggml_tensor * x);
void set_mm_prec(ggml_tensor * t);
extern bool g_mm_acc_f16;  // experiment switch (OSOR_ACC=f16)
