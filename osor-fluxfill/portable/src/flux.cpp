// FLUX graphs (see flux.h).
#include "flux.h"

#include <cmath>

bool g_mm_acc_f16 = false;

void set_mm_prec(ggml_tensor * t) {
    // accumulate in fp32; activations may be converted to fp16 for the GEMM, never quantized
    ggml_prec_set_acc(t, g_mm_acc_f16 ? GGML_PREC_F16 : GGML_PREC_F32);
    ggml_prec_set_src(t, GGML_PREC_F16, 1);
}

// y = x W^T + b with an fp32 weight (embedders, output head, VAE attention)
ggml_tensor * dense(ggml_context * ctx, const Unit & u, const std::string & n, ggml_tensor * x) {
    ggml_tensor * y = ggml_mul_mat(ctx, u.get(n + ".weight"), x);
    set_mm_prec(y);
    if (ggml_tensor * b = u.find(n + ".bias")) y = ggml_add(ctx, y, b);
    return y;
}

// fp8 e4m3 row-scaled linear + bias + unmerged LoRA (as fast/flux_lean.py LeanFlux._lin)
static ggml_tensor * lin8(ggml_context * ctx, const Unit & u, const std::string & n, ggml_tensor * x, const FluxOpts & o) {
    ggml_tensor * w = u.get(n + ".weight");
    ggml_tensor * s = u.get(n + ".weight_scale");
    ggml_tensor * y;
    if (o.f8_getrows) {
        ggml_tensor * rows = ggml_view_1d(ctx, o.iota, w->ne[1], 0);
        y = ggml_mul_mat(ctx, ggml_get_rows(ctx, w, rows), x);
        set_mm_prec(y);
        y = ggml_mul(ctx, y, s);
    } else if (o.f8_via_f16) {
        y = ggml_mul_mat(ctx, ggml_cast(ctx, w, GGML_TYPE_F16), x);  // fp8 -> fp16 is exact
        set_mm_prec(y);
        y = ggml_mul(ctx, y, s);
    } else {
        y = ggml_mul_mat_ext(ctx, w, x, s, nullptr);
        set_mm_prec(y);
    }
    if (ggml_tensor * b = u.find(n + ".bias")) y = ggml_add(ctx, y, b);
    if (ggml_tensor * A = u.find(n + ".lora_A")) {
        ggml_tensor * t = ggml_mul_mat(ctx, A, x);
        set_mm_prec(t);
        t = ggml_mul_mat(ctx, u.get(n + ".lora_B"), t);
        set_mm_prec(t);
        if (o.lora_scaling != 1.0f) t = ggml_scale(ctx, t, o.lora_scaling);
        y = ggml_add(ctx, y, t);
    }
    return y;
}

// LayerNorm(eps 1e-6, no affine) * (1 + scale) + shift
static ggml_tensor * modulate(ggml_context * ctx, ggml_tensor * x, ggml_tensor * shift, ggml_tensor * scale) {
    ggml_tensor * n = ggml_norm(ctx, x, 1e-6f);
    return ggml_add(ctx, ggml_mul(ctx, n, ggml_scale_bias(ctx, scale, 1.0f, 1.0f)), shift);
}

static ggml_tensor * chunk(ggml_context * ctx, ggml_tensor * e, int i, int D) {
    return ggml_view_1d(ctx, e, D, (size_t) i * D * ggml_element_size(e));
}

// RMSNorm over head_dim with weight; x [Dh, H, L]
static ggml_tensor * rms(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w);
}

// diffusers apply_rotary_emb(use_real=True, unbind_dim=-1): adjacent (even, odd) pairs
static ggml_tensor * rope(ggml_context * ctx, ggml_tensor * x, const FluxState & st) {
    const int64_t Dh = x->ne[0], H = x->ne[1], L = x->ne[2];
    if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);
    ggml_tensor * x4 = ggml_reshape_4d(ctx, x, 2, Dh / 2, H, L);
    ggml_tensor * xe = ggml_view_4d(ctx, x4, 1, Dh / 2, H, L, x4->nb[1], x4->nb[2], x4->nb[3], 0);
    ggml_tensor * xo = ggml_view_4d(ctx, x4, 1, Dh / 2, H, L, x4->nb[1], x4->nb[2], x4->nb[3], x4->nb[0]);
    ggml_tensor * oe = ggml_sub(ctx, ggml_mul(ctx, xe, st.cos), ggml_mul(ctx, xo, st.sin));
    ggml_tensor * oo = ggml_add(ctx, ggml_mul(ctx, xo, st.cos), ggml_mul(ctx, xe, st.sin));
    return ggml_reshape_3d(ctx, ggml_concat(ctx, oe, oo, 0), Dh, H, L);
}

// softmax(q k^T / sqrt(d)) v over all tokens; q, k, v [Dh, H, L] -> [Dh*H, L]
ggml_tensor * attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, bool use_fa,
                        ggml_type kv_type) {
    const int64_t Dh = q->ne[0], H = q->ne[1], L = q->ne[2];
    const float scale = 1.0f / std::sqrt((float) Dh);
    ggml_tensor * Q = ggml_permute(ctx, q, 0, 2, 1, 3);  // [Dh, L, H]
    if (use_fa) {
        ggml_tensor * K = ggml_cast(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), kv_type);
        ggml_tensor * V = ggml_cast(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), kv_type);
        ggml_tensor * o = ggml_flash_attn_ext(ctx, Q, K, V, nullptr, scale, 0.0f, 0.0f);  // [Dh, H, L]
        ggml_prec_set_acc(o, GGML_PREC_F32);
        return ggml_reshape_2d(ctx, o, Dh * H, L);
    }
    ggml_tensor * K = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    ggml_tensor * kq = ggml_mul_mat(ctx, K, Q);  // [Lk, Lq, H]
    set_mm_prec(kq);
    kq = ggml_soft_max_ext(ctx, kq, nullptr, scale, 0.0f);
    ggml_tensor * Vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));  // [L, Dh, H]
    ggml_tensor * o = ggml_mul_mat(ctx, Vt, kq);                         // [Dh, Lq, H]
    set_mm_prec(o);
    o = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));                // [Dh, H, Lq]
    return ggml_reshape_2d(ctx, o, Dh * H, L);
}

// ---------------------------------------------------------------------------------------

void FluxState::init(ggml_backend_t be, const FluxOpts & o, int lt, int li) {
    L_txt = lt;
    L_img = li;
    L = lt + li;
    ggml_init_params p = {ggml_tensor_overhead() * 8, nullptr, true};
    ctx = ggml_init(p);
    hs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, o.D, L);
    stemb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, o.D);
    cos = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, o.Dh / 2, 1, L);
    sin = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, o.Dh / 2, 1, L);
    iota = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 32768);
    buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    OSOR_CHECK(buf, "cannot allocate transformer state");
    std::vector<int32_t> ids(32768);
    for (int i = 0; i < 32768; i++) ids[i] = i;
    ggml_backend_tensor_set(iota, ids.data(), 0, ids.size() * 4);
}

void FluxState::upload_rope(const int (&axes)[3], int ph, int pw) {
    // ids: text tokens all zero; image token (i, j) -> (0, i, j)
    const int half = (axes[0] + axes[1] + axes[2]) / 2;
    std::vector<float> c((size_t) half * L), s((size_t) half * L);
    for (int t = 0; t < L; t++) {
        double pos[3] = {0, 0, 0};
        if (t >= L_txt) {
            const int k = t - L_txt;
            pos[1] = k / pw;
            pos[2] = k % pw;
        }
        int col = 0;
        for (int a = 0; a < 3; a++) {
            const int d = axes[a];
            for (int j = 0; j < d / 2; j++) {
                const double freq = 1.0 / std::pow(10000.0, (double) (2 * j) / d);
                const double ang = pos[a] * freq;
                c[(size_t) t * half + col] = (float) std::cos(ang);
                s[(size_t) t * half + col] = (float) std::sin(ang);
                col++;
            }
        }
    }
    (void) ph;
    ggml_backend_tensor_set(cos, c.data(), 0, c.size() * sizeof(float));
    ggml_backend_tensor_set(sin, s.data(), 0, s.size() * sizeof(float));
}

void FluxState::free() {
    if (buf) ggml_backend_buffer_free(buf);
    if (ctx) ggml_free(ctx);
    buf = nullptr;
    ctx = nullptr;
}

static ggml_tensor * txt_view(ggml_context * ctx, FluxState & st) {
    return ggml_view_2d(ctx, st.hs, st.hs->ne[0], st.L_txt, st.hs->nb[1], 0);
}
static ggml_tensor * img_view(ggml_context * ctx, FluxState & st) {
    return ggml_view_2d(ctx, st.hs, st.hs->ne[0], st.L_img, st.hs->nb[1], (size_t) st.L_txt * st.hs->nb[1]);
}

void flux_head_in(ggml_context * ctx, ggml_cgraph * gf, const Unit & h, FluxState & st, const FluxOpts & o,
                  ggml_tensor * hidden, ggml_tensor * tproj, ggml_tensor * gproj) {
    (void) o;
    const std::string te = "tr.time_text_embed.";
    ggml_tensor * img = dense(ctx, h, "tr.x_embedder", hidden);
    ggml_tensor * t = dense(ctx, h, te + "timestep_embedder.linear_2",
                            ggml_silu(ctx, dense(ctx, h, te + "timestep_embedder.linear_1", tproj)));
    ggml_tensor * g = dense(ctx, h, te + "guidance_embedder.linear_2",
                            ggml_silu(ctx, dense(ctx, h, te + "guidance_embedder.linear_1", gproj)));
    ggml_tensor * p = dense(ctx, h, te + "text_embedder.linear_2",
                            ggml_silu(ctx, dense(ctx, h, te + "text_embedder.linear_1", h.get("prompt.pooled"))));
    ggml_tensor * temb = ggml_add(ctx, ggml_add(ctx, t, g), p);
    ggml_tensor * txt = dense(ctx, h, "tr.context_embedder", h.get("prompt.embeds"));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_silu(ctx, ggml_reshape_1d(ctx, temb, o.D)), st.stemb));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, txt, txt_view(ctx, st)));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, img, img_view(ctx, st)));
}

static ggml_tensor * heads(ggml_context * ctx, ggml_tensor * x, const FluxOpts & o) {
    return ggml_reshape_3d(ctx, x, o.Dh, o.H, x->ne[1]);
}

void flux_double(ggml_context * ctx, ggml_cgraph * gf, const Unit & u, FluxState & st, const FluxOpts & o) {
    const int D = o.D;
    ggml_tensor * x = img_view(ctx, st);
    ggml_tensor * c = txt_view(ctx, st);
    ggml_tensor * e = lin8(ctx, u, "norm1.linear", st.stemb, o);
    ggml_tensor * ec = lin8(ctx, u, "norm1_context.linear", st.stemb, o);
    ggml_tensor * nx = modulate(ctx, x, chunk(ctx, e, 0, D), chunk(ctx, e, 1, D));
    ggml_tensor * nc = modulate(ctx, c, chunk(ctx, ec, 0, D), chunk(ctx, ec, 1, D));

    ggml_tensor * q = rms(ctx, heads(ctx, lin8(ctx, u, "attn.to_q", nx, o), o), u.get("attn.norm_q.weight"));
    ggml_tensor * k = rms(ctx, heads(ctx, lin8(ctx, u, "attn.to_k", nx, o), o), u.get("attn.norm_k.weight"));
    ggml_tensor * v = heads(ctx, lin8(ctx, u, "attn.to_v", nx, o), o);
    ggml_tensor * eq = rms(ctx, heads(ctx, lin8(ctx, u, "attn.add_q_proj", nc, o), o), u.get("attn.norm_added_q.weight"));
    ggml_tensor * ek = rms(ctx, heads(ctx, lin8(ctx, u, "attn.add_k_proj", nc, o), o), u.get("attn.norm_added_k.weight"));
    ggml_tensor * ev = heads(ctx, lin8(ctx, u, "attn.add_v_proj", nc, o), o);
    q = rope(ctx, ggml_concat(ctx, eq, q, 2), st);
    k = rope(ctx, ggml_concat(ctx, ek, k, 2), st);
    v = ggml_concat(ctx, ev, v, 2);
    ggml_tensor * a = attention(ctx, q, k, v, o.use_fa, GGML_TYPE_F16);  // [D, L]
    ggml_tensor * ac = ggml_view_2d(ctx, a, D, st.L_txt, a->nb[1], 0);
    ggml_tensor * ax = ggml_view_2d(ctx, a, D, st.L_img, a->nb[1], (size_t) st.L_txt * a->nb[1]);
    ax = lin8(ctx, u, "attn.to_out.0", ax, o);
    ac = lin8(ctx, u, "attn.to_add_out", ac, o);

    x = ggml_add(ctx, x, ggml_mul(ctx, ax, chunk(ctx, e, 2, D)));
    ggml_tensor * n2 = modulate(ctx, x, chunk(ctx, e, 3, D), chunk(ctx, e, 4, D));
    ggml_tensor * ff = lin8(ctx, u, "ff.net.2", ggml_gelu(ctx, lin8(ctx, u, "ff.net.0.proj", n2, o)), o);
    x = ggml_add(ctx, x, ggml_mul(ctx, ff, chunk(ctx, e, 5, D)));

    c = ggml_add(ctx, c, ggml_mul(ctx, ac, chunk(ctx, ec, 2, D)));
    ggml_tensor * n2c = modulate(ctx, c, chunk(ctx, ec, 3, D), chunk(ctx, ec, 4, D));
    ggml_tensor * cff = lin8(ctx, u, "ff_context.net.2", ggml_gelu(ctx, lin8(ctx, u, "ff_context.net.0.proj", n2c, o)), o);
    c = ggml_add(ctx, c, ggml_mul(ctx, cff, chunk(ctx, ec, 5, D)));

    ggml_build_forward_expand(gf, ggml_cpy(ctx, c, txt_view(ctx, st)));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, x, img_view(ctx, st)));
}

void flux_single(ggml_context * ctx, ggml_cgraph * gf, const Unit & u, FluxState & st, const FluxOpts & o) {
    const int D = o.D;
    ggml_tensor * x = st.hs;
    ggml_tensor * e = lin8(ctx, u, "norm.linear", st.stemb, o);
    ggml_tensor * n = modulate(ctx, x, chunk(ctx, e, 0, D), chunk(ctx, e, 1, D));
    ggml_tensor * mlp = ggml_gelu(ctx, lin8(ctx, u, "proj_mlp", n, o));
    ggml_tensor * q = rms(ctx, heads(ctx, lin8(ctx, u, "attn.to_q", n, o), o), u.get("attn.norm_q.weight"));
    ggml_tensor * k = rms(ctx, heads(ctx, lin8(ctx, u, "attn.to_k", n, o), o), u.get("attn.norm_k.weight"));
    ggml_tensor * v = heads(ctx, lin8(ctx, u, "attn.to_v", n, o), o);
    ggml_tensor * a = attention(ctx, rope(ctx, q, st), rope(ctx, k, st), v, o.use_fa, GGML_TYPE_F16);
    ggml_tensor * y = lin8(ctx, u, "proj_out", ggml_concat(ctx, a, mlp, 0), o);
    x = ggml_add(ctx, x, ggml_mul(ctx, y, chunk(ctx, e, 2, D)));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, x, st.hs));
}

ggml_tensor * flux_head_out(ggml_context * ctx, ggml_cgraph * gf, const Unit & h, FluxState & st, const FluxOpts & o) {
    ggml_tensor * e = dense(ctx, h, "tr.norm_out.linear", st.stemb);  // [2D]: scale, shift
    ggml_tensor * x = modulate(ctx, img_view(ctx, st), chunk(ctx, e, 1, o.D), chunk(ctx, e, 0, o.D));
    ggml_tensor * out = dense(ctx, h, "tr.proj_out", x);  // [68, L_img]
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    return out;
}
