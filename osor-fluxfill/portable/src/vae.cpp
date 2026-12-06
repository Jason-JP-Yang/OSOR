// VAE graphs (see vae.h).
#include "vae.h"

#include "flux.h"

#include <algorithm>
#include <cmath>

namespace {

struct V {
    ggml_context * ctx;
    const Unit & h;
    int groups;
    bool use_fa;

    ggml_tensor * chan(ggml_tensor * t) { return ggml_reshape_3d(ctx, t, 1, 1, t->ne[0]); }

    ggml_tensor * conv(const std::string & n, ggml_tensor * x, int stride, int pad) {
        ggml_tensor * y = ggml_conv_2d_direct(ctx, h.get(n + ".weight"), x, stride, stride, pad, pad, 1, 1);
        return ggml_add(ctx, y, chan(h.get(n + ".bias")));
    }

    ggml_tensor * gn(const std::string & n, ggml_tensor * x) {
        ggml_tensor * y = ggml_group_norm(ctx, x, groups, 1e-6f);
        return ggml_add(ctx, ggml_mul(ctx, y, chan(h.get(n + ".weight"))), chan(h.get(n + ".bias")));
    }

    ggml_tensor * resnet(const std::string & p, ggml_tensor * x) {
        ggml_tensor * y = conv(p + ".conv1", ggml_silu(ctx, gn(p + ".norm1", x)), 1, 1);
        y = conv(p + ".conv2", ggml_silu(ctx, gn(p + ".norm2", y)), 1, 1);
        if (h.find(p + ".conv_shortcut.weight")) x = conv(p + ".conv_shortcut", x, 1, 0);
        return ggml_add(ctx, x, y);
    }

    ggml_tensor * attn(const std::string & p, ggml_tensor * x) {
        const int64_t W = x->ne[0], H = x->ne[1], C = x->ne[2], N = W * H;
        ggml_tensor * t = gn(p + ".group_norm", x);
        t = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, t, N, C)));  // [C, N]
        ggml_tensor * q = ggml_reshape_3d(ctx, dense(ctx, h, p + ".to_q", t), C, 1, N);
        ggml_tensor * k = ggml_reshape_3d(ctx, dense(ctx, h, p + ".to_k", t), C, 1, N);
        ggml_tensor * v = ggml_reshape_3d(ctx, dense(ctx, h, p + ".to_v", t), C, 1, N);
        ggml_tensor * o = dense(ctx, h, p + ".to_out.0", use_fa ? attention(ctx, q, k, v, true, GGML_TYPE_F32)
                                                                 : attention_chunked(q, k, v));
        o = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_transpose(ctx, o)), W, H, C);
        return ggml_add(ctx, o, x);
    }

    // single-head softmax(q k^T / sqrt(C)) v over N tokens, queries in chunks so the score
    // matrix stays <= 256 MiB; q, k, v [C, 1, N] -> [C, N]
    ggml_tensor * attention_chunked(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) {
        const int64_t C = q->ne[0], N = q->ne[2];
        q = ggml_reshape_2d(ctx, q, C, N);
        k = ggml_reshape_2d(ctx, k, C, N);
        ggml_tensor * vt = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, v, C, N)));  // [N, C]
        const int64_t chunk = std::max<int64_t>(1, ((int64_t) 64 << 20) / N);
        ggml_tensor * out = nullptr;
        for (int64_t c0 = 0; c0 < N; c0 += chunk) {
            const int64_t n = std::min(chunk, N - c0);
            ggml_tensor * qc = ggml_view_2d(ctx, q, C, n, q->nb[1], (size_t) c0 * q->nb[1]);
            ggml_tensor * s = ggml_mul_mat(ctx, k, qc);  // [N, n]
            set_mm_prec(s);
            s = ggml_soft_max_ext(ctx, s, nullptr, 1.0f / std::sqrt((float) C), 0.0f);
            ggml_tensor * o = ggml_mul_mat(ctx, vt, s);  // [C, n]
            set_mm_prec(o);
            out = out ? ggml_concat(ctx, out, o, 1) : o;
        }
        return out;
    }

    ggml_tensor * mid(const std::string & p, ggml_tensor * x) {
        x = resnet(p + ".resnets.0", x);
        x = attn(p + ".attentions.0", x);
        return resnet(p + ".resnets.1", x);
    }
};

}  // namespace

ggml_tensor * vae_encode(ggml_context * ctx, const Unit & head, const Model & m, ggml_tensor * img, bool use_fa) {
    V v{ctx, head, m.vae_groups, use_fa};
    ggml_tensor * x = v.conv("vae.encoder.conv_in", img, 1, 1);
    for (int i = 0; i < m.vae_levels; i++) {
        for (int j = 0; j < m.vae_layers; j++) {
            x = v.resnet("vae.encoder.down_blocks." + std::to_string(i) + ".resnets." + std::to_string(j), x);
        }
        if (i < m.vae_levels - 1) {
            x = ggml_pad(ctx, x, 1, 1, 0, 0);  // F.pad(x, (0, 1, 0, 1))
            x = v.conv("vae.encoder.down_blocks." + std::to_string(i) + ".downsamplers.0.conv", x, 2, 0);
        }
    }
    x = v.mid("vae.encoder.mid_block", x);
    x = v.conv("vae.encoder.conv_out", ggml_silu(ctx, v.gn("vae.encoder.conv_norm_out", x)), 1, 1);
    return x;
}

ggml_tensor * vae_decode(ggml_context * ctx, const Unit & head, const Model & m, ggml_tensor * z, bool use_fa) {
    V v{ctx, head, m.vae_groups, use_fa};
    ggml_tensor * x = v.conv("vae.decoder.conv_in", z, 1, 1);
    x = v.mid("vae.decoder.mid_block", x);
    for (int i = 0; i < m.vae_levels; i++) {
        for (int j = 0; j < m.vae_layers + 1; j++) {
            x = v.resnet("vae.decoder.up_blocks." + std::to_string(i) + ".resnets." + std::to_string(j), x);
        }
        if (i < m.vae_levels - 1) {
            x = ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_NEAREST);
            x = v.conv("vae.decoder.up_blocks." + std::to_string(i) + ".upsamplers.0.conv", x, 1, 1);
        }
    }
    return v.conv("vae.decoder.conv_out", ggml_silu(ctx, v.gn("vae.decoder.conv_norm_out", x)), 1, 1);
}
