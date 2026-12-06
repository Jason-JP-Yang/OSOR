// WIC image I/O + Pillow-compatible resampling (see image_io.h).
#include "image_io.h"

#include <windows.h>
#include <wincodec.h>

#include <cmath>

#include "common.h"

namespace {

template <class T> struct Com {
    T * p = nullptr;
    ~Com() { if (p) p->Release(); }
    T ** operator&() { return &p; }
    T * operator->() { return p; }
};

IWICImagingFactory * wic() {
    static IWICImagingFactory * f = nullptr;
    if (!f) {
        CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f));
        OSOR_CHECK(SUCCEEDED(hr), "Windows Imaging Component unavailable (0x%08lx)", (unsigned long) hr);
    }
    return f;
}

}  // namespace

Image8 load_rgb(const std::wstring & path) {
    IWICImagingFactory * f = wic();
    Com<IWICBitmapDecoder> dec;
    HRESULT hr = f->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &dec);
    OSOR_CHECK(SUCCEEDED(hr), "cannot open image %s (0x%08lx)", to_utf8(path).c_str(), (unsigned long) hr);
    Com<IWICBitmapFrameDecode> frame;
    OSOR_CHECK(SUCCEEDED(dec->GetFrame(0, &frame)), "cannot decode %s", to_utf8(path).c_str());
    Com<IWICFormatConverter> conv;
    OSOR_CHECK(SUCCEEDED(f->CreateFormatConverter(&conv)), "WIC converter");
    bool bgr = false;
    hr = conv->Initialize(frame.p, GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) {
        Com<IWICFormatConverter> conv2;
        f->CreateFormatConverter(&conv2);
        hr = conv2->Initialize(frame.p, GUID_WICPixelFormat24bppBGR, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom);
        OSOR_CHECK(SUCCEEDED(hr), "cannot convert %s to RGB (0x%08lx)", to_utf8(path).c_str(), (unsigned long) hr);
        std::swap(conv.p, conv2.p);
        bgr = true;
    }
    UINT w = 0, h = 0;
    conv->GetSize(&w, &h);
    Image8 img;
    img.w = (int) w;
    img.h = (int) h;
    img.c = 3;
    img.px.resize((size_t) w * h * 3);
    hr = conv->CopyPixels(nullptr, w * 3, (UINT) img.px.size(), img.px.data());
    OSOR_CHECK(SUCCEEDED(hr), "cannot read pixels of %s", to_utf8(path).c_str());
    if (bgr) {
        for (size_t i = 0; i < img.px.size(); i += 3) std::swap(img.px[i], img.px[i + 2]);
    }
    return img;
}

Image8 rgb_to_l(const Image8 & rgb) {
    Image8 out;
    out.w = rgb.w;
    out.h = rgb.h;
    out.c = 1;
    out.px.resize((size_t) rgb.w * rgb.h);
    for (size_t i = 0; i < out.px.size(); i++) {
        const uint8_t * p = &rgb.px[i * 3];
        out.px[i] = (uint8_t) ((p[0] * 19595 + p[1] * 38470 + p[2] * 7471 + 0x8000) >> 16);
    }
    return out;
}

void save_png(const std::wstring & path, const Image8 & img) {
    IWICImagingFactory * f = wic();
    Com<IWICStream> st;
    OSOR_CHECK(SUCCEEDED(f->CreateStream(&st)), "WIC stream");
    HRESULT hr = st->InitializeFromFilename(path.c_str(), GENERIC_WRITE);
    OSOR_CHECK(SUCCEEDED(hr), "cannot write %s (0x%08lx)", to_utf8(path).c_str(), (unsigned long) hr);
    Com<IWICBitmapEncoder> enc;
    OSOR_CHECK(SUCCEEDED(f->CreateEncoder(GUID_ContainerFormatPng, nullptr, &enc)), "WIC PNG encoder");
    enc->Initialize(st.p, WICBitmapEncoderNoCache);
    Com<IWICBitmapFrameEncode> fe;
    Com<IPropertyBag2> props;
    enc->CreateNewFrame(&fe, &props);
    fe->Initialize(props.p);
    fe->SetSize((UINT) img.w, (UINT) img.h);
    const WICPixelFormatGUID want = img.c == 3 ? GUID_WICPixelFormat24bppRGB : GUID_WICPixelFormat8bppGray;
    WICPixelFormatGUID fmt = want;
    fe->SetPixelFormat(&fmt);
    std::vector<uint8_t> tmp;
    const uint8_t * src = img.px.data();
    if (!IsEqualGUID(fmt, want)) {
        OSOR_CHECK(img.c == 3 && IsEqualGUID(fmt, GUID_WICPixelFormat24bppBGR), "PNG encoder pixel format");
        tmp = img.px;
        for (size_t i = 0; i < tmp.size(); i += 3) std::swap(tmp[i], tmp[i + 2]);
        src = tmp.data();
    }
    hr = fe->WritePixels((UINT) img.h, (UINT) (img.w * img.c), (UINT) img.px.size(), (BYTE *) src);
    OSOR_CHECK(SUCCEEDED(hr), "PNG write failed (0x%08lx)", (unsigned long) hr);
    fe->Commit();
    enc->Commit();
}

// ---------------------------------------------------------------------------------------
// Pillow resampling (src/libImaging/Resample.c and Geometry.c), 8 bits per channel.

namespace {

constexpr int PRECISION_BITS = 32 - 8 - 2;

double bicubic_filter(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

double bilinear_filter(double x) {
    if (x < 0.0) x = -x;
    if (x < 1.0) return 1.0 - x;
    return 0.0;
}

int precompute_coeffs(int inSize, float in0, float in1, int outSize, double (*filter)(double), double fsupport,
                      std::vector<int> & bounds, std::vector<int32_t> & kk_int) {
    double scale, filterscale;
    filterscale = scale = (double) (in1 - in0) / outSize;
    if (filterscale < 1.0) filterscale = 1.0;
    const double support = fsupport * filterscale;
    const int ksize = (int) std::ceil(support) * 2 + 1;
    std::vector<double> kk((size_t) outSize * ksize, 0.0);
    bounds.assign((size_t) outSize * 2, 0);
    for (int xx = 0; xx < outSize; xx++) {
        const double center = in0 + (xx + 0.5) * scale;
        double ww = 0.0;
        const double ss = 1.0 / filterscale;
        int xmin = (int) (center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int) (center + support + 0.5);
        if (xmax > inSize) xmax = inSize;
        xmax -= xmin;
        double * k = &kk[(size_t) xx * ksize];
        for (int x = 0; x < xmax; x++) {
            const double w = filter((x + xmin - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; x++) {
            if (ww != 0.0) k[x] /= ww;
        }
        bounds[xx * 2 + 0] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }
    kk_int.resize(kk.size());
    for (size_t i = 0; i < kk.size(); i++) {
        kk_int[i] = kk[i] < 0 ? (int32_t) (-0.5 + kk[i] * (1 << PRECISION_BITS))
                              : (int32_t) (0.5 + kk[i] * (1 << PRECISION_BITS));
    }
    return ksize;
}

inline uint8_t clip8(int32_t in) {
    const int32_t v = in >> PRECISION_BITS;
    return (uint8_t) (v < 0 ? 0 : (v > 255 ? 255 : v));
}

Image8 resample_nearest(const Image8 & in, int w, int h) {
    Image8 out;
    out.w = w;
    out.h = h;
    out.c = in.c;
    out.px.assign((size_t) w * h * in.c, 0);
    const double a0 = (double) (float) (in.w - 0) / w;
    const double a4 = (double) (float) (in.h - 0) / h;
    std::vector<int> xintab(w, -1);
    int xmin = w, xmax = 0;
    double xo = 0 + a0 * 0.5;
    for (int x = 0; x < w; x++) {
        const int xin = xo < 0.0 ? -1 : (int) xo;
        if (xin >= 0 && xin < in.w) {
            xmax = x + 1;
            if (x < xmin) xmin = x;
            xintab[x] = xin;
        }
        xo += a0;
    }
    double yo = 0 + a4 * 0.5;
    for (int y = 0; y < h; y++) {
        const int yi = yo < 0.0 ? -1 : (int) yo;
        if (yi >= 0 && yi < in.h) {
            for (int x = xmin; x < xmax; x++) {
                for (int c = 0; c < in.c; c++) {
                    out.px[((size_t) y * w + x) * in.c + c] = in.px[((size_t) yi * in.w + xintab[x]) * in.c + c];
                }
            }
        }
        yo += a4;
    }
    return out;
}

}  // namespace

Image8 pil_resize(const Image8 & in, int w, int h, PilFilter filter) {
    if (in.w == w && in.h == h) return in;
    if (filter == PIL_NEAREST) return resample_nearest(in, w, h);
    double (*fn)(double) = filter == PIL_BICUBIC ? bicubic_filter : bilinear_filter;
    const double support = filter == PIL_BICUBIC ? 2.0 : 1.0;
    const int C = in.c;
    const bool need_h = w != in.w, need_v = h != in.h;
    std::vector<int> bh, bv;
    std::vector<int32_t> kh, kv;
    const int ksh = precompute_coeffs(in.w, 0.0f, (float) in.w, w, fn, support, bh, kh);
    const int ksv = precompute_coeffs(in.h, 0.0f, (float) in.h, h, fn, support, bv, kv);
    const int ybox_first = bv[0];
    const int ybox_last = bv[h * 2 - 2] + bv[h * 2 - 1];

    Image8 cur = in;
    if (need_h) {
        for (int i = 0; i < h; i++) bv[i * 2] -= ybox_first;
        Image8 tmp;
        tmp.w = w;
        tmp.h = ybox_last - ybox_first;
        tmp.c = C;
        tmp.px.resize((size_t) tmp.w * tmp.h * C);
        for (int yy = 0; yy < tmp.h; yy++) {
            const uint8_t * row = &in.px[(size_t) (yy + ybox_first) * in.w * C];
            for (int xx = 0; xx < w; xx++) {
                const int xmin = bh[xx * 2], xmax = bh[xx * 2 + 1];
                const int32_t * k = &kh[(size_t) xx * ksh];
                for (int c = 0; c < C; c++) {
                    int32_t ss = 1 << (PRECISION_BITS - 1);
                    for (int x = 0; x < xmax; x++) ss += (int32_t) row[(x + xmin) * C + c] * k[x];
                    tmp.px[((size_t) yy * w + xx) * C + c] = clip8(ss);
                }
            }
        }
        cur = std::move(tmp);
    }
    if (need_v) {
        Image8 out;
        out.w = cur.w;
        out.h = h;
        out.c = C;
        out.px.resize((size_t) out.w * h * C);
        for (int yy = 0; yy < h; yy++) {
            const int32_t * k = &kv[(size_t) yy * ksv];
            const int ymin = bv[yy * 2], ymax = bv[yy * 2 + 1];
            for (int xx = 0; xx < cur.w; xx++) {
                for (int c = 0; c < C; c++) {
                    int32_t ss = 1 << (PRECISION_BITS - 1);
                    for (int y = 0; y < ymax; y++) ss += (int32_t) cur.px[((size_t) (y + ymin) * cur.w + xx) * C + c] * k[y];
                    out.px[((size_t) yy * out.w + xx) * C + c] = clip8(ss);
                }
            }
        }
        cur = std::move(out);
    }
    return cur;
}

Image8 pil_composite(const Image8 & fg, const Image8 & bg, const Image8 & mask) {
    OSOR_CHECK(fg.w == bg.w && fg.h == bg.h && fg.c == bg.c && mask.w == fg.w && mask.h == fg.h && mask.c == 1,
               "composite: size mismatch");
    Image8 out = bg;
    for (size_t i = 0; i < (size_t) fg.w * fg.h; i++) {
        const uint32_t m = mask.px[i];
        for (int c = 0; c < fg.c; c++) {
            const uint32_t a = (uint32_t) out.px[i * fg.c + c] * (255 - m) + (uint32_t) fg.px[i * fg.c + c] * m;
            const uint32_t tmp = a + 128;
            out.px[i * fg.c + c] = (uint8_t) (((tmp >> 8) + tmp) >> 8);
        }
    }
    return out;
}
