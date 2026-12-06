// Image file I/O (Windows Imaging Component, no third-party code) and Pillow-compatible
// resampling, so preprocessing matches the Python pipeline (PIL resize / convert).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct Image8 {
    int w = 0, h = 0, c = 0;      // c = 3 (RGB) or 1 (L)
    std::vector<uint8_t> px;      // interleaved, row-major
};

// Decode any WIC-supported file (PNG, JPEG, BMP, TIFF, ...) to 8-bit RGB (alpha dropped,
// like PIL Image.convert("RGB")).
Image8 load_rgb(const std::wstring & path);

// PIL Image.convert("L") from RGB: ITU-R 601-2 luma with PIL's fixed-point rounding.
Image8 rgb_to_l(const Image8 & rgb);

// Save as PNG (RGB or L).
void save_png(const std::wstring & path, const Image8 & img);

// Pillow filters, same constants as PIL.Image.Resampling
enum PilFilter { PIL_NEAREST = 0, PIL_BILINEAR = 2, PIL_BICUBIC = 3 };

// PIL Image.resize((w, h), filter) for 8-bit images, bit-exact with Pillow's
// ImagingResample (fixed-point, two-pass) and its affine NEAREST path.
Image8 pil_resize(const Image8 & in, int w, int h, PilFilter filter);

// PIL Image.composite(fg, bg, mask) for an L mask: bg + (fg - bg) * mask / 255 with PIL's rounding.
Image8 pil_composite(const Image8 & fg, const Image8 & bg, const Image8 & mask);
