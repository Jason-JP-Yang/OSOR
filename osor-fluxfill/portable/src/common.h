// Shared helpers for the portable OSOR runtime: timing, logging, errors.
#pragma once

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

// Seconds since this process was created (same zero as an external launch timer).
double now_s();

// "[osor-ggml   1.234s] message" on stdout, flushed.
void olog(const char * fmt, ...);

[[noreturn]] void fail(const char * fmt, ...);

#define OSOR_CHECK(cond, ...) \
    do { if (!(cond)) fail(__VA_ARGS__); } while (0)

std::string to_utf8(const std::wstring & w);
std::wstring to_wide(const std::string & s);

// Create a directory and its parents.
void make_dirs(const std::wstring & dir);

// Raw float dump for validation against the torch reference (tools/ref_dump.py).
void dump_f32(const std::wstring & dir, const char * name, const float * data, size_t n);
