#include "common.h"

#include <windows.h>

#include <cstdlib>

namespace {
double process_start_s() {
    FILETIME c, e, k, u;
    GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u);
    return (double) (((uint64_t) c.dwHighDateTime << 32) | c.dwLowDateTime) * 1e-7;
}
double wall_s() {
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    return (double) (((uint64_t) ft.dwHighDateTime << 32) | ft.dwLowDateTime) * 1e-7;
}
const double g_start = process_start_s();
}  // namespace

double now_s() { return wall_s() - g_start; }

void olog(const char * fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    printf("[osor-ggml %7.3fs] %s\n", now_s(), buf);
    fflush(stdout);
}

void fail(const char * fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    fprintf(stderr, "[osor-ggml] error: %s\n", buf);
    fflush(stderr);
    fflush(stdout);
    ExitProcess(1);
}

std::string to_utf8(const std::wstring & w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

std::wstring to_wide(const std::string & s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), w.data(), n);
    return w;
}

void make_dirs(const std::wstring & dir) {
    if (dir.empty() || GetFileAttributesW(dir.c_str()) != INVALID_FILE_ATTRIBUTES) return;
    const size_t cut = dir.find_last_of(L"\\/");
    if (cut != std::wstring::npos && cut > 0) make_dirs(dir.substr(0, cut));
    CreateDirectoryW(dir.c_str(), nullptr);
}

void dump_f32(const std::wstring & dir, const char * name, const float * data, size_t n) {
    if (dir.empty()) return;
    make_dirs(dir);
    const std::wstring path = dir + L"\\" + to_wide(name) + L".bin";
    FILE * f = _wfopen(path.c_str(), L"wb");
    OSOR_CHECK(f, "cannot write dump %s", to_utf8(path).c_str());
    fwrite(data, sizeof(float), n, f);
    fclose(f);
}
