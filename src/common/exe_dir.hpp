#pragma once

#include <filesystem>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace veldr {

// Returns the absolute directory containing the running executable (UTF-8).
inline std::string executable_dir() {
    namespace fs = std::filesystem;
    std::error_code ec;
#if defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    if (size > 0) {
        std::vector<char> buf(size + 1, '\0');
        if (_NSGetExecutablePath(buf.data(), &size) == 0) {
            fs::path p = fs::weakly_canonical(fs::path(buf.data()), ec);
            if (!ec && p.has_parent_path()) {
                return p.parent_path().string();
            }
            fs::path raw(buf.data());
            if (raw.has_parent_path()) {
                return raw.parent_path().string();
            }
        }
    }
#elif defined(_WIN32)
    std::wstring buf(MAX_PATH, L'\0');
    for (;;) {
        DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (n == 0) {
            break;
        }
        if (n < buf.size() - 1) {
            buf.resize(n);
            fs::path p = fs::weakly_canonical(fs::path(buf), ec);
            if (ec) {
                p = fs::path(buf);
            }
            if (p.has_parent_path()) {
                std::wstring dir = p.parent_path().wstring();
                int needed = WideCharToMultiByte(CP_UTF8, 0, dir.data(), static_cast<int>(dir.size()), nullptr, 0, nullptr, nullptr);
                if (needed > 0) {
                    std::string out(static_cast<size_t>(needed), '\0');
                    WideCharToMultiByte(CP_UTF8, 0, dir.data(), static_cast<int>(dir.size()), out.data(), needed, nullptr, nullptr);
                    return out;
                }
            }
            break;
        }
        if (buf.size() >= 32768) {
            break;
        }
        buf.resize(buf.size() * 2, L'\0');
    }
#else
    std::vector<char> buf(4096, '\0');
    for (;;) {
        ssize_t n = ::readlink("/proc/self/exe", buf.data(), buf.size() - 1);
        if (n < 0) {
            break;
        }
        if (static_cast<size_t>(n) < buf.size() - 1) {
            buf[static_cast<size_t>(n)] = '\0';
            fs::path p = fs::weakly_canonical(fs::path(buf.data()), ec);
            if (ec) {
                p = fs::path(buf.data());
            }
            if (p.has_parent_path()) {
                return p.parent_path().string();
            }
            break;
        }
        if (buf.size() >= 65536) {
            break;
        }
        buf.resize(buf.size() * 2, '\0');
    }
#endif
    return ".";
}

} // namespace veldr
