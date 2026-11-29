#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <csignal>
#include <unistd.h>
#endif

namespace veldr {

// Preserves the original stdout file descriptor for exclusive protocol output
// and redirects fd 1 -> fd 2 so third-party libraries (llama.cpp, ggml, Metal,
// CUDA, ONNX Runtime, sherpa-onnx) can never corrupt the stdio wire stream.
class StdioGuard {
public:
    StdioGuard() {
#ifdef _WIN32
        in_fd_ = _fileno(stdin);
        if (in_fd_ >= 0) {
            _setmode(in_fd_, _O_BINARY);
        }
        const int stdout_fd = _fileno(stdout);
        const int stderr_fd = _fileno(stderr);
        if (stdout_fd >= 0) {
            _setmode(stdout_fd, _O_BINARY);
        }
        if (stderr_fd >= 0) {
            _setmode(stderr_fd, _O_BINARY);
        }
        out_fd_ = stdout_fd >= 0 ? _dup(stdout_fd) : -1;
        if (out_fd_ >= 0) {
            if (stderr_fd >= 0) {
                _dup2(stderr_fd, stdout_fd);
            }
            _setmode(out_fd_, _O_BINARY);
        } else {
            out_fd_ = stdout_fd;
        }
        // Windows UCRT invokes invalid-parameter fastfail (0xC0000409) on
        // setvbuf(stderr, nullptr, _IOLBF, 0) because size must be >= 2 for
        // _IOFBF/_IOLBF; use unbuffered stderr on Win32.
        std::setvbuf(stderr, nullptr, _IONBF, 0);
#else
        std::signal(SIGPIPE, SIG_IGN);
        in_fd_ = STDIN_FILENO;
        out_fd_ = ::dup(STDOUT_FILENO);
        if (out_fd_ >= 0) {
            ::dup2(STDERR_FILENO, STDOUT_FILENO);
        } else {
            out_fd_ = STDOUT_FILENO;
        }
        std::setvbuf(stderr, nullptr, _IOLBF, 0);
#endif
    }

    ~StdioGuard() {
        if (out_fd_ >= 0) {
#ifdef _WIN32
            if (out_fd_ != _fileno(stdout)) {
                _close(out_fd_);
            }
#else
            if (out_fd_ != STDOUT_FILENO) {
                ::close(out_fd_);
            }
#endif
        }
    }

    StdioGuard(const StdioGuard &) = delete;
    StdioGuard & operator=(const StdioGuard &) = delete;

    // Writes an entire buffer atomically with respect to other threads.
    bool write_all(const void * data, size_t len) {
        std::lock_guard<std::mutex> lock(write_mu_);
        return write_all_unlocked(data, len);
    }

    // Writes a JSONL line (payload + '\n') atomically.
    bool write_line(const std::string & line) {
        std::lock_guard<std::mutex> lock(write_mu_);
        if (!write_all_unlocked(line.data(), line.size())) {
            return false;
        }
        const char nl = '\n';
        return write_all_unlocked(&nl, 1);
    }

    // Writes a 5-byte framed binary/JSON message: [u32be len][u8 kind][payload].
    bool write_frame(uint8_t kind, const void * payload, size_t len) {
        if (len > 0xFFFFFFFFu) {
            return false;
        }
        uint8_t hdr[5];
        const uint32_t n = static_cast<uint32_t>(len);
        hdr[0] = static_cast<uint8_t>((n >> 24) & 0xFFu);
        hdr[1] = static_cast<uint8_t>((n >> 16) & 0xFFu);
        hdr[2] = static_cast<uint8_t>((n >> 8) & 0xFFu);
        hdr[3] = static_cast<uint8_t>(n & 0xFFu);
        hdr[4] = kind;
        std::lock_guard<std::mutex> lock(write_mu_);
        if (!write_all_unlocked(hdr, sizeof(hdr))) {
            return false;
        }
        if (len > 0 && !write_all_unlocked(payload, len)) {
            return false;
        }
        return true;
    }

    // Reads exactly `len` bytes from stdin. Returns:
    //   1 on full read, 0 on clean EOF before any bytes, -1 on truncated EOF or I/O error.
    int read_exact(void * dst, size_t len) {
        uint8_t * out = static_cast<uint8_t *>(dst);
        size_t got = 0;
        while (got < len) {
            if (buf_pos_ < buf_len_) {
                const size_t avail = buf_len_ - buf_pos_;
                const size_t take = avail < (len - got) ? avail : (len - got);
                std::memcpy(out + got, read_buf_ + buf_pos_, take);
                buf_pos_ += take;
                got += take;
                continue;
            }
            const ptrdiff_t n = read_chunk();
            if (n < 0) {
                return -1;
            }
            if (n == 0) {
                return got == 0 ? 0 : -1;
            }
        }
        return 1;
    }

    // Reads one newline-delimited line from stdin into `out` (stripping trailing \r\n or \n).
    // Returns false on EOF (with no remaining data) or if the line exceeds `max_bytes`.
    bool read_line(std::string & out, size_t max_bytes = 8u * 1024u * 1024u, bool * too_large = nullptr) {
        out.clear();
        if (too_large) {
            *too_large = false;
        }
        bool overflow = false;
        bool saw_any = false;
        for (;;) {
            if (buf_pos_ >= buf_len_) {
                const ptrdiff_t n = read_chunk();
                if (n <= 0) {
                    if (!saw_any) {
                        return false;
                    }
                    break;
                }
            }
            saw_any = true;
            const char * base = reinterpret_cast<const char *>(read_buf_ + buf_pos_);
            const size_t avail = buf_len_ - buf_pos_;
            const void * nl = std::memchr(base, '\n', avail);
            if (nl != nullptr) {
                const size_t chunk_len = static_cast<const char *>(nl) - base;
                if (!overflow) {
                    if (out.size() + chunk_len > max_bytes) {
                        overflow = true;
                        out.clear();
                    } else {
                        out.append(base, chunk_len);
                    }
                }
                buf_pos_ += chunk_len + 1;
                break;
            }
            if (!overflow) {
                if (out.size() + avail > max_bytes) {
                    overflow = true;
                    out.clear();
                } else {
                    out.append(base, avail);
                }
            }
            buf_pos_ = buf_len_;
        }
        if (overflow) {
            if (too_large) {
                *too_large = true;
            }
            return true;
        }
        if (!out.empty() && out.back() == '\r') {
            out.pop_back();
        }
        return true;
    }

private:
    bool write_all_unlocked(const void * data, size_t len) {
        const uint8_t * ptr = static_cast<const uint8_t *>(data);
        size_t sent = 0;
        while (sent < len) {
#ifdef _WIN32
            const unsigned int chunk = (len - sent) > 0x40000000u
                ? 0x40000000u
                : static_cast<unsigned int>(len - sent);
            const int n = _write(out_fd_, ptr + sent, chunk);
#else
            const ssize_t n = ::write(out_fd_, ptr + sent, len - sent);
#endif
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            if (n == 0) {
                return false;
            }
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    ptrdiff_t read_chunk() {
        for (;;) {
#ifdef _WIN32
            const int n = _read(in_fd_, read_buf_, sizeof(read_buf_));
#else
            const ssize_t n = ::read(in_fd_, read_buf_, sizeof(read_buf_));
#endif
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return -1;
            }
            buf_pos_ = 0;
            buf_len_ = static_cast<size_t>(n);
            return static_cast<ptrdiff_t>(n);
        }
    }

    int in_fd_ = 0;
    int out_fd_ = 1;
    std::mutex write_mu_;
    uint8_t read_buf_[65536];
    size_t buf_pos_ = 0;
    size_t buf_len_ = 0;
};

} // namespace veldr
