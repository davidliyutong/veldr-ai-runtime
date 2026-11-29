#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>
#include <sherpa-onnx/c-api/c-api.h>

#include "common/stdio_guard.hpp"

namespace {

using json = nlohmann::json;

#ifndef VELDR_AI_RUNTIME_ABI
#define VELDR_AI_RUNTIME_ABI 1
#endif

#ifndef VELDR_AI_RUNTIME_VERSION
#define VELDR_AI_RUNTIME_VERSION "0.1.0"
#endif

constexpr uint8_t kKindJson = 0;
constexpr uint8_t kKindPcm = 1;
constexpr uint32_t kMaxFrameBytes = 4u << 20; // 4 MiB
constexpr int32_t kSampleRate = 16000;
constexpr int32_t kVadWindowSize = 512;

bool g_debug_logs = false;

std::string to_lower(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool env_truthy(const char * name) {
    const char * v = std::getenv(name);
    if (!v || !*v) return false;
    const std::string s = to_lower(v);
    return s == "1" || s == "true" || s == "yes" || s == "on";
}

uint32_t read_u32_be(const uint8_t * p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

std::string trim_ws(const std::string & s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

// Decodes last Unicode codepoint of a UTF-8 string (0 on failure).
uint32_t last_codepoint(const std::string & s) {
    if (s.empty()) return 0;
    size_t i = s.size() - 1;
    while (i > 0 && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80) {
        --i;
    }
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) return c;
    if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
        return ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
    }
    if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
        return ((c & 0x0Fu) << 12) |
               ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
               (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
    }
    if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
        return ((c & 0x07u) << 18) |
               ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
               ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
               (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
    }
    return 0;
}

uint32_t first_codepoint(const std::string & s) {
    if (s.empty()) return 0;
    const unsigned char c = static_cast<unsigned char>(s[0]);
    if (c < 0x80) return c;
    if ((c & 0xE0) == 0xC0 && s.size() >= 2) {
        return ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[1]) & 0x3Fu);
    }
    if ((c & 0xF0) == 0xE0 && s.size() >= 3) {
        return ((c & 0x0Fu) << 12) |
               ((static_cast<unsigned char>(s[1]) & 0x3Fu) << 6) |
               (static_cast<unsigned char>(s[2]) & 0x3Fu);
    }
    if ((c & 0xF8) == 0xF0 && s.size() >= 4) {
        return ((c & 0x07u) << 18) |
               ((static_cast<unsigned char>(s[1]) & 0x3Fu) << 12) |
               ((static_cast<unsigned char>(s[2]) & 0x3Fu) << 6) |
               (static_cast<unsigned char>(s[3]) & 0x3Fu);
    }
    return 0;
}

bool is_cjk_or_fullwidth(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) ||
           (cp >= 0x3040 && cp <= 0x30FF) ||
           (cp >= 0xAC00 && cp <= 0xD7AF) ||
           (cp >= 0x3000 && cp <= 0x303F) ||
           (cp >= 0xFF00 && cp <= 0xFFEF);
}

std::string join_transcript(const std::string & a, const std::string & b) {
    const std::string left = trim_ws(a);
    const std::string right = trim_ws(b);
    if (left.empty()) return right;
    if (right.empty()) return left;
    if (is_cjk_or_fullwidth(last_codepoint(left)) || is_cjk_or_fullwidth(first_codepoint(right))) {
        return left + right;
    }
    return left + " " + right;
}

struct Session {
    const SherpaOnnxVoiceActivityDetector * vad = nullptr;
    std::vector<float> pending_pcm;
    size_t pending_offset = 0;
    int64_t total_samples = 0;

    void clear_and_destroy() {
        if (!pending_pcm.empty()) {
            std::memset(pending_pcm.data(), 0, pending_pcm.size() * sizeof(float));
            pending_pcm.clear();
            pending_pcm.shrink_to_fit();
        }
        pending_offset = 0;
        if (vad) {
            SherpaOnnxDestroyVoiceActivityDetector(vad);
            vad = nullptr;
        }
    }

    ~Session() {
        clear_and_destroy();
    }
};

class SpeechWorker {
public:
    explicit SpeechWorker(veldr::StdioGuard & io) : io_(io) {
        const unsigned int hw = std::thread::hardware_concurrency();
        const int32_t cores = hw > 0 ? static_cast<int32_t>(hw) : 4;
        asr_threads_ = std::max<int32_t>(1, std::min<int32_t>(4, cores / 2 > 0 ? cores / 2 : 1));
    }

    ~SpeechWorker() {
        cleanup_all();
    }

    void cleanup_all() {
        for (auto & kv : sessions_) {
            kv.second->clear_and_destroy();
        }
        sessions_.clear();
        if (recognizer_) {
            SherpaOnnxDestroyOfflineRecognizer(recognizer_);
            recognizer_ = nullptr;
        }
        vad_model_path_.clear();
        initialized_ = false;
    }

    void handle_json(const std::string & payload, bool & should_exit) {
        json msg;
        try {
            msg = json::parse(payload);
        } catch (const std::exception & e) {
            send_json({
                { "t", "error" },
                { "sid", 0 },
                { "code", "bad_request" },
                { "message", std::string("invalid JSON: ") + e.what() },
            });
            return;
        }
        if (!msg.is_object() || !msg.contains("op") || !msg["op"].is_string()) {
            send_json({
                { "t", "error" },
                { "sid", 0 },
                { "code", "bad_request" },
                { "message", "missing string field 'op'" },
            });
            return;
        }

        const std::string op = msg["op"].get<std::string>();
        if (op == "hello") {
            json res = {
                { "t", "hello" },
                { "ok", true },
                { "abi", VELDR_AI_RUNTIME_ABI },
                { "version", VELDR_AI_RUNTIME_VERSION },
                { "activeBackend", active_backend_ },
                { "fallback", fallback_ },
            };
            if (fallback_ && !fallback_reason_.empty()) {
                res["fallbackReason"] = fallback_reason_;
            }
            send_json(res);
            return;
        }

        if (op == "shutdown") {
            cleanup_all();
            should_exit = true;
            return;
        }

        if (op == "init") {
            handle_init(msg);
            return;
        }

        if (op == "session.start") {
            const uint32_t sid = parse_sid(msg);
            if (sid == 0) {
                send_error(0, "bad_request", "session.start requires positive integer 'sid'");
                return;
            }
            handle_session_start(sid);
            return;
        }

        if (op == "session.flush") {
            const uint32_t sid = parse_sid(msg);
            if (sid == 0) {
                send_error(0, "bad_request", "session.flush requires positive integer 'sid'");
                return;
            }
            handle_session_flush(sid);
            return;
        }

        if (op == "session.cancel") {
            const uint32_t sid = parse_sid(msg);
            if (sid == 0) {
                return;
            }
            handle_session_cancel(sid);
            return;
        }

        send_error(parse_sid(msg), "bad_request", "unknown op: " + op);
    }

    void handle_pcm(const uint8_t * data, size_t len) {
        if (len < 4 || ((len - 4) % 2) != 0) {
            return;
        }
        const uint32_t sid = read_u32_be(data);
        auto it = sessions_.find(sid);
        if (it == sessions_.end() || !initialized_ || !recognizer_) {
            return;
        }
        Session & s = *it->second;
        const size_t n_samples = (len - 4) / 2;
        if (n_samples == 0) {
            return;
        }

        const uint8_t * pcm = data + 4;
        const size_t old_size = s.pending_pcm.size();
        s.pending_pcm.resize(old_size + n_samples);
        for (size_t i = 0; i < n_samples; ++i) {
            const uint16_t lo = pcm[i * 2];
            const uint16_t hi = pcm[i * 2 + 1];
            const int16_t sample = static_cast<int16_t>(lo | (hi << 8));
            s.pending_pcm[old_size + i] = static_cast<float>(sample) / 32768.0f;
        }
        s.total_samples += static_cast<int64_t>(n_samples);

        while (s.pending_pcm.size() - s.pending_offset >= static_cast<size_t>(kVadWindowSize)) {
            SherpaOnnxVoiceActivityDetectorAcceptWaveform(
                s.vad,
                s.pending_pcm.data() + s.pending_offset,
                kVadWindowSize
            );
            s.pending_offset += static_cast<size_t>(kVadWindowSize);
        }

        // Compact consumed samples (zeroing memory before shrinking).
        if (s.pending_offset >= 4096) {
            const size_t rem = s.pending_pcm.size() - s.pending_offset;
            if (rem > 0) {
                std::memmove(s.pending_pcm.data(), s.pending_pcm.data() + s.pending_offset, rem * sizeof(float));
            }
            std::memset(s.pending_pcm.data() + rem, 0, s.pending_offset * sizeof(float));
            s.pending_pcm.resize(rem);
            s.pending_offset = 0;
        }

        // Drain completed VAD segments and emit incremental transcript segments.
        while (!SherpaOnnxVoiceActivityDetectorEmpty(s.vad)) {
            const SherpaOnnxSpeechSegment * seg = SherpaOnnxVoiceActivityDetectorFront(s.vad);
            if (seg && seg->samples && seg->n > 0) {
                const std::string text = decode_segment(seg->samples, seg->n);
                const int64_t duration_ms = (static_cast<int64_t>(seg->n) * 1000LL) / kSampleRate;
                SherpaOnnxDestroySpeechSegment(seg);
                SherpaOnnxVoiceActivityDetectorPop(s.vad);
                if (!text.empty()) {
                    send_json({
                        { "t", "segment" },
                        { "sid", sid },
                        { "text", text },
                        { "durationMs", duration_ms },
                    });
                }
            } else {
                if (seg) SherpaOnnxDestroySpeechSegment(seg);
                SherpaOnnxVoiceActivityDetectorPop(s.vad);
            }
        }
    }

private:
    static uint32_t parse_sid(const json & msg) {
        if (!msg.contains("sid") || !msg["sid"].is_number_integer()) {
            return 0;
        }
        const int64_t v = msg["sid"].get<int64_t>();
        if (v <= 0 || v > 0xFFFFFFFFLL) {
            return 0;
        }
        return static_cast<uint32_t>(v);
    }

    void send_json(const json & obj) {
        const std::string payload = obj.dump(-1, ' ', false, json::error_handler_t::replace);
        io_.write_frame(kKindJson, payload.data(), payload.size());
    }

    void send_error(uint32_t sid, const std::string & code, const std::string & message) {
        send_json({
            { "t", "error" },
            { "sid", sid },
            { "code", code },
            { "message", message },
        });
    }

    const SherpaOnnxVoiceActivityDetector * create_vad(const std::string & vad_path) const {
        SherpaOnnxVadModelConfig cfg;
        std::memset(&cfg, 0, sizeof(cfg));
        cfg.silero_vad.model = vad_path.c_str();
        cfg.silero_vad.threshold = 0.5f;
        cfg.silero_vad.min_silence_duration = 0.5f;
        cfg.silero_vad.min_speech_duration = 0.25f;
        cfg.silero_vad.max_speech_duration = 20.0f;
        cfg.silero_vad.window_size = kVadWindowSize;
        cfg.sample_rate = kSampleRate;
        cfg.num_threads = 1;
        cfg.provider = "cpu";
        cfg.debug = g_debug_logs ? 1 : 0;
        return SherpaOnnxCreateVoiceActivityDetector(&cfg, 60.0f);
    }

    void handle_init(const json & msg) {
        if (!msg.contains("vadModel") || !msg["vadModel"].is_string() ||
            !msg.contains("asrModel") || !msg["asrModel"].is_string() ||
            !msg.contains("tokens") || !msg["tokens"].is_string()) {
            send_json({
                { "t", "init" },
                { "ok", false },
                { "code", "bad_request" },
                { "message", "init requires string fields vadModel, asrModel, and tokens" },
            });
            return;
        }

        const std::string vad_path = msg["vadModel"].get<std::string>();
        const std::string asr_path = msg["asrModel"].get<std::string>();
        const std::string tokens_path = msg["tokens"].get<std::string>();
        std::string language = "auto";
        if (msg.contains("language") && msg["language"].is_string() && !msg["language"].get<std::string>().empty()) {
            language = msg["language"].get<std::string>();
        }

        namespace fs = std::filesystem;
        auto check_file = [](const std::string & p) -> bool {
            if (p.empty()) return false;
            std::error_code ec;
            return fs::is_regular_file(fs::u8path(p), ec) && !ec;
        };
        if (!check_file(vad_path)) {
            send_json({
                { "t", "init" },
                { "ok", false },
                { "code", "model_load_failed" },
                { "message", "VAD model file not found" },
            });
            return;
        }
        if (!check_file(asr_path)) {
            send_json({
                { "t", "init" },
                { "ok", false },
                { "code", "model_load_failed" },
                { "message", "ASR model file not found" },
            });
            return;
        }
        if (!check_file(tokens_path)) {
            send_json({
                { "t", "init" },
                { "ok", false },
                { "code", "model_load_failed" },
                { "message", "tokens file not found" },
            });
            return;
        }

        cleanup_all();

        auto create_rec = [&](const char * provider) -> const SherpaOnnxOfflineRecognizer * {
            SherpaOnnxOfflineRecognizerConfig cfg;
            std::memset(&cfg, 0, sizeof(cfg));
            cfg.feat_config.sample_rate = kSampleRate;
            cfg.feat_config.feature_dim = 80;
            cfg.model_config.sense_voice.model = asr_path.c_str();
            cfg.model_config.sense_voice.language = language.c_str();
            cfg.model_config.sense_voice.use_itn = 1;
            cfg.model_config.tokens = tokens_path.c_str();
            cfg.model_config.num_threads = asr_threads_;
            cfg.model_config.debug = g_debug_logs ? 1 : 0;
            cfg.model_config.provider = provider;
            cfg.decoding_method = "greedy_search";
            return SherpaOnnxCreateOfflineRecognizer(&cfg);
        };

        active_backend_ = "cpu";
        fallback_ = false;
        fallback_reason_.clear();

        const bool try_cuda = env_truthy("VELDR_SPEECH_TRY_CUDA") && !env_truthy("VELDR_AI_FORCE_CPU");
        const SherpaOnnxOfflineRecognizer * rec = nullptr;
        if (try_cuda) {
            rec = create_rec("cuda");
            if (rec) {
                active_backend_ = "cuda";
            } else {
                fallback_ = true;
                fallback_reason_ = "cuda_ep_unavailable";
            }
        }
        if (!rec) {
            rec = create_rec("cpu");
        }
        if (!rec) {
            send_json({
                { "t", "init" },
                { "ok", false },
                { "code", "model_load_failed" },
                { "message", "failed to initialize SenseVoice recognizer" },
            });
            return;
        }

        // Validate Silero VAD model eagerly during init so bad model files fail fast.
        const SherpaOnnxVoiceActivityDetector * probe_vad = create_vad(vad_path);
        if (!probe_vad) {
            SherpaOnnxDestroyOfflineRecognizer(rec);
            send_json({
                { "t", "init" },
                { "ok", false },
                { "code", "model_load_failed" },
                { "message", "failed to initialize Silero VAD model" },
            });
            return;
        }
        SherpaOnnxDestroyVoiceActivityDetector(probe_vad);

        recognizer_ = rec;
        vad_model_path_ = vad_path;
        initialized_ = true;

        json res = {
            { "t", "init" },
            { "ok", true },
            { "abi", VELDR_AI_RUNTIME_ABI },
            { "version", VELDR_AI_RUNTIME_VERSION },
            { "activeBackend", active_backend_ },
            { "fallback", fallback_ },
        };
        if (fallback_ && !fallback_reason_.empty()) {
            res["fallbackReason"] = fallback_reason_;
        }
        send_json(res);
    }

    void handle_session_start(uint32_t sid) {
        if (!initialized_ || !recognizer_) {
            send_error(sid, "not_initialized", "speech worker is not initialized");
            return;
        }
        auto existing = sessions_.find(sid);
        if (existing != sessions_.end()) {
            existing->second->clear_and_destroy();
            sessions_.erase(existing);
        }
        const SherpaOnnxVoiceActivityDetector * vad = create_vad(vad_model_path_);
        if (!vad) {
            send_error(sid, "provider_error", "failed to create Silero VAD session");
            return;
        }
        auto s = std::make_unique<Session>();
        s->vad = vad;
        sessions_.emplace(sid, std::move(s));
    }

    void handle_session_flush(uint32_t sid) {
        auto it = sessions_.find(sid);
        if (it == sessions_.end()) {
            send_error(sid, "bad_request", "unknown speech session");
            return;
        }
        std::unique_ptr<Session> s = std::move(it->second);
        sessions_.erase(it);

        // Pad any trailing sub-window PCM with silence so Silero VAD sees the full tail.
        const size_t rem = s->pending_pcm.size() - s->pending_offset;
        if (rem > 0) {
            std::vector<float> padded(static_cast<size_t>(kVadWindowSize), 0.0f);
            std::memcpy(padded.data(), s->pending_pcm.data() + s->pending_offset, rem * sizeof(float));
            SherpaOnnxVoiceActivityDetectorAcceptWaveform(s->vad, padded.data(), kVadWindowSize);
            std::memset(padded.data(), 0, padded.size() * sizeof(float));
        }

        SherpaOnnxVoiceActivityDetectorFlush(s->vad);

        std::string tail_text;
        while (!SherpaOnnxVoiceActivityDetectorEmpty(s->vad)) {
            const SherpaOnnxSpeechSegment * seg = SherpaOnnxVoiceActivityDetectorFront(s->vad);
            if (seg && seg->samples && seg->n > 0) {
                const std::string seg_text = decode_segment(seg->samples, seg->n);
                if (!seg_text.empty()) {
                    tail_text = join_transcript(tail_text, seg_text);
                }
            }
            if (seg) SherpaOnnxDestroySpeechSegment(seg);
            SherpaOnnxVoiceActivityDetectorPop(s->vad);
        }

        const int64_t total_audio_ms = (s->total_samples * 1000LL) / kSampleRate;
        s->clear_and_destroy();

        send_json({
            { "t", "final" },
            { "sid", sid },
            { "text", tail_text },
            { "totalAudioMs", total_audio_ms },
        });
    }

    void handle_session_cancel(uint32_t sid) {
        auto it = sessions_.find(sid);
        if (it != sessions_.end()) {
            it->second->clear_and_destroy();
            sessions_.erase(it);
        }
    }

    std::string decode_segment(const float * samples, int32_t n) const {
        if (!recognizer_ || !samples || n <= 0) {
            return {};
        }
        const SherpaOnnxOfflineStream * stream = SherpaOnnxCreateOfflineStream(recognizer_);
        if (!stream) {
            return {};
        }
        SherpaOnnxAcceptWaveformOffline(stream, kSampleRate, samples, n);
        SherpaOnnxDecodeOfflineStream(recognizer_, stream);
        const SherpaOnnxOfflineRecognizerResult * result = SherpaOnnxGetOfflineStreamResult(stream);
        std::string text;
        if (result && result->text) {
            text = trim_ws(result->text);
        }
        if (result) {
            SherpaOnnxDestroyOfflineRecognizerResult(result);
        }
        SherpaOnnxDestroyOfflineStream(stream);
        return text;
    }

    veldr::StdioGuard & io_;
    int32_t asr_threads_ = 2;
    bool initialized_ = false;
    std::string active_backend_ = "cpu";
    bool fallback_ = false;
    std::string fallback_reason_;
    std::string vad_model_path_;
    const SherpaOnnxOfflineRecognizer * recognizer_ = nullptr;
    std::unordered_map<uint32_t, std::unique_ptr<Session>> sessions_;
};

} // namespace

int main(int /*argc*/, char ** /*argv*/) {
    veldr::StdioGuard io;
    g_debug_logs = env_truthy("VELDR_AI_DEBUG");

    SpeechWorker worker(io);
    std::vector<uint8_t> payload;
    bool should_exit = false;

    while (!should_exit) {
        uint8_t hdr[5];
        const int rc = io.read_exact(hdr, sizeof(hdr));
        if (rc == 0) {
            // Clean stdin EOF
            break;
        }
        if (rc < 0) {
            std::fprintf(stderr, "veldr-speech-worker: truncated frame header on stdin\n");
            break;
        }

        const uint32_t len = read_u32_be(hdr);
        const uint8_t kind = hdr[4];
        if (len > kMaxFrameBytes) {
            std::fprintf(stderr, "veldr-speech-worker: frame length %u exceeds limit %u\n", len, kMaxFrameBytes);
            break;
        }

        payload.resize(len);
        if (len > 0) {
            const int prc = io.read_exact(payload.data(), len);
            if (prc <= 0) {
                std::fprintf(stderr, "veldr-speech-worker: truncated frame payload on stdin\n");
                break;
            }
        }

        if (kind == kKindJson) {
            std::string text(reinterpret_cast<const char *>(payload.data()), payload.size());
            worker.handle_json(text, should_exit);
        } else if (kind == kKindPcm) {
            worker.handle_pcm(payload.data(), payload.size());
        } else {
            const std::string err = json({
                { "t", "error" },
                { "sid", 0 },
                { "code", "bad_request" },
                { "message", "unknown frame kind" },
            }).dump();
            io.write_frame(kKindJson, err.data(), err.size());
        }

        // Zero PCM payload buffer in memory between frames.
        if (kind == kKindPcm && !payload.empty()) {
            std::memset(payload.data(), 0, payload.size());
        }
    }

    worker.cleanup_all();
    return 0;
}
