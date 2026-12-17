#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include <ggml-backend.h>
#include <ggml.h>
#include <llama.h>
#include <nlohmann/json.hpp>

#include "common/exe_dir.hpp"
#include "common/stdio_guard.hpp"
#include "json_schema_gbnf.hpp"

namespace {

using json = nlohmann::json;

#ifndef VELDR_AI_RUNTIME_ABI
#define VELDR_AI_RUNTIME_ABI 1
#endif

#ifndef VELDR_AI_RUNTIME_VERSION
#define VELDR_AI_RUNTIME_VERSION "0.1.0"
#endif

constexpr int32_t kDefaultFimCtx = 4096;
constexpr int32_t kDefaultTextCtx = 8192;
constexpr int32_t kMinCtx = 256;
constexpr int32_t kMaxCtx = 65536;
constexpr int32_t kDefaultFimMaxTokens = 128;
constexpr int32_t kDefaultTextMaxTokens = 1024;
constexpr int32_t kMaxGenerateTokens = 8192;

bool g_debug_logs = false;

void log_callback(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (!text) return;
    if (!g_debug_logs && level != GGML_LOG_LEVEL_ERROR && level != GGML_LOG_LEVEL_WARN) {
        return;
    }
    std::fputs(text, stderr);
}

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

// Strips trailing incomplete UTF-8 bytes and replaces invalid interior bytes
// so nlohmann::json::dump() never throws on partial multi-byte tokens.
std::string sanitize_utf8(const std::string & in) {
    std::string out;
    out.reserve(in.size());
    size_t i = 0;
    const size_t n = in.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        size_t need = 0;
        uint32_t cp = 0;
        uint32_t min_cp = 0;
        if ((c & 0xE0) == 0xC0) {
            need = 2;
            cp = c & 0x1F;
            min_cp = 0x80;
        } else if ((c & 0xF0) == 0xE0) {
            need = 3;
            cp = c & 0x0F;
            min_cp = 0x800;
        } else if ((c & 0xF8) == 0xF0) {
            need = 4;
            cp = c & 0x07;
            min_cp = 0x10000;
        } else {
            // Invalid leading byte
            ++i;
            continue;
        }
        if (i + need > n) {
            // Truncated trailing UTF-8 sequence at end of output
            break;
        }
        bool ok = true;
        for (size_t j = 1; j < need; ++j) {
            const unsigned char cc = static_cast<unsigned char>(in[i + j]);
            if ((cc & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok || cp < min_cp || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
            ++i;
            continue;
        }
        out.append(in, i, need);
        i += need;
    }
    return out;
}

struct BackendInfo {
    std::vector<std::string> backends;
    std::string active_backend = "cpu";
    bool fallback = false;
    std::string fallback_reason;
    std::string gpu_name;
};

BackendInfo probe_backends() {
    BackendInfo info;
    const bool force_cpu = env_truthy("VELDR_AI_FORCE_CPU");

    bool has_metal_reg = false;
    bool has_cuda_reg = false;
    const size_t n_reg = ggml_backend_reg_count();
    for (size_t i = 0; i < n_reg; ++i) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(i);
        if (!reg) continue;
        const char * rname = ggml_backend_reg_name(reg);
        if (!rname) continue;
        const std::string lower = to_lower(rname);
        if (lower == "mtl" || lower.find("metal") != std::string::npos) has_metal_reg = true;
        if (lower == "cuda" || lower.find("cuda") != std::string::npos) has_cuda_reg = true;
    }
    (void)has_metal_reg;
    (void)has_cuda_reg;

    bool found_metal_dev = false;
    bool found_cuda_dev = false;
    std::string metal_name;
    std::string cuda_name;

    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        const auto dtype = ggml_backend_dev_type(dev);
        if (dtype != GGML_BACKEND_DEVICE_TYPE_GPU && dtype != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const std::string rname = reg && ggml_backend_reg_name(reg) ? to_lower(ggml_backend_reg_name(reg)) : "";
        const std::string dname = ggml_backend_dev_name(dev) ? to_lower(ggml_backend_dev_name(dev)) : "";
        const char * desc = ggml_backend_dev_description(dev);
        const std::string desc_str = desc ? std::string(desc) : "";

        const bool is_metal = rname == "mtl" || rname.find("metal") != std::string::npos ||
                              dname.rfind("mtl", 0) == 0 || dname.find("metal") != std::string::npos;
        const bool is_cuda = rname == "cuda" || rname.find("cuda") != std::string::npos ||
                             dname.rfind("cuda", 0) == 0;

        if (is_metal && !found_metal_dev) {
            found_metal_dev = true;
            metal_name = desc_str;
        } else if (is_cuda && !found_cuda_dev) {
            found_cuda_dev = true;
            cuda_name = desc_str;
        }
    }

#if defined(__APPLE__)
    if (!force_cpu && found_metal_dev) {
        info.backends = { "metal", "cpu" };
        info.active_backend = "metal";
        info.fallback = false;
        info.gpu_name = metal_name;
    } else {
        info.backends = { "cpu" };
        info.active_backend = "cpu";
        info.fallback = true;
        if (force_cpu) {
            info.fallback_reason = "forced_cpu";
        } else if (has_metal_reg) {
            info.fallback_reason = "no_metal_device";
        } else {
            info.fallback_reason = "metal_unavailable";
        }
    }
#else
    if (!force_cpu && found_cuda_dev) {
        info.backends = { "cuda", "cpu" };
        info.active_backend = "cuda";
        info.fallback = false;
        info.gpu_name = cuda_name;
    } else {
        info.backends = { "cpu" };
        info.active_backend = "cpu";
        info.fallback = true;
        if (force_cpu) {
            info.fallback_reason = "forced_cpu";
        } else if (has_cuda_reg) {
            info.fallback_reason = "no_cuda_device";
        } else {
#ifdef VELDR_WITH_CUDA
            info.fallback_reason = "cuda_driver_unavailable";
#else
            info.fallback_reason = "cuda_not_enabled";
#endif
        }
    }
#endif

    return info;
}

std::vector<llama_token> tokenize_str(
    const llama_vocab * vocab,
    const std::string & text,
    bool add_special,
    bool parse_special
) {
    if (text.empty()) {
        return {};
    }
    int32_t cap = static_cast<int32_t>(text.size()) + 16;
    std::vector<llama_token> tokens(static_cast<size_t>(cap));
    int32_t n = llama_tokenize(
        vocab,
        text.c_str(),
        static_cast<int32_t>(text.size()),
        tokens.data(),
        cap,
        add_special,
        parse_special
    );
    if (n < 0) {
        cap = -n;
        tokens.resize(static_cast<size_t>(cap));
        n = llama_tokenize(
            vocab,
            text.c_str(),
            static_cast<int32_t>(text.size()),
            tokens.data(),
            cap,
            add_special,
            parse_special
        );
    }
    if (n < 0) {
        return {};
    }
    tokens.resize(static_cast<size_t>(n));
    return tokens;
}

std::string token_to_piece(const llama_vocab * vocab, llama_token token) {
    char buf[256];
    int32_t n = llama_token_to_piece(vocab, token, buf, static_cast<int32_t>(sizeof(buf)), 0, true);
    if (n >= 0) {
        return std::string(buf, static_cast<size_t>(n));
    }
    std::string big(static_cast<size_t>(-n), '\0');
    n = llama_token_to_piece(vocab, token, big.data(), static_cast<int32_t>(big.size()), 0, true);
    if (n < 0) {
        return {};
    }
    big.resize(static_cast<size_t>(n));
    return big;
}

void batch_set_tokens(
    llama_batch_ext * batch,
    const llama_token * tokens,
    int32_t n_tokens,
    llama_pos pos_0,
    bool output_last_logits
) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    if (output_last_logits && n_tokens > 0) {
        llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
    }
}

struct AbortState {
    std::atomic<bool> * req_cancel = nullptr;
    std::atomic<bool> * global_shutdown = nullptr;
};

bool abort_callback_fn(void * data) {
    const auto * st = static_cast<const AbortState *>(data);
    if (!st) return false;
    if (st->global_shutdown && st->global_shutdown->load(std::memory_order_relaxed)) return true;
    if (st->req_cancel && st->req_cancel->load(std::memory_order_relaxed)) return true;
    return false;
}

struct LoadedSlot {
    std::string model_path;
    int32_t ctx_size = 0;
    int32_t gpu_layers = -1;
    int32_t n_batch = 512;
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;

    // Only completed prompts are reusable. Generated tokens may follow them in sequence 0.
    std::vector<llama_token> cached_prompt;

    int32_t prepare_prompt(const std::vector<llama_token> & prompt) {
        auto mem = llama_get_memory(ctx);
        // Always decode the final token to get fresh logits, even on an exact match.
        const auto match = std::mismatch(prompt.begin(), prompt.end() - 1,
                                         cached_prompt.begin(), cached_prompt.end());
        const auto common = static_cast<int32_t>(match.first - prompt.begin());
        cached_prompt.clear();

        // Sliding windows can evict the start, and recurrent models may reject partial removal.
        if (common > 0 && llama_memory_seq_pos_min(mem, 0) == 0 &&
            llama_memory_seq_pos_max(mem, 0) >= common - 1 &&
            llama_memory_seq_rm(mem, 0, common, -1)) {
            return common;
        }
        llama_memory_clear(mem, false);
        return 0;
    }

    void unload() {
        cached_prompt.clear();
        if (ctx) {
            llama_free(ctx);
            ctx = nullptr;
        }
        if (model) {
            llama_model_free(model);
            model = nullptr;
        }
        model_path.clear();
        ctx_size = 0;
        gpu_layers = -1;
    }

    ~LoadedSlot() {
        unload();
    }
};

struct LoadReq {
    int64_t id = 0;
    std::string role;
    std::string model_path;
    int32_t ctx_size = 4096;
    int32_t gpu_layers = -1;
    std::shared_ptr<std::atomic<bool>> cancel;
};

struct UnloadReq {
    int64_t id = 0;
    std::string role;
    bool send_reply = true;
};

struct FimReq {
    int64_t id = 0;
    std::string prefix;
    std::string suffix;
    std::string tok_prefix = "<|fim_prefix|>";
    std::string tok_suffix = "<|fim_suffix|>";
    std::string tok_middle = "<|fim_middle|>";
    int32_t max_tokens = kDefaultFimMaxTokens;
    std::vector<std::string> stop;
    std::shared_ptr<std::atomic<bool>> cancel;
};

struct GenerateReq {
    int64_t id = 0;
    std::string system;
    std::string user;
    int32_t max_tokens = kDefaultTextMaxTokens;
    std::optional<json> json_schema;
    std::shared_ptr<std::atomic<bool>> cancel;
};

struct FimControlOp {
    enum class Kind { Load, Unload };
    Kind kind = Kind::Load;
    LoadReq load;
    UnloadReq unload;
};

struct TextOp {
    enum class Kind { Load, Unload, Generate };
    Kind kind = Kind::Generate;
    LoadReq load;
    UnloadReq unload;
    GenerateReq gen;
};

class LlamaWorker {
public:
    LlamaWorker(veldr::StdioGuard & io, BackendInfo backend)
        : io_(io), backend_(std::move(backend)) {
        const unsigned int hw = std::thread::hardware_concurrency();
        const int32_t cores = hw > 0 ? static_cast<int32_t>(hw) : 4;
        n_threads_ = std::max<int32_t>(1, std::min<int32_t>(8, cores / 2 > 0 ? cores / 2 : 1));
        n_threads_batch_ = std::max<int32_t>(n_threads_, std::min<int32_t>(8, cores));

        fim_thread_ = std::thread([this]() { run_fim_loop(); });
        text_thread_ = std::thread([this]() { run_text_loop(); });
    }

    ~LlamaWorker() {
        stop();
    }

    void stop() {
        bool expected = false;
        if (!shutdown_.compare_exchange_strong(expected, true)) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(fim_mu_);
            if (active_fim_cancel_) active_fim_cancel_->store(true);
            pending_fim_.reset();
            fim_control_.clear();
        }
        fim_cv_.notify_all();
        {
            std::lock_guard<std::mutex> lk(text_mu_);
            if (active_text_cancel_) active_text_cancel_->store(true);
            text_queue_.clear();
        }
        text_cv_.notify_all();

        if (fim_thread_.joinable()) fim_thread_.join();
        if (text_thread_.joinable()) text_thread_.join();

        std::lock_guard<std::mutex> dlk(decode_mu_);
        fim_slot_.unload();
        text_slot_.unload();
    }

    void handle_line(const std::string & line, bool & should_exit) {
        json msg;
        try {
            msg = json::parse(line);
        } catch (const std::exception & e) {
            send_error(0, "bad_request", std::string("invalid JSON: ") + e.what());
            return;
        }
        if (!msg.is_object()) {
            send_error(0, "bad_request", "request must be a JSON object");
            return;
        }

        const bool has_id = msg.contains("id") && msg["id"].is_number_integer();
        const int64_t id = has_id ? msg["id"].get<int64_t>() : 0;

        if (!msg.contains("op") || !msg["op"].is_string()) {
            send_error(id, "bad_request", "missing string field 'op'");
            return;
        }
        const std::string op = msg["op"].get<std::string>();

        if (op == "hello") {
            BackendInfo b = get_backend();
            json res = {
                { "id", id },
                { "ok", true },
                { "abi", VELDR_AI_RUNTIME_ABI },
                { "version", VELDR_AI_RUNTIME_VERSION },
                { "backends", b.backends },
                { "activeBackend", b.active_backend },
                { "fallback", b.fallback },
            };
            if (b.fallback && !b.fallback_reason.empty()) {
                res["fallbackReason"] = b.fallback_reason;
            }
            if (!b.gpu_name.empty()) {
                res["gpuName"] = b.gpu_name;
            }
            send_json(res);
            return;
        }

        if (op == "shutdown") {
            stop();
            if (has_id) {
                send_json({ { "id", id }, { "ok", true } });
            }
            should_exit = true;
            return;
        }

        if (op == "cancel") {
            if (!has_id || id <= 0) {
                return;
            }
            cancel_request(id);
            return;
        }

        if (op == "load") {
            if (!msg.contains("role") || !msg["role"].is_string()) {
                send_error(id, "bad_request", "load requires 'role' ('fim' or 'text')");
                return;
            }
            const std::string role = msg["role"].get<std::string>();
            if (role != "fim" && role != "text") {
                send_error(id, "bad_request", "role must be 'fim' or 'text'");
                return;
            }
            if (!msg.contains("modelPath") || !msg["modelPath"].is_string() || msg["modelPath"].get<std::string>().empty()) {
                send_error(id, "bad_request", "load requires non-empty 'modelPath'");
                return;
            }
            LoadReq req;
            req.id = id;
            req.role = role;
            req.model_path = msg["modelPath"].get<std::string>();
            const int32_t def_ctx = (role == "fim") ? kDefaultFimCtx : kDefaultTextCtx;
            req.ctx_size = msg.contains("ctxSize") && msg["ctxSize"].is_number_integer()
                ? std::clamp(msg["ctxSize"].get<int32_t>(), kMinCtx, kMaxCtx)
                : def_ctx;
            req.gpu_layers = msg.contains("gpuLayers") && msg["gpuLayers"].is_number_integer()
                ? msg["gpuLayers"].get<int32_t>()
                : -1;
            req.cancel = std::make_shared<std::atomic<bool>>(false);

            if (role == "fim") {
                std::lock_guard<std::mutex> lk(fim_mu_);
                FimControlOp cop;
                cop.kind = FimControlOp::Kind::Load;
                cop.load = std::move(req);
                fim_control_.push_back(std::move(cop));
                fim_cv_.notify_one();
            } else {
                std::lock_guard<std::mutex> lk(text_mu_);
                TextOp top;
                top.kind = TextOp::Kind::Load;
                top.load = std::move(req);
                text_queue_.push_back(std::move(top));
                text_cv_.notify_one();
            }
            return;
        }

        if (op == "unload") {
            std::string role = "all";
            if (msg.contains("role")) {
                if (!msg["role"].is_string()) {
                    send_error(id, "bad_request", "role must be 'fim', 'text', or 'all'");
                    return;
                }
                role = msg["role"].get<std::string>();
            }
            if (role != "fim" && role != "text" && role != "all") {
                send_error(id, "bad_request", "role must be 'fim', 'text', or 'all'");
                return;
            }
            if (role == "fim") {
                enqueue_fim_unload(id, true);
            } else if (role == "text") {
                enqueue_text_unload(id, true);
            } else {
                enqueue_fim_unload(0, false);
                enqueue_text_unload(id, true);
            }
            return;
        }

        if (op == "fim") {
            if (!msg.contains("prefix") || !msg["prefix"].is_string()) {
                send_error(id, "bad_request", "fim requires string 'prefix'");
                return;
            }
            FimReq req;
            req.id = id;
            req.prefix = msg["prefix"].get<std::string>();
            if (msg.contains("suffix") && msg["suffix"].is_string()) {
                req.suffix = msg["suffix"].get<std::string>();
            }
            if (msg.contains("fimTokens") && msg["fimTokens"].is_object()) {
                const auto & ft = msg["fimTokens"];
                if (ft.contains("prefix") && ft["prefix"].is_string()) req.tok_prefix = ft["prefix"].get<std::string>();
                if (ft.contains("suffix") && ft["suffix"].is_string()) req.tok_suffix = ft["suffix"].get<std::string>();
                if (ft.contains("middle") && ft["middle"].is_string()) req.tok_middle = ft["middle"].get<std::string>();
            }
            if (msg.contains("maxTokens") && msg["maxTokens"].is_number_integer()) {
                req.max_tokens = std::clamp(msg["maxTokens"].get<int32_t>(), 1, 2048);
            }
            if (msg.contains("stop") && msg["stop"].is_array()) {
                for (const auto & s : msg["stop"]) {
                    if (s.is_string() && !s.get<std::string>().empty()) {
                        req.stop.push_back(s.get<std::string>());
                    }
                }
            }
            req.cancel = std::make_shared<std::atomic<bool>>(false);

            // Latest-only FIM queue: cancel any previously queued or in-flight FIM immediately.
            int64_t superseded_pending_id = 0;
            {
                std::lock_guard<std::mutex> lk(fim_mu_);
                if (pending_fim_.has_value()) {
                    superseded_pending_id = pending_fim_->id;
                    pending_fim_.reset();
                }
                if (active_fim_cancel_) {
                    active_fim_cancel_->store(true);
                }
                pending_fim_ = std::move(req);
            }
            if (superseded_pending_id != 0) {
                send_error(superseded_pending_id, "cancelled", "superseded by newer fim request");
            }
            fim_cv_.notify_one();
            return;
        }

        if (op == "generate") {
            if (!msg.contains("user") || !msg["user"].is_string()) {
                send_error(id, "bad_request", "generate requires string 'user'");
                return;
            }
            GenerateReq req;
            req.id = id;
            if (msg.contains("system") && msg["system"].is_string()) {
                req.system = msg["system"].get<std::string>();
            }
            req.user = msg["user"].get<std::string>();
            if (msg.contains("maxTokens") && msg["maxTokens"].is_number_integer()) {
                req.max_tokens = std::clamp(msg["maxTokens"].get<int32_t>(), 1, kMaxGenerateTokens);
            }
            if (msg.contains("jsonSchema") && msg["jsonSchema"].is_object()) {
                req.json_schema = msg["jsonSchema"];
            }
            req.cancel = std::make_shared<std::atomic<bool>>(false);

            {
                std::lock_guard<std::mutex> lk(text_mu_);
                TextOp top;
                top.kind = TextOp::Kind::Generate;
                top.gen = std::move(req);
                text_queue_.push_back(std::move(top));
            }
            text_cv_.notify_one();
            return;
        }

        send_error(id, "bad_request", "unknown op: " + op);
    }

private:
    BackendInfo get_backend() const {
        std::lock_guard<std::mutex> lk(backend_mu_);
        return backend_;
    }

    void set_gpu_load_fallback(const std::string & reason) {
        std::lock_guard<std::mutex> lk(backend_mu_);
        backend_.active_backend = "cpu";
        backend_.fallback = true;
        backend_.fallback_reason = reason;
        backend_.gpu_name.clear();
    }

    void send_json(const json & obj) {
        io_.write_line(obj.dump(-1, ' ', false, json::error_handler_t::replace));
    }

    void send_error(int64_t id, const std::string & code, const std::string & message) {
        send_json({
            { "id", id },
            { "ok", false },
            { "code", code },
            { "message", message },
        });
    }

    void enqueue_fim_unload(int64_t id, bool send_reply) {
        int64_t cancelled_pending_id = 0;
        {
            std::lock_guard<std::mutex> lk(fim_mu_);
            if (pending_fim_.has_value()) {
                cancelled_pending_id = pending_fim_->id;
                pending_fim_.reset();
            }
            if (active_fim_cancel_) {
                active_fim_cancel_->store(true);
            }
            FimControlOp cop;
            cop.kind = FimControlOp::Kind::Unload;
            cop.unload = UnloadReq{ id, "fim", send_reply };
            fim_control_.push_back(std::move(cop));
        }
        if (cancelled_pending_id != 0) {
            send_error(cancelled_pending_id, "cancelled", "model unloaded");
        }
        fim_cv_.notify_one();
    }

    void enqueue_text_unload(int64_t id, bool send_reply) {
        std::vector<int64_t> cancelled_ids;
        {
            std::lock_guard<std::mutex> lk(text_mu_);
            if (active_text_cancel_) {
                active_text_cancel_->store(true);
            }
            std::deque<TextOp> kept;
            for (auto & op : text_queue_) {
                if (op.kind == TextOp::Kind::Generate) {
                    cancelled_ids.push_back(op.gen.id);
                } else {
                    kept.push_back(std::move(op));
                }
            }
            text_queue_ = std::move(kept);
            TextOp top;
            top.kind = TextOp::Kind::Unload;
            top.unload = UnloadReq{ id, "text", send_reply };
            text_queue_.push_back(std::move(top));
        }
        for (int64_t cid : cancelled_ids) {
            send_error(cid, "cancelled", "model unloaded");
        }
        text_cv_.notify_one();
    }

    void cancel_request(int64_t id) {
        bool cancelled_queued = false;
        {
            std::lock_guard<std::mutex> lk(fim_mu_);
            if (pending_fim_.has_value() && pending_fim_->id == id) {
                pending_fim_.reset();
                cancelled_queued = true;
            }
            if (active_fim_id_ == id && active_fim_cancel_) {
                active_fim_cancel_->store(true);
            }
        }
        if (cancelled_queued) {
            send_error(id, "cancelled", "cancelled");
            return;
        }
        {
            std::lock_guard<std::mutex> lk(text_mu_);
            if (active_text_id_ == id && active_text_cancel_) {
                active_text_cancel_->store(true);
            }
            for (auto it = text_queue_.begin(); it != text_queue_.end(); ++it) {
                if (it->kind == TextOp::Kind::Generate && it->gen.id == id) {
                    text_queue_.erase(it);
                    cancelled_queued = true;
                    break;
                }
                if (it->kind == TextOp::Kind::Load && it->load.id == id) {
                    it->load.cancel->store(true);
                    break;
                }
            }
        }
        if (cancelled_queued) {
            send_error(id, "cancelled", "cancelled");
        }
    }

    void handle_load(LoadedSlot & slot, const LoadReq & req) {
        if (req.cancel && req.cancel->load()) {
            send_error(req.id, "cancelled", "cancelled");
            return;
        }

        namespace fs = std::filesystem;
        std::error_code ec;
        if (!fs::is_regular_file(fs::u8path(req.model_path), ec) || ec) {
            send_error(req.id, "model_load_failed", "model file not found or not readable");
            return;
        }

        if (slot.model && slot.ctx &&
            slot.model_path == req.model_path &&
            slot.ctx_size == req.ctx_size &&
            slot.gpu_layers == req.gpu_layers) {
            BackendInfo b = get_backend();
            json res = {
                { "id", req.id },
                { "ok", true },
                { "role", req.role },
                { "activeBackend", b.active_backend },
                { "fallback", b.fallback },
            };
            if (b.fallback && !b.fallback_reason.empty()) res["fallbackReason"] = b.fallback_reason;
            if (!b.gpu_name.empty()) res["gpuName"] = b.gpu_name;
            send_json(res);
            return;
        }

        std::lock_guard<std::mutex> dlk(decode_mu_);
        slot.unload();

        auto try_load = [&](int32_t ngl) -> bool {
            llama_model_params mparams = llama_model_default_params();
            mparams.n_gpu_layers = ngl;
            llama_model * m = llama_model_load_from_file(req.model_path.c_str(), mparams);
            if (!m) {
                return false;
            }
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx = static_cast<uint32_t>(req.ctx_size);
            cparams.n_batch = static_cast<uint32_t>(std::min<int32_t>(512, req.ctx_size));
            cparams.n_ubatch = cparams.n_batch;
            cparams.n_threads = n_threads_;
            cparams.n_threads_batch = n_threads_batch_;
            cparams.no_perf = true;
            llama_context * c = llama_init_from_model(m, cparams);
            if (!c) {
                llama_model_free(m);
                return false;
            }
            slot.model = m;
            slot.ctx = c;
            slot.model_path = req.model_path;
            slot.ctx_size = req.ctx_size;
            slot.gpu_layers = req.gpu_layers;
            slot.n_batch = static_cast<int32_t>(cparams.n_batch);
            return true;
        };

        BackendInfo b = get_backend();
        const bool use_gpu = (b.active_backend != "cpu") && (req.gpu_layers != 0);
        const int32_t desired_ngl = use_gpu ? (req.gpu_layers < 0 ? 999 : req.gpu_layers) : 0;

        bool loaded = try_load(desired_ngl);
        if (!loaded && desired_ngl > 0) {
            std::fprintf(stderr, "veldr-llama-worker: GPU model load failed for role=%s, retrying on CPU\n", req.role.c_str());
            loaded = try_load(0);
            if (loaded) {
                set_gpu_load_fallback("gpu_model_load_failed");
            }
        }

        if (!loaded) {
            send_error(req.id, "model_load_failed", "failed to load GGUF model");
            return;
        }

        b = get_backend();
        json res = {
            { "id", req.id },
            { "ok", true },
            { "role", req.role },
            { "activeBackend", b.active_backend },
            { "fallback", b.fallback },
        };
        if (b.fallback && !b.fallback_reason.empty()) res["fallbackReason"] = b.fallback_reason;
        if (!b.gpu_name.empty()) res["gpuName"] = b.gpu_name;
        send_json(res);
    }

    struct GenOutcome {
        bool ok = false;
        bool cancelled = false;
        std::string code;
        std::string message;
        std::string text;
        int32_t input_tokens = 0;
        int32_t output_tokens = 0;
        int32_t reused_tokens = 0;
        double prefill_ms = 0;
        double decode_ms = 0;
    };

    GenOutcome run_decode(
        LoadedSlot & slot,
        std::vector<llama_token> prompt_tokens,
        int32_t max_tokens,
        const std::vector<std::string> & stop_strings,
        bool greedy,
        float temperature,
        const std::string & gbnf_grammar,
        std::atomic<bool> & req_cancel
    ) {
        GenOutcome out;
        if (!slot.model || !slot.ctx) {
            out.code = "model_not_loaded";
            out.message = "model is not loaded";
            return out;
        }
        if (prompt_tokens.empty()) {
            out.ok = true;
            return out;
        }
        if (req_cancel.load() || shutdown_.load()) {
            out.cancelled = true;
            out.code = "cancelled";
            out.message = "cancelled";
            return out;
        }

        const llama_vocab * vocab = llama_model_get_vocab(slot.model);
        AbortState abort_state{ &req_cancel, &shutdown_ };

        llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
        sparams.no_perf = true;
        llama_sampler * smpl = llama_sampler_chain_init(sparams);
        if (!gbnf_grammar.empty()) {
            llama_sampler * gram = llama_sampler_init_grammar(vocab, gbnf_grammar.c_str(), "root");
            if (gram) {
                llama_sampler_chain_add(smpl, gram);
            } else {
                std::fprintf(stderr, "veldr-llama-worker: warning: failed to initialize GBNF grammar sampler, continuing unconstrained\n");
            }
        }
        if (greedy) {
            llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
        } else {
            llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
            llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.90f, 1));
            llama_sampler_chain_add(smpl, llama_sampler_init_min_p(0.05f, 1));
            llama_sampler_chain_add(smpl, llama_sampler_init_temp(temperature));
            llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
        }

        llama_batch_ext * batch = llama_batch_ext_init(slot.ctx);
        using Clock = std::chrono::steady_clock;
        using Milliseconds = std::chrono::duration<double, std::milli>;
        const auto start = Clock::now();
        {
            std::lock_guard<std::mutex> dlk(decode_mu_);
            out.reused_tokens = slot.prepare_prompt(prompt_tokens);
            llama_set_abort_callback(slot.ctx, abort_callback_fn, &abort_state);
        }
        auto cleanup = [&]() {
            {
                std::lock_guard<std::mutex> dlk(decode_mu_);
                llama_set_abort_callback(slot.ctx, nullptr, nullptr);
                // An interrupted prefill may have committed only part of a batch.
                if (slot.cached_prompt.empty()) llama_memory_clear(llama_get_memory(slot.ctx), false);
            }
            llama_batch_ext_free(batch);
            llama_sampler_free(smpl);
        };

        const int32_t n_prompt = static_cast<int32_t>(prompt_tokens.size());
        const int32_t chunk_cap = std::max<int32_t>(1, slot.n_batch);
        int32_t n_pos = out.reused_tokens;

        // Prompt evaluation in n_batch chunks (yielding decode_mu_ between chunks for fair interleaving + fast cancel).
        while (n_pos < n_prompt) {
            if (req_cancel.load() || shutdown_.load()) {
                cleanup();
                out.cancelled = true;
                out.code = "cancelled";
                out.message = "cancelled";
                return out;
            }
            const int32_t chunk = std::min<int32_t>(chunk_cap, n_prompt - n_pos);
            const bool is_last = (n_pos + chunk == n_prompt);
            int32_t rc = 0;
            {
                std::lock_guard<std::mutex> dlk(decode_mu_);
                batch_set_tokens(batch, prompt_tokens.data() + n_pos, chunk, n_pos, is_last);
                rc = llama_process(slot.ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
                // GPU work is asynchronous. Charge the final batch to prefill, not sampling.
                if (is_last && rc == 0) llama_synchronize(slot.ctx);
            }
            if (req_cancel.load() || shutdown_.load()) {
                cleanup();
                out.cancelled = true;
                out.code = "cancelled";
                out.message = "cancelled";
                return out;
            }
            if (rc != 0) {
                cleanup();
                out.code = "provider_error";
                out.message = "llama prompt decode failed (rc=" + std::to_string(rc) + ")";
                return out;
            }
            n_pos += chunk;
        }

        const auto prefilled = Clock::now();
        out.prefill_ms = Milliseconds(prefilled - start).count();
        slot.cached_prompt = std::move(prompt_tokens);
        out.input_tokens = n_prompt;
        std::string generated;
        int32_t n_gen = 0;
        const int32_t max_pos = slot.ctx_size - 1;

        while (n_gen < max_tokens && n_pos < max_pos) {
            if (req_cancel.load() || shutdown_.load()) {
                cleanup();
                out.cancelled = true;
                out.code = "cancelled";
                out.message = "cancelled";
                return out;
            }

            llama_token next_tok = LLAMA_TOKEN_NULL;
            {
                std::lock_guard<std::mutex> dlk(decode_mu_);
                next_tok = llama_sampler_sample(smpl, slot.ctx, -1);
            }

            if (llama_vocab_is_eog(vocab, next_tok)) {
                break;
            }

            generated += token_to_piece(vocab, next_tok);
            ++n_gen;

            // Check stop sequences and trim matched suffix cleanly.
            bool hit_stop = false;
            for (const auto & st : stop_strings) {
                if (st.empty()) continue;
                const size_t pos = generated.find(st);
                if (pos != std::string::npos) {
                    generated.resize(pos);
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) {
                break;
            }

            if (n_gen >= max_tokens || n_pos + 1 >= max_pos) {
                break;
            }

            int32_t rc = 0;
            {
                std::lock_guard<std::mutex> dlk(decode_mu_);
                batch_set_tokens(batch, &next_tok, 1, n_pos, true);
                rc = llama_process(slot.ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            }
            if (req_cancel.load() || shutdown_.load()) {
                cleanup();
                out.cancelled = true;
                out.code = "cancelled";
                out.message = "cancelled";
                return out;
            }
            if (rc != 0) {
                cleanup();
                out.code = "provider_error";
                out.message = "llama token decode failed (rc=" + std::to_string(rc) + ")";
                return out;
            }
            ++n_pos;
        }

        out.decode_ms = Milliseconds(Clock::now() - prefilled).count();
        cleanup();
        out.ok = true;
        out.text = sanitize_utf8(generated);
        out.output_tokens = n_gen;
        return out;
    }

    void send_generation(int64_t id, const GenOutcome & res) {
        if (res.cancelled) {
            send_error(id, "cancelled", "cancelled");
        } else if (!res.ok) {
            send_error(id, res.code, res.message);
        } else {
            send_json({
                { "id", id },
                { "ok", true },
                { "text", res.text },
                { "inputTokens", res.input_tokens },
                { "outputTokens", res.output_tokens },
                { "timings", {
                    { "prefillMs", res.prefill_ms },
                    { "decodeMs", res.decode_ms },
                    { "reusedTokens", res.reused_tokens },
                } },
            });
        }
    }

    void handle_fim(const FimReq & req) {
        if (req.cancel->load() || shutdown_.load()) {
            send_error(req.id, "cancelled", "cancelled");
            return;
        }
        if (!fim_slot_.model || !fim_slot_.ctx) {
            send_error(req.id, "model_not_loaded", "fim model is not loaded");
            return;
        }

        const llama_vocab * vocab = llama_model_get_vocab(fim_slot_.model);
        const auto tok_fim_pre = tokenize_str(vocab, req.tok_prefix, false, true);
        const auto tok_fim_suf = tokenize_str(vocab, req.tok_suffix, false, true);
        const auto tok_fim_mid = tokenize_str(vocab, req.tok_middle, false, true);
        // Never parse special tokens inside untrusted code prefix/suffix.
        auto tok_prefix = tokenize_str(vocab, req.prefix, false, false);
        auto tok_suffix = tokenize_str(vocab, req.suffix, false, false);

        const bool add_bos = llama_vocab_get_add_bos(vocab);
        const size_t overhead = (add_bos ? 1u : 0u) + tok_fim_pre.size() + tok_fim_suf.size() + tok_fim_mid.size();
        const int32_t max_prompt = std::max<int32_t>(32, fim_slot_.ctx_size - req.max_tokens - 16);
        const size_t budget = static_cast<size_t>(max_prompt) > overhead
            ? static_cast<size_t>(max_prompt) - overhead
            : 16u;

        if (tok_prefix.size() + tok_suffix.size() > budget) {
            const size_t max_suf = std::min(tok_suffix.size(), budget / 3);
            const size_t max_pre = budget - max_suf;
            if (tok_prefix.size() > max_pre) {
                tok_prefix.erase(tok_prefix.begin(), tok_prefix.end() - static_cast<ptrdiff_t>(max_pre));
            }
            if (tok_suffix.size() > max_suf) {
                tok_suffix.resize(max_suf);
            }
        }

        std::vector<llama_token> prompt;
        prompt.reserve(overhead + tok_prefix.size() + tok_suffix.size());
        if (add_bos) prompt.push_back(llama_vocab_bos(vocab));
        prompt.insert(prompt.end(), tok_fim_pre.begin(), tok_fim_pre.end());
        prompt.insert(prompt.end(), tok_prefix.begin(), tok_prefix.end());
        prompt.insert(prompt.end(), tok_fim_suf.begin(), tok_fim_suf.end());
        prompt.insert(prompt.end(), tok_suffix.begin(), tok_suffix.end());
        prompt.insert(prompt.end(), tok_fim_mid.begin(), tok_fim_mid.end());

        std::vector<std::string> stops = req.stop;
        stops.push_back("<|endoftext|>");
        stops.push_back("<|file_sep|>");
        stops.push_back("<|fim_pad|>");
        stops.push_back("<|im_end|>");

        const GenOutcome res = run_decode(
            fim_slot_,
            std::move(prompt),
            req.max_tokens,
            stops,
            /*greedy=*/true,
            /*temperature=*/0.0f,
            /*gbnf_grammar=*/"",
            *req.cancel
        );
        send_generation(req.id, res);
    }

    std::string format_chat_prompt(const llama_model * model, const std::string & system, const std::string & user) {
        std::vector<llama_chat_message> msgs;
        if (!system.empty()) {
            msgs.push_back({ "system", system.c_str() });
        }
        msgs.push_back({ "user", user.c_str() });

        const char * tmpl = llama_model_chat_template(model, nullptr);
        if (tmpl && *tmpl) {
            int32_t needed = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, nullptr, 0);
            if (needed > 0) {
                std::string buf(static_cast<size_t>(needed) + 1, '\0');
                int32_t got = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, buf.data(), static_cast<int32_t>(buf.size()));
                if (got > 0) {
                    buf.resize(static_cast<size_t>(got));
                    return buf;
                }
            }
        }

        // ChatML fallback (native format of Qwen2.5-1.5B-Instruct).
        std::string fallback;
        if (!system.empty()) {
            fallback += "<|im_start|>system\n" + system + "<|im_end|>\n";
        }
        fallback += "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
        return fallback;
    }

    void handle_generate(const GenerateReq & req) {
        if (req.cancel->load() || shutdown_.load()) {
            send_error(req.id, "cancelled", "cancelled");
            return;
        }
        if (!text_slot_.model || !text_slot_.ctx) {
            send_error(req.id, "model_not_loaded", "text model is not loaded");
            return;
        }

        const llama_vocab * vocab = llama_model_get_vocab(text_slot_.model);
        const std::string formatted = format_chat_prompt(text_slot_.model, req.system, req.user);
        auto prompt = tokenize_str(vocab, formatted, /*add_special=*/true, /*parse_special=*/true);

        const int32_t max_prompt = std::max<int32_t>(64, text_slot_.ctx_size - req.max_tokens - 16);
        if (static_cast<int32_t>(prompt.size()) > max_prompt) {
            // Preserve leading system header + trailing assistant prompt marker.
            const size_t keep_tail = 32;
            const size_t keep_head = static_cast<size_t>(max_prompt) > keep_tail
                ? static_cast<size_t>(max_prompt) - keep_tail
                : 0;
            std::vector<llama_token> trimmed;
            trimmed.reserve(static_cast<size_t>(max_prompt));
            trimmed.insert(trimmed.end(), prompt.begin(), prompt.begin() + static_cast<ptrdiff_t>(keep_head));
            trimmed.insert(trimmed.end(), prompt.end() - static_cast<ptrdiff_t>(keep_tail), prompt.end());
            prompt = std::move(trimmed);
        }

        std::string gbnf;
        if (req.json_schema.has_value()) {
            try {
                gbnf = veldr::json_schema_to_gbnf(*req.json_schema);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "veldr-llama-worker: warning: jsonSchema GBNF compile failed: %s\n", e.what());
                gbnf.clear();
            }
        }

        const std::vector<std::string> stops = { "<|im_end|>", "<|endoftext|>", "<|eot_id|>" };
        const GenOutcome res = run_decode(
            text_slot_,
            std::move(prompt),
            req.max_tokens,
            stops,
            /*greedy=*/false,
            /*temperature=*/gbnf.empty() ? 0.2f : 0.1f,
            gbnf,
            *req.cancel
        );
        send_generation(req.id, res);
    }

    void run_fim_loop() {
        for (;;) {
            std::optional<FimControlOp> cop;
            std::optional<FimReq> freq;
            {
                std::unique_lock<std::mutex> lk(fim_mu_);
                fim_cv_.wait(lk, [&]() {
                    return shutdown_.load() || !fim_control_.empty() || pending_fim_.has_value();
                });
                if (shutdown_.load()) {
                    return;
                }
                if (!fim_control_.empty()) {
                    cop = std::move(fim_control_.front());
                    fim_control_.pop_front();
                } else if (pending_fim_.has_value()) {
                    freq = std::move(pending_fim_);
                    pending_fim_.reset();
                    active_fim_id_ = freq->id;
                    active_fim_cancel_ = freq->cancel;
                }
            }

            if (cop.has_value()) {
                if (cop->kind == FimControlOp::Kind::Load) {
                    handle_load(fim_slot_, cop->load);
                } else {
                    {
                        std::lock_guard<std::mutex> dlk(decode_mu_);
                        fim_slot_.unload();
                    }
                    if (cop->unload.send_reply) {
                        send_json({ { "id", cop->unload.id }, { "ok", true } });
                    }
                }
                continue;
            }

            if (freq.has_value()) {
                handle_fim(*freq);
                std::lock_guard<std::mutex> lk(fim_mu_);
                active_fim_id_ = 0;
                active_fim_cancel_.reset();
            }
        }
    }

    void run_text_loop() {
        for (;;) {
            TextOp op;
            {
                std::unique_lock<std::mutex> lk(text_mu_);
                text_cv_.wait(lk, [&]() {
                    return shutdown_.load() || !text_queue_.empty();
                });
                if (shutdown_.load()) {
                    return;
                }
                op = std::move(text_queue_.front());
                text_queue_.pop_front();
                if (op.kind == TextOp::Kind::Generate) {
                    active_text_id_ = op.gen.id;
                    active_text_cancel_ = op.gen.cancel;
                }
            }

            if (op.kind == TextOp::Kind::Load) {
                handle_load(text_slot_, op.load);
            } else if (op.kind == TextOp::Kind::Unload) {
                {
                    std::lock_guard<std::mutex> dlk(decode_mu_);
                    text_slot_.unload();
                }
                if (op.unload.send_reply) {
                    send_json({ { "id", op.unload.id }, { "ok", true } });
                }
            } else {
                handle_generate(op.gen);
                std::lock_guard<std::mutex> lk(text_mu_);
                active_text_id_ = 0;
                active_text_cancel_.reset();
            }
        }
    }

    veldr::StdioGuard & io_;
    mutable std::mutex backend_mu_;
    BackendInfo backend_;
    int32_t n_threads_ = 4;
    int32_t n_threads_batch_ = 4;

    std::atomic<bool> shutdown_{ false };
    std::mutex decode_mu_;

    LoadedSlot fim_slot_;
    std::mutex fim_mu_;
    std::condition_variable fim_cv_;
    std::deque<FimControlOp> fim_control_;
    std::optional<FimReq> pending_fim_;
    int64_t active_fim_id_ = 0;
    std::shared_ptr<std::atomic<bool>> active_fim_cancel_;
    std::thread fim_thread_;

    LoadedSlot text_slot_;
    std::mutex text_mu_;
    std::condition_variable text_cv_;
    std::deque<TextOp> text_queue_;
    int64_t active_text_id_ = 0;
    std::shared_ptr<std::atomic<bool>> active_text_cancel_;
    std::thread text_thread_;
};

} // namespace

int main(int /*argc*/, char ** /*argv*/) {
    veldr::StdioGuard io;
    g_debug_logs = env_truthy("VELDR_AI_DEBUG");

    ggml_log_set(log_callback, nullptr);
    llama_log_set(log_callback, nullptr);

    const std::string dir = veldr::executable_dir();
    ggml_backend_load_all_from_path(dir.c_str());
    llama_backend_init();

    const BackendInfo backend = probe_backends();
    if (g_debug_logs) {
        std::fprintf(
            stderr,
            "veldr-llama-worker: abi=%d activeBackend=%s fallback=%d reason=%s gpu=%s\n",
            VELDR_AI_RUNTIME_ABI,
            backend.active_backend.c_str(),
            backend.fallback ? 1 : 0,
            backend.fallback_reason.c_str(),
            backend.gpu_name.c_str()
        );
    }

    {
        LlamaWorker worker(io, backend);
        std::string line;
        bool too_large = false;
        bool should_exit = false;
        while (!should_exit && io.read_line(line, 8u * 1024u * 1024u, &too_large)) {
            if (too_large) {
                io.write_line(json({
                    { "id", 0 },
                    { "ok", false },
                    { "code", "too_large" },
                    { "message", "request line exceeds 8 MiB limit" },
                }).dump());
                continue;
            }
            if (line.empty()) {
                continue;
            }
            worker.handle_line(line, should_exit);
        }
        worker.stop();
    }

    llama_backend_free();
    return 0;
}
