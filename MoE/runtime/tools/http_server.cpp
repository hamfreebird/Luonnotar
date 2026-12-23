#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")

#include "luonnotar/mistral_chat.hpp"
#include "luonnotar/mistral_session.hpp"
#include "luonnotar/mistral_tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace luonnotar;
using namespace luonnotar::mistral;

namespace {

struct Json {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::unordered_map<std::string, Json> obj;
    const Json* get(const char* k) const {
        if (type != Obj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    std::string s(const char* k, const std::string& d = "") const {
        const Json* v = get(k);
        return v && v->type == Str ? v->str : d;
    }
    double n(const char* k, double d = 0.0) const {
        const Json* v = get(k);
        return v && v->type == Num ? v->num : d;
    }
    bool flag(const char* k, bool d = false) const {
        const Json* v = get(k);
        return v && v->type == Bool ? v->b : d;
    }
};

struct Parser {
    const std::string& s;
    size_t i = 0;
    bool ok = true;
    explicit Parser(const std::string& text) : s(text) {}
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i; }
    bool lit(const char* t) {
        const size_t n = std::strlen(t);
        if (s.compare(i, n, t) != 0) { ok = false; return false; }
        i += n; return true;
    }
    void utf8(std::string& out, uint32_t c) {
        if (c < 0x80) out.push_back(static_cast<char>(c));
        else if (c < 0x800) { out.push_back(static_cast<char>(0xc0 | (c >> 6))); out.push_back(static_cast<char>(0x80 | (c & 63))); }
        else if (c < 0x10000) { out.push_back(static_cast<char>(0xe0 | (c >> 12))); out.push_back(static_cast<char>(0x80 | ((c >> 6) & 63))); out.push_back(static_cast<char>(0x80 | (c & 63))); }
        else { out.push_back(static_cast<char>(0xf0 | (c >> 18))); out.push_back(static_cast<char>(0x80 | ((c >> 12) & 63))); out.push_back(static_cast<char>(0x80 | ((c >> 6) & 63))); out.push_back(static_cast<char>(0x80 | (c & 63))); }
    }
    uint32_t hex4() {
        if (i + 4 > s.size()) { ok = false; return 0; }
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[i++]; v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else { ok = false; return 0; }
        }
        return v;
    }
    std::string parse_string() {
        std::string str;
        if (i >= s.size() || s[i] != '"') { ok = false; return str; }
        ++i;
        while (i < s.size() && ok) {
            unsigned char c = static_cast<unsigned char>(s[i++]);
            if (c == '"') return str;
            if (c != '\\') { str.push_back(static_cast<char>(c)); continue; }
            if (i >= s.size()) { ok = false; return str; }
            char e = s[i++];
            switch (e) {
                case '"': str.push_back('"'); break;
                case '\\': str.push_back('\\'); break;
                case '/': str.push_back('/'); break;
                case 'b': str.push_back('\b'); break;
                case 'f': str.push_back('\f'); break;
                case 'n': str.push_back('\n'); break;
                case 'r': str.push_back('\r'); break;
                case 't': str.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xd800 && cp <= 0xdbff && i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        i += 2; uint32_t lo = hex4();
                        if (lo >= 0xdc00 && lo <= 0xdfff) cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                    }
                    utf8(str, cp); break;
                }
                default: ok = false; break;
            }
        }
        ok = false; return str;
    }
    Json value() {
        ws(); Json v;
        if (i >= s.size()) { ok = false; return v; }
        char c = s[i];
        if (c == '{') {
            v.type = Json::Obj; ++i; ws();
            if (i < s.size() && s[i] == '}') { ++i; return v; }
            while (ok) {
                ws(); std::string k = parse_string(); ws();
                if (i >= s.size() || s[i] != ':') { ok = false; return v; }
                ++i; Json x = value(); v.obj.emplace(std::move(k), std::move(x)); ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; return v; }
                ok = false; return v;
            }
        } else if (c == '[') {
            v.type = Json::Arr; ++i; ws();
            if (i < s.size() && s[i] == ']') { ++i; return v; }
            while (ok) {
                v.arr.push_back(value()); ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; return v; }
                ok = false; return v;
            }
        } else if (c == '"') {
            v.type = Json::Str; v.str = parse_string();
        } else if (c == 't') {
            v.type = Json::Bool; v.b = true; lit("true");
        } else if (c == 'f') {
            v.type = Json::Bool; v.b = false; lit("false");
        } else if (c == 'n') {
            v.type = Json::Null; lit("null");
        } else {
            char* end = nullptr; v.type = Json::Num; v.num = std::strtod(s.c_str() + i, &end);
            if (end == s.c_str() + i) ok = false; else i = static_cast<size_t>(end - s.c_str());
        }
        return v;
    }
};

std::string jesc(const std::string& s) {
    std::string o; o.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
                else o.push_back(static_cast<char>(c));
        }
    }
    return o;
}

size_t utf8_prefix(const std::string& s) {
    if (s.empty()) return 0;
    size_t i = s.size();
    while (i > 0) {
        unsigned char b = static_cast<unsigned char>(s[i - 1]);
        if (b < 0x80) return s.size();
        if (b >= 0xc0) {
            size_t need = b >= 0xf0 ? 4 : b >= 0xe0 ? 3 : 2;
            return (s.size() - (i - 1) >= need) ? s.size() : i - 1;
        }
        --i;
    }
    return s.size();
}

bool send_all(SOCKET s, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        int n = ::send(s, data.data() + off, static_cast<int>(data.size() - off), 0);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

std::string lower(std::string s) { for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return s; }

bool read_request(SOCKET s, std::string& method, std::string& path, std::string& body) {
    std::string buf;
    char tmp[16384];
    size_t hdr_end = std::string::npos;
    size_t content_length = 0;
    while (true) {
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end != std::string::npos) break;
        if (buf.size() > 1024 * 1024) return false;
        int n = ::recv(s, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
    }
    std::istringstream hs(buf.substr(0, hdr_end));
    std::string line; std::getline(hs, line);
    std::istringstream first(line); first >> method >> path;
    std::string h;
    while (std::getline(hs, h)) {
        if (!h.empty() && h.back() == '\r') h.pop_back();
        const size_t c = h.find(':');
        if (c != std::string::npos && lower(h.substr(0, c)) == "content-length") content_length = std::strtoull(h.c_str() + c + 1, nullptr, 10);
    }
    body = buf.substr(hdr_end + 4);
    while (body.size() < content_length) {
        int n = ::recv(s, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        body.append(tmp, static_cast<size_t>(n));
    }
    if (body.size() > content_length) body.resize(content_length);
    return true;
}

void send_json(SOCKET s, int code, const std::string& body) {
    std::string h = "HTTP/1.1 " + std::to_string(code) + (code == 200 ? " OK" : " Bad Request") +
                    "\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
    send_all(s, h + body);
}

struct Engine {
    const Model* model = nullptr;
    Session session;
    Tokenizer tok;
    std::vector<int> cache_ids;
    std::vector<ChatMessage> last_messages;
    std::vector<int> last_prompt_ids;
    std::vector<int> last_generated_ids;
    std::string last_generated_content;
    std::string model_id = "mistral-5-nano-95b-128k-self";
};

struct GenResult {
    std::string content;
    int completion_tokens = 0;
    std::string finish = "length";
    double prefill_s = 0.0;
    double decode_s = 0.0;
    int prompt_tokens = 0;
    int cached_tokens = 0;
};

bool sample_logits(const std::vector<float>& logits, int& best) {
    if (logits.empty()) return false;
    best = 0;
    for (int i = 1; i < static_cast<int>(logits.size()); ++i) if (logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(best)]) best = i;
    return true;
}

bool run_completion(Engine& e, const std::vector<ChatMessage>& msgs, const std::string& effort,
                    int max_tokens, bool stream, bool include_usage, const std::string& model_name,
                    SOCKET sock, GenResult& result, std::string& err) {
    std::vector<int> ids;
    bool appended_generated = false;
    if (e.last_messages.size() + 2 == msgs.size() &&
        msgs[msgs.size() - 2].role == "assistant" &&
        msgs[msgs.size() - 2].content == e.last_generated_content &&
        msgs.back().role == "user") {
        bool prefix_ok = true;
        for (size_t i = 0; i < e.last_messages.size(); ++i) {
            if (msgs[i].role != e.last_messages[i].role || msgs[i].content != e.last_messages[i].content) {
                prefix_ok = false; break;
            }
        }
        if (prefix_ok) {
            std::vector<int> seg;
            if (!e.tok.encode("[INST]" + msgs.back().content + "[/INST]", false, seg, err)) return false;
            ids = e.last_prompt_ids;
            ids.insert(ids.end(), e.last_generated_ids.begin(), e.last_generated_ids.end());
            ids.push_back(2); // assistant EOS inserted by the template
            ids.insert(ids.end(), seg.begin(), seg.end());
            appended_generated = true;
        }
    }
    if (!appended_generated) {
        std::string prompt = render_chat(msgs, effort, err);
        if (!err.empty()) return false;
        if (!e.tok.encode(prompt, false, ids, err)) return false;
    }
    result.prompt_tokens = static_cast<int>(ids.size());
    result.cached_tokens = 0;
    size_t common = 0;
    while (common < ids.size() && common < e.cache_ids.size() && ids[common] == e.cache_ids[common]) ++common;
    if (common < e.cache_ids.size()) {
        e.session.reset();
        e.cache_ids.clear();
        common = 0;
    }
    result.cached_tokens = static_cast<int>(common);
    auto t0 = std::chrono::steady_clock::now();
    const int chunk_default = 256;
    int chunk = chunk_default;
    if (const char* env = std::getenv("LUONNOTAR_PREFILL_CHUNK")) {
        const int v = std::atoi(env);
        if (v > 0) chunk = v;
    }
    const size_t remaining = ids.size() - common;
    if (remaining > static_cast<size_t>(chunk)) {
        std::vector<int> part(ids.begin() + static_cast<std::ptrdiff_t>(common), ids.end());
        if (!e.session.forward_tokens_layer_major(part, chunk, err)) return false;
        e.cache_ids.insert(e.cache_ids.end(), part.begin(), part.end());
    } else {
        for (size_t i = common; i < ids.size();) {
            const size_t end = std::min<size_t>(ids.size(), i + static_cast<size_t>(chunk));
            std::vector<int> part(ids.begin() + static_cast<std::ptrdiff_t>(i),
                                  ids.begin() + static_cast<std::ptrdiff_t>(end));
            if (!e.session.forward_tokens(part, err)) return false;
            e.cache_ids.insert(e.cache_ids.end(), part.begin(), part.end());
            i = end;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    result.prefill_s = std::chrono::duration<double>(t1 - t0).count();
    std::string pending;
    auto send_chunk = [&](const std::string& text) {
        if (stream) {
            std::string data = "data: {\"id\":\"chatcmpl-self\",\"object\":\"chat.completion.chunk\",\"model\":\"" + jesc(model_name) +
                               "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + jesc(text) + "\"},\"finish_reason\":null}]}\n\n";
            send_all(sock, data);
        }
        result.content += text;
    };
    auto t2 = std::chrono::steady_clock::now();
    std::vector<int> generated_ids;
    for (int gen = 0; gen < max_tokens; ++gen) {
        std::vector<float> logits;
        if (!e.session.compute_logits(logits, err)) return false;
        int next = 0;
        if (!sample_logits(logits, next)) { err = "empty logits"; return false; }
        if (next == 2) { result.finish = "stop"; break; }
        result.completion_tokens++;
        generated_ids.push_back(next);
        pending += e.tok.decode_token(next);
        const size_t cut = utf8_prefix(pending);
        if (cut > 0) { send_chunk(pending.substr(0, cut)); pending.erase(0, cut); }
        if (!e.session.forward_token(next, err)) return false;
        e.cache_ids.push_back(next);
    }
    if (!pending.empty()) send_chunk(pending);
    result.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
    e.last_messages = msgs;
    e.last_prompt_ids = ids;
    e.last_generated_ids = generated_ids;
    e.last_generated_content = result.content;
    if (stream) {
        const int pt = result.prompt_tokens, ct = result.completion_tokens;
        std::string tail = "data: {\"id\":\"chatcmpl-self\",\"object\":\"chat.completion.chunk\",\"model\":\"" + jesc(model_name) +
            "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + result.finish + "\"}]";
        if (include_usage) tail += ",\"usage\":{\"prompt_tokens\":" + std::to_string(pt) + ",\"completion_tokens\":" +
                                   std::to_string(ct) + ",\"total_tokens\":" + std::to_string(pt + ct) + "}";
        tail += "}\n\ndata: [DONE]\n\n";
        send_all(sock, tail);
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf PORT\n", argv[0]);
        return 2;
    }
    Model model;
    std::string err;
    if (!model.open(argv[1], err)) { std::fprintf(stderr, "model open failed: %s\n", err.c_str()); return 1; }
    Engine* e = new Engine();
    e->model = &model;
    if (!e->session.init(model, err)) { std::fprintf(stderr, "session init failed: %s\n", err.c_str()); return 1; }
    gguf::Reader r;
    if (!r.open(argv[1], err)) { std::fprintf(stderr, "gguf open failed: %s\n", err.c_str()); return 1; }
    if (!e->tok.load(r, err)) { std::fprintf(stderr, "tokenizer load failed: %s\n", err.c_str()); return 1; }
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return 1;
    SOCKET ls = socket(AF_INET, SOCK_STREAM, 0);
    int yes = 1; setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
    sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_addr.s_addr = htonl(INADDR_ANY); addr.sin_port = htons(static_cast<u_short>(std::atoi(argv[2])));
    if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(ls, 8) != 0) {
        std::fprintf(stderr, "listen failed: %d\n", WSAGetLastError()); return 1;
    }
    std::fprintf(stderr, "self HTTP SSE listening on port %s\n", argv[2]);
    for (;;) {
        SOCKET s = accept(ls, nullptr, nullptr);
        if (s == INVALID_SOCKET) continue;
        std::string method, path, body;
        if (!read_request(s, method, path, body)) { closesocket(s); continue; }
        if (method == "OPTIONS") {
            send_all(s, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
        } else if (path == "/health") {
            send_json(s, 200, "{\"status\":\"ok\"}");
        } else if (path == "/v1/models") {
            send_json(s, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"" + jesc(e->model_id) + "\",\"object\":\"model\",\"owned_by\":\"self-written\"}]}");
        } else if (path == "/tokenize") {
            Parser p(body); Json j = p.value();
            std::vector<int> ids;
            if (!p.ok || !e->tok.encode(j.s("content"), j.flag("add_special"), ids, err)) {
                send_json(s, 400, "{\"error\":\"tokenize failed\"}");
            } else {
                std::string out = "{\"tokens\":[";
                for (size_t i = 0; i < ids.size(); ++i) { if (i) out += ","; out += std::to_string(ids[i]); }
                out += "]}"; send_json(s, 200, out);
            }
        } else if (path == "/v1/chat/completions" && method == "POST") {
            Parser p(body); Json j = p.value();
            std::vector<ChatMessage> msgs;
            const Json* mj = j.get("messages");
            if (p.ok && mj && mj->type == Json::Arr) {
                for (const auto& x : mj->arr) msgs.push_back({x.s("role"), x.s("content")});
                std::string effort = "low";
                if (const Json* kw = j.get("chat_template_kwargs")) {
                    if (const Json* re = kw->get("reasoning_effort")) if (re->type == Json::Str) effort = re->str;
                }
                if (const Json* re = j.get("reasoning_effort")) if (re->type == Json::Str) effort = re->str;
                const int max_tokens = static_cast<int>(j.n("max_tokens", 256));
                const bool stream = j.flag("stream", false);
                bool include_usage = false;
                if (const Json* so = j.get("stream_options")) include_usage = so->flag("include_usage", false);
                const std::string model_name = j.s("model", e->model_id);
                GenResult r;
                if (stream) {
                    std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                    send_all(s, hdr);
                    std::fprintf(stderr, "request stream prompt_tokens=%zu max_tokens=%d\n", msgs.empty() ? 0 : 0, max_tokens);
                }
                std::string gen_err;
                const bool ok = run_completion(*e, msgs, effort, max_tokens, stream, include_usage, model_name, s, r, gen_err);
                if (!ok) {
                    std::fprintf(stderr, "completion failed: %s\n", gen_err.c_str());
                    if (!stream) send_json(s, 500, "{\"error\":\"" + jesc(gen_err) + "\"}");
                    else send_all(s, "data: {\"error\":\"" + jesc(gen_err) + "\"}\n\n");
                } else if (!stream) {
                    std::string out = "{\"id\":\"chatcmpl-self\",\"object\":\"chat.completion\",\"model\":\"" + jesc(model_name) +
                        "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" + jesc(r.content) +
                        "\"},\"finish_reason\":\"" + r.finish + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(r.prompt_tokens) +
                        ",\"completion_tokens\":" + std::to_string(r.completion_tokens) + ",\"total_tokens\":" +
                        std::to_string(r.prompt_tokens + r.completion_tokens) + "},\"timings\":{\"prefill_ms\":" +
                        std::to_string(r.prefill_s * 1000.0) + ",\"decode_ms\":" + std::to_string(r.decode_s * 1000.0) +
                        ",\"cached_tokens\":" + std::to_string(r.cached_tokens) + "}}";
                    send_json(s, 200, out);
                }
                std::fprintf(stderr, "done prompt=%d cached=%d gen=%d prefill_s=%.3f decode_s=%.3f finish=%s\n",
                             r.prompt_tokens, r.cached_tokens, r.completion_tokens, r.prefill_s, r.decode_s, r.finish.c_str());
            } else {
                send_json(s, 400, "{\"error\":\"messages required\"}");
            }
        } else {
            send_json(s, 400, "{\"error\":\"not found\"}");
        }
        closesocket(s);
    }
}
