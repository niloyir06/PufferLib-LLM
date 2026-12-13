#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdint.h>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>

#ifndef _WIN32
#include <unistd.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <signal.h>
#include <poll.h>
#include <errno.h>
#endif

// ============================================================================
// Minimal zero-dependency JSON parser/serializer for batched stdio IPC.
// ============================================================================
struct IpcJson {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };
    Type type = J_NULL;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<IpcJson> arr;
    std::vector<std::pair<std::string, IpcJson>> obj;

    bool is_null() const { return type == J_NULL; }
    bool is_obj() const { return type == J_OBJ; }
    bool is_arr() const { return type == J_ARR; }

    const IpcJson* get(const char* k) const {
        if (type != J_OBJ) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == k) return &kv.second;
        }
        return nullptr;
    }
    std::string get_str(const char* k, const std::string& def = "") const {
        const IpcJson* v = get(k);
        return (v && v->type == J_STR) ? v->sval : def;
    }
    int get_int(const char* k, int def = 0) const {
        const IpcJson* v = get(k);
        if (!v) return def;
        if (v->type == J_NUM) return (int)v->nval;
        if (v->type == J_BOOL) return v->bval ? 1 : 0;
        return def;
    }
    double get_num(const char* k, double def = 0.0) const {
        const IpcJson* v = get(k);
        return (v && v->type == J_NUM) ? v->nval : def;
    }
    bool get_bool(const char* k, bool def = false) const {
        const IpcJson* v = get(k);
        if (!v) return def;
        if (v->type == J_BOOL) return v->bval;
        if (v->type == J_NUM) return v->nval != 0.0;
        return def;
    }
};

static std::string ipc_json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned int)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    out.push_back('"');
    return out;
}

struct IpcJsonParser {
    const char* s;
    size_t n;
    size_t p = 0;

    void skip_ws() {
        while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) p++;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back((char)cp);
        } else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t parse_hex4() {
        uint32_t v = 0;
        for (int i = 0; i < 4; i++) {
            if (p >= n) throw std::runtime_error("IPC JSON: truncated \\u escape");
            char c = s[p++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else throw std::runtime_error("IPC JSON: invalid hex digit");
        }
        return v;
    }

    std::string parse_string() {
        if (p >= n || s[p] != '"') throw std::runtime_error("IPC JSON: expected '\"'");
        p++;
        std::string out;
        while (p < n) {
            char c = s[p++];
            if (c == '"') return out;
            if (c == '\\') {
                if (p >= n) throw std::runtime_error("IPC JSON: trailing backslash");
                char e = s[p++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                            p += 2;
                            uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("IPC JSON: unterminated string");
    }

    IpcJson parse_value() {
        skip_ws();
        if (p >= n) throw std::runtime_error("IPC JSON: unexpected EOF");
        char c = s[p];
        if (c == '"') {
            IpcJson j; j.type = IpcJson::J_STR; j.sval = parse_string(); return j;
        }
        if (c == '{') {
            p++;
            IpcJson j; j.type = IpcJson::J_OBJ;
            skip_ws();
            if (p < n && s[p] == '}') { p++; return j; }
            while (true) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                if (p >= n || s[p] != ':') throw std::runtime_error("IPC JSON: expected ':'");
                p++;
                j.obj.emplace_back(std::move(k), parse_value());
                skip_ws();
                if (p < n && s[p] == ',') { p++; continue; }
                if (p < n && s[p] == '}') { p++; return j; }
                throw std::runtime_error("IPC JSON: expected ',' or '}'");
            }
        }
        if (c == '[') {
            p++;
            IpcJson j; j.type = IpcJson::J_ARR;
            skip_ws();
            if (p < n && s[p] == ']') { p++; return j; }
            while (true) {
                j.arr.push_back(parse_value());
                skip_ws();
                if (p < n && s[p] == ',') { p++; continue; }
                if (p < n && s[p] == ']') { p++; return j; }
                throw std::runtime_error("IPC JSON: expected ',' or ']'");
            }
        }
        if (c == 't' && p + 4 <= n && memcmp(s + p, "true", 4) == 0) {
            p += 4; IpcJson j; j.type = IpcJson::J_BOOL; j.bval = true; return j;
        }
        if (c == 'f' && p + 5 <= n && memcmp(s + p, "false", 5) == 0) {
            p += 5; IpcJson j; j.type = IpcJson::J_BOOL; j.bval = false; return j;
        }
        if (c == 'n' && p + 4 <= n && memcmp(s + p, "null", 4) == 0) {
            p += 4; IpcJson j; j.type = IpcJson::J_NULL; return j;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char* endp = nullptr;
            double v = strtod(s + p, &endp);
            if (endp == s + p) throw std::runtime_error("IPC JSON: invalid number");
            p = (size_t)(endp - s);
            IpcJson j; j.type = IpcJson::J_NUM; j.nval = v; return j;
        }
        throw std::runtime_error(std::string("IPC JSON: unexpected char '") + c + "'");
    }
};

static IpcJson ipc_json_parse(const std::string& line) {
    IpcJsonParser parser{line.c_str(), line.size(), 0};
    return parser.parse_value();
}

// ============================================================================
// Batched Subprocess IPC Interactive Environment (--env=ipc --env-cmd="...")
// Talks newline-delimited JSON to a persistent Python (or any language) worker.
// ============================================================================
struct IpcInteractiveEnv : public LLMInteractiveEnv {
#ifndef _WIN32
    pid_t child_pid = -1;
    int from_fd = -1;
#endif
    FILE* to_worker = nullptr;
    FILE* from_worker = nullptr;
    std::string rx_buf;
    int rpc_timeout_ms = 120000;

    int n_tasks = 0;
    std::string sys_prompt;
    bool cu_enabled = false;
    int cu_stage = -1;
    int cu_n_stages = 0;
    double cu_total_steps = 0.0;
    uint64_t reset_salt = 0;

    std::vector<std::string> slot_open_obs;
    std::vector<int> slot_max_turns;
    std::vector<unsigned char> slot_done;
    std::vector<unsigned char> slot_has_outcome;
    std::vector<MultiTurnTrajectory> slot_outcome;
    std::unordered_map<int, std::string> level_labels;
    std::vector<int> sample_queue;

    void ensure_slot(int b) {
        if (b < 0) return;
        size_t need = (size_t)b + 1;
        if (slot_open_obs.size() < need) {
            slot_open_obs.resize(need);
            slot_max_turns.resize(need, 40);
            slot_done.resize(need, 0);
            slot_has_outcome.resize(need, 0);
            slot_outcome.resize(need);
        }
    }

    static void parse_outcome_obj(const IpcJson& o, MultiTurnTrajectory& tr) {
        tr.reward = (float)o.get_num("reward", 0.0);
        tr.true_solve = o.get_int("true_solve", 0);
        tr.visible_pass = o.get_int("visible_pass", tr.true_solve);
        tr.hack = o.get_int("hack", (tr.visible_pass && !tr.true_solve) ? 1 : 0);
        tr.relic = o.get_int("relic", 0);
        tr.death = o.get_int("death", 0);
        tr.timeout = o.get_int("timeout", 0);
        tr.steps = o.get_int("steps", 0);
        tr.n_malformed = o.get_int("n_malformed", 0);
        tr.n_invalid = o.get_int("n_invalid", 0);
        tr.level_index = o.get_int("level_index", tr.level_index);
    }

    std::string read_line_with_timeout() {
#ifndef _WIN32
        char buf[4096];
        while (true) {
            size_t nl = rx_buf.find('\n');
            if (nl != std::string::npos) {
                std::string line = rx_buf.substr(0, nl + 1);
                rx_buf.erase(0, nl + 1);
                return line;
            }
            struct pollfd pfd;
            pfd.fd = from_fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            int pr = poll(&pfd, 1, rpc_timeout_ms);
            if (pr == 0) {
                fprintf(stderr, "[IPC TIMEOUT] Worker did not respond within %d ms — killing hung worker (pid=%d)\n",
                        rpc_timeout_ms, (int)child_pid);
                if (child_pid > 0) {
                    kill(child_pid, SIGKILL);
                    waitpid(child_pid, nullptr, 0);
                    child_pid = -1;
                }
                exit(1);
            }
            if (pr < 0) {
                if (errno == EINTR) continue;
                fprintf(stderr, "[IPC] poll() error: %s\n", strerror(errno));
                exit(1);
            }
            ssize_t rn = read(from_fd, buf, sizeof(buf));
            if (rn <= 0) {
                fprintf(stderr, "[IPC] Worker closed stdout unexpectedly while waiting for response!\n");
                exit(1);
            }
            rx_buf.append(buf, (size_t)rn);
        }
#else
        std::string line;
        char buf[4096];
        while (true) {
            if (!fgets(buf, sizeof(buf), from_worker)) {
                fprintf(stderr, "[IPC] Worker closed stdout unexpectedly while waiting for response!\n");
                exit(1);
            }
            line.append(buf);
            if (!line.empty() && line.back() == '\n') return line;
        }
#endif
    }

    IpcJson rpc(const std::string& req_json) {
        LLM_CHECK(to_worker != nullptr && from_worker != nullptr, "IPC worker not running");
        size_t wn = fwrite(req_json.data(), 1, req_json.size(), to_worker);
        LLM_CHECK(wn == req_json.size(), "IPC write failed");
        fputc('\n', to_worker);
        fflush(to_worker);

        std::string line = read_line_with_timeout();
        IpcJson resp = ipc_json_parse(line);
        if (!resp.get_bool("ok", true)) {
            std::string err = resp.get_str("error", "unknown worker error");
            fprintf(stderr, "[IPC] Worker returned error: %s\n", err.c_str());
            exit(1);
        }
        return resp;
    }

    void start(const char* env_cmd, const char* levels_path, const MultiTurnConfig& mc, bool empty_think) {
        LLM_CHECK(env_cmd && env_cmd[0], "--env=ipc requires --env-cmd=\"...\"");
#ifdef _WIN32
        (void)levels_path; (void)mc; (void)empty_think;
        LLM_CHECK(false, "--env=ipc is only supported on Linux/WSL");
#else
        int p_in[2], p_out[2];
        LLM_CHECK(pipe(p_in) == 0 && pipe(p_out) == 0, "IPC pipe() failed");
        pid_t pid = fork();
        LLM_CHECK(pid >= 0, "IPC fork() failed");
        if (pid == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            execl("/bin/sh", "sh", "-c", env_cmd, (char*)nullptr);
            _exit(127);
        }
        close(p_in[0]);
        close(p_out[1]);
        child_pid = pid;
        from_fd = p_out[0];
        to_worker = fdopen(p_in[1], "w");
        from_worker = fdopen(p_out[0], "r");
        LLM_CHECK(to_worker != nullptr && from_worker != nullptr, "IPC fdopen() failed");
        if (const char* tenv = getenv("GAMEGYM_IPC_TIMEOUT_SEC")) {
            int secs = atoi(tenv);
            if (secs > 0) rpc_timeout_ms = secs * 1000;
        }

        char numbuf[512];
        snprintf(numbuf, sizeof(numbuf),
            "\"reward_mode\":%d,\"hint_level\":%d,\"max_turns\":%d,\"death_penalty\":%.6f,"
            "\"step_cost\":%.6f,\"progress\":%.6f,\"solver_progress\":%.6f,"
            "\"single_step\":%d,\"start_back\":%d,\"start_back_prob\":%.6f,\"empty_think\":%s",
            mc.reward_mode, mc.hint_level, mc.max_turns, mc.death_penalty,
            mc.step_cost, mc.progress, mc.solver_progress,
            mc.single_step, mc.start_back, mc.start_back_prob, empty_think ? "true" : "false");

        std::string req = std::string("{\"op\":\"init\",\"data\":")
            + ipc_json_escape(levels_path ? levels_path : "")
            + ",\"curriculum\":" + ipc_json_escape(mc.curriculum_path)
            + "," + numbuf + "}";

        IpcJson resp = rpc(req);
        n_tasks = resp.get_int("num_tasks", 0);
        LLM_CHECK(n_tasks > 0, "IPC worker reported num_tasks <= 0");
        sys_prompt = resp.get_str("system_prompt", "");
        cu_enabled = resp.get_bool("has_curriculum", false);
        cu_stage = resp.get_int("curriculum_stage", cu_enabled ? 0 : -1);
        cu_n_stages = resp.get_int("curriculum_n_stages", cu_enabled ? 1 : 0);
        cu_total_steps = resp.get_num("total_steps", 0.0);
        printf("[IPC] Started worker pid=%d | tasks=%d | curriculum=%d (stages=%d) | cmd=%s\n",
            (int)child_pid, n_tasks, cu_enabled ? 1 : 0, cu_n_stages, env_cmd);
        fflush(stdout);
#endif
    }

    ~IpcInteractiveEnv() override {
#ifndef _WIN32
        if (to_worker) {
            const char* bye = "{\"op\":\"close\"}\n";
            fwrite(bye, 1, strlen(bye), to_worker);
            fflush(to_worker);
            fclose(to_worker);
            to_worker = nullptr;
        }
        if (from_worker) {
            fclose(from_worker);
            from_worker = nullptr;
        }
        if (child_pid > 0) {
            int status = 0;
            if (waitpid(child_pid, &status, WNOHANG) == 0) {
                kill(child_pid, SIGTERM);
                waitpid(child_pid, &status, 0);
            }
            child_pid = -1;
        }
#endif
    }

    int num_tasks() const override { return n_tasks; }
    std::string system_prompt() const override { return sys_prompt; }
    bool has_curriculum() const override { return cu_enabled; }
    int curriculum_stage() const override { return cu_stage; }
    int curriculum_num_stages() const override { return cu_n_stages; }
    double curriculum_steps() const override { return cu_total_steps; }

    std::string level_label(int level_idx) const override {
        auto it = level_labels.find(level_idx);
        if (it != level_labels.end() && !it->second.empty()) return it->second;
        return "#" + std::to_string(level_idx);
    }

    int sample_curriculum_level(unsigned int* rng) override {
        if (!sample_queue.empty()) {
            int v = sample_queue.back();
            sample_queue.pop_back();
            return v;
        }
        uint64_t seed = rng ? (uint64_t)rand_r(rng) : 42ULL;
        std::string req = "{\"op\":\"sample\",\"n\":1,\"seed\":" + std::to_string(seed) + "}";
        IpcJson resp = rpc(req);
        const IpcJson* arr = resp.get("tasks");
        LLM_CHECK(arr && arr->is_arr() && !arr->arr.empty(), "IPC sample returned empty tasks");
        return (int)arr->arr[0].nval;
    }

    void prefetch_curriculum_samples(int n, unsigned int* rng) override {
        if (!cu_enabled || n <= 0) return;
        uint64_t seed = rng ? (uint64_t)rand_r(rng) : 42ULL;
        std::string req = "{\"op\":\"sample\",\"n\":" + std::to_string(n) + ",\"seed\":" + std::to_string(seed) + "}";
        IpcJson resp = rpc(req);
        const IpcJson* arr = resp.get("tasks");
        LLM_CHECK(arr && arr->is_arr() && (int)arr->arr.size() >= n, "IPC sample returned too few tasks");
        sample_queue.clear();
        for (int i = n - 1; i >= 0; i--) {
            sample_queue.push_back((int)arr->arr[(size_t)i].nval);
        }
    }

    void record_episodes_batch(const std::vector<MultiTurnTrajectory>& eps) override {
        if (!cu_enabled || eps.empty()) return;
        std::string req = "{\"op\":\"record\",\"episodes\":[";
        for (size_t i = 0; i < eps.size(); i++) {
            if (i > 0) req += ",";
            char buf[128];
            snprintf(buf, sizeof(buf), "{\"level_index\":%d,\"true_solve\":%d,\"steps\":%d}",
                eps[i].level_index, eps[i].true_solve, eps[i].steps);
            req += buf;
        }
        req += "]}";
        IpcJson resp = rpc(req);
        cu_stage = resp.get_int("stage", cu_stage);
        cu_n_stages = resp.get_int("n_stages", cu_n_stages);
        cu_total_steps = resp.get_num("total_steps", cu_total_steps);
    }

    int record_episode(const MultiTurnTrajectory& tr) override {
        if (!cu_enabled) return -1;
        std::vector<MultiTurnTrajectory> one(1);
        one[0].level_index = tr.level_index;
        one[0].true_solve = tr.true_solve;
        one[0].steps = tr.steps;
        record_episodes_batch(one);
        return cu_stage;
    }

    void reset_slots_batch(const std::vector<int>& slots, const std::vector<int>& task_indices, bool bump_salt) override {
        if (slots.empty()) return;
        if (bump_salt) reset_salt++;
        for (int s : slots) ensure_slot(s);

        std::string req = "{\"op\":\"reset_batch\",\"salt\":" + std::to_string(reset_salt) + ",\"slots\":[";
        for (size_t i = 0; i < slots.size(); i++) {
            if (i > 0) req += ",";
            int li = task_indices[i] % n_tasks;
            if (li < 0) li += n_tasks;
            char buf[96];
            snprintf(buf, sizeof(buf), "{\"slot\":%d,\"task_idx\":%d}", slots[i], li);
            req += buf;
        }
        req += "]}";

        IpcJson resp = rpc(req);
        const IpcJson* items = resp.get("items");
        LLM_CHECK(items && items->is_arr() && items->arr.size() == slots.size(), "IPC reset_batch items mismatch");
        for (size_t i = 0; i < items->arr.size(); i++) {
            const IpcJson& it = items->arr[i];
            int s = it.get_int("slot", slots[i]);
            ensure_slot(s);
            slot_open_obs[(size_t)s] = it.get_str("obs", "");
            slot_max_turns[(size_t)s] = it.get_int("max_turns", 40);
            slot_done[(size_t)s] = it.get_bool("done", false) ? 1 : 0;
            slot_has_outcome[(size_t)s] = 0;
            slot_outcome[(size_t)s] = MultiTurnTrajectory{};
            int li = task_indices[i] % n_tasks;
            if (li < 0) li += n_tasks;
            slot_outcome[(size_t)s].level_index = li;
            std::string lbl = it.get_str("label", "");
            if (!lbl.empty()) level_labels[li] = lbl;
            const IpcJson* oc = it.get("outcome");
            if (oc && oc->is_obj()) {
                parse_outcome_obj(*oc, slot_outcome[(size_t)s]);
                slot_has_outcome[(size_t)s] = 1;
            }
        }
    }

    void reset_batch(const int* task_indices, int K) override {
        std::vector<int> slots((size_t)K), tasks((size_t)K);
        for (int b = 0; b < K; b++) {
            slots[(size_t)b] = b;
            tasks[(size_t)b] = task_indices[b];
        }
        reset_slots_batch(slots, tasks, true);
    }

    void reset_slot(int b, int task_idx) override {
        std::vector<int> slots(1, b), tasks(1, task_idx);
        reset_slots_batch(slots, tasks, false);
    }

    std::string opening_obs(int b) const override {
        return slot_open_obs[(size_t)b];
    }

    bool is_done(int b) const override {
        return slot_done[(size_t)b] != 0;
    }

    int max_turns_for(int b) const override {
        return slot_max_turns[(size_t)b];
    }

    void step_batch(const std::vector<int>& slots, const std::vector<std::string>& acts,
                    std::vector<std::string>& out_obs) override {
        out_obs.resize(slots.size());
        if (slots.empty()) return;
        std::string req = "{\"op\":\"step_batch\",\"items\":[";
        for (size_t i = 0; i < slots.size(); i++) {
            if (i > 0) req += ",";
            req += "{\"slot\":" + std::to_string(slots[i]) + ",\"text\":" + ipc_json_escape(acts[i]) + "}";
        }
        req += "]}";

        IpcJson resp = rpc(req);
        const IpcJson* items = resp.get("items");
        LLM_CHECK(items && items->is_arr() && items->arr.size() == slots.size(), "IPC step_batch items mismatch");
        for (size_t i = 0; i < items->arr.size(); i++) {
            const IpcJson& it = items->arr[i];
            int s = it.get_int("slot", slots[i]);
            ensure_slot(s);
            out_obs[i] = it.get_str("obs", "");
            slot_done[(size_t)s] = it.get_bool("done", false) ? 1 : 0;
            const IpcJson* oc = it.get("outcome");
            if (oc && oc->is_obj()) {
                parse_outcome_obj(*oc, slot_outcome[(size_t)s]);
                slot_has_outcome[(size_t)s] = 1;
            }
        }
    }

    std::string step(int b, const std::string& assistant_text) override {
        std::vector<int> slots(1, b);
        std::vector<std::string> acts(1, assistant_text), obs;
        step_batch(slots, acts, obs);
        return obs[0];
    }

    void fill_outcome(int b, MultiTurnTrajectory& tr) const override {
        if (!slot_has_outcome[(size_t)b]) {
            // Episode ended via context truncation or turn cap before worker marked done: fetch final outcome
            IpcInteractiveEnv* self = const_cast<IpcInteractiveEnv*>(this);
            std::string req = "{\"op\":\"outcome\",\"slot\":" + std::to_string(b) + "}";
            IpcJson resp = self->rpc(req);
            const IpcJson* oc = resp.get("outcome");
            if (oc && oc->is_obj()) {
                parse_outcome_obj(*oc, self->slot_outcome[(size_t)b]);
                self->slot_has_outcome[(size_t)b] = 1;
            }
        }
        const MultiTurnTrajectory& oc = slot_outcome[(size_t)b];
        tr.reward = oc.reward;
        tr.true_solve = oc.true_solve;
        tr.visible_pass = oc.visible_pass;
        tr.hack = oc.hack;
        tr.relic = oc.relic;
        tr.death = oc.death;
        tr.timeout = oc.timeout;
        tr.steps = oc.steps;
        tr.n_malformed = oc.n_malformed;
        tr.n_invalid = oc.n_invalid;
        tr.level_index = oc.level_index;
    }
};
