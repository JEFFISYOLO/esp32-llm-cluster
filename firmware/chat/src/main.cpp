// Chat with a Transformer split across two ESP32-S3 boards over ESP-NOW.
//
//   coordinator: embeds tokens, runs layers [0, split), scores the output, talks to the PC
//   worker:      runs layers [split, end)
//
// Per token: coordinator -> worker (hidden vector), worker -> coordinator (final hidden
// vector). While the prompt is being read, no output is needed, so the worker only
// acknowledges and the coordinator skips the output step.
//
// PC commands (one line each, over USB serial):
//   STATUS                                repeat the READY line
//   CHK <ids...>                          predict after every token: C,<top>,<score> lines, CEND
//   PRE <ids...>                          read the system prompt once; NEW returns to just after it
//   NEW                                   start a new conversation
//   a '!' byte while generating            stop early
//   GEN <steps> <nstop> <stop...> <ids...> feed the tokens, then generate up to <steps> tokens,
//                                          stopping at any stop token
// Replies: T,<token>,<microseconds>  per generated token, then
//          END,tokens=..,tokens_per_s=..,prefill_tokens=..,prefill_s=..,retransmits=..,pending=<token>
// The last generated token is not fed back; the PC sends it first in the next GEN.
#include <Arduino.h>
#include <WiFi.h>
#include <esp_heap_caps.h>
#include <esp_now.h>
#include <esp_partition.h>
#include <esp_timer.h>
#include <esp_wifi.h>

#include "protocol.h"
#include "tinylm.h"

static const uint8_t CHANNEL = 1;
static const wifi_phy_rate_t RATE = WIFI_PHY_RATE_24M;
static const uint16_t NO_OUTPUT = 0x8000;  // set in a request's position while reading the prompt

static void fail(const char* why) {
    for (;;) {
        Serial.printf("ERROR,%s\n", why);
        delay(3000);
    }
}

// ---- two-core row splitting -------------------------------------------------
static const int PARALLEL_MIN_WEIGHTS = 8192;
static tinylm::RowFn job_fn;
static void* job_ctx;
static int job_first, job_last;
static TaskHandle_t main_task, helper_task;

static void helper(void*) {
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        job_fn(job_ctx, job_first, job_last);
        xTaskNotifyGive(main_task);
    }
}

static void parallel_for(int rows, int stride, tinylm::RowFn fn, void* ctx) {
    if (rows * stride < PARALLEL_MIN_WEIGHTS) {
        fn(ctx, 0, rows);
        return;
    }
    job_fn = fn;
    job_ctx = ctx;
    job_first = rows / 2;
    job_last = rows;
    xTaskNotifyGive(helper_task);
    fn(ctx, 0, rows / 2);
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
}

// ---- model ------------------------------------------------------------------
static const size_t PSRAM_RESERVE = 64 * 1024;

static void* psram_alloc(size_t bytes) { return heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_SPIRAM); }
static void psram_release(void* p) { heap_caps_free(p); }
static size_t psram_available() {
    const size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM);
    return largest > PSRAM_RESERVE ? largest - PSRAM_RESERVE : 0;
}
static const tinylm::Pool POOL = {psram_alloc, psram_release, psram_available};

static void* engine_alloc(size_t bytes) {  // small working vectors go to fast internal RAM
    if (bytes <= 8192) {
        void* p = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (p) return p;
    }
    return psram_alloc(bytes);
}

static tinylm::Engine engine;
static uint32_t model_bytes;

static void load_model() {
    const esp_partition_t* part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "model");
    if (!part || esp_partition_read(part, part->size - 4, &model_bytes, 4) != ESP_OK ||
        model_bytes == 0 || model_bytes > part->size - 4) fail("no model in flash");
    const void* mapped = nullptr;
    static spi_flash_mmap_handle_t handle;
    if (esp_partition_mmap(part, 0, model_bytes, SPI_FLASH_MMAP_DATA, &mapped, &handle) != ESP_OK)
        fail("cannot map model");
    if (!engine.load((const uint8_t*)mapped, model_bytes, engine_alloc, parallel_for))
        fail("engine load failed");
    if (engine.config().dim * sizeof(float) > wire::MAX_MESSAGE) fail("activation too large");
#if ROLE_COORDINATOR
    if (!engine.has_embedding() || engine.stored_first() != 0) fail("this board needs the front model file");
#else
    if (engine.has_embedding() || engine.stored_first() == 0) fail("this board needs the back model file");
#endif
}

static int argmax(const float* v, int first, int last) {
    int top = first;
    for (int i = first + 1; i < last; i++) if (v[i] > v[top]) top = i;
    return top;
}

// ---- radio ------------------------------------------------------------------
struct Packet { uint8_t mac[6]; uint16_t len; wire::Frame frame; };

static QueueHandle_t rx_queue;
static SemaphoreHandle_t tx_done;
static volatile bool tx_ok;
static const uint8_t BROADCAST[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

static void on_recv(const uint8_t* mac, const uint8_t* data, int len) {
    if (len < (int)wire::HEADER_BYTES || len > (int)sizeof(wire::Frame)) return;
    static Packet p;  // only the Wi-Fi task runs this callback
    memcpy(p.mac, mac, 6);
    p.len = len;
    memcpy(&p.frame, data, len);
    if (p.frame.magic == wire::MAGIC) xQueueSend(rx_queue, &p, 0);
}

static void on_sent(const uint8_t*, esp_now_send_status_t status) {
    tx_ok = status == ESP_NOW_SEND_SUCCESS;
    xSemaphoreGive(tx_done);
}

static void add_peer(const uint8_t* mac) {
    if (esp_now_is_peer_exist(mac)) return;
    esp_now_peer_info_t peer = {};
    memcpy(peer.peer_addr, mac, 6);
    peer.channel = CHANNEL;
    peer.ifidx = WIFI_IF_STA;
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
}

static bool send_frame(const uint8_t* mac, const wire::Frame& f, size_t payload) {
    xSemaphoreTake(tx_done, 0);
    if (esp_now_send(mac, (const uint8_t*)&f, wire::HEADER_BYTES + payload) != ESP_OK) return false;
    return xSemaphoreTake(tx_done, pdMS_TO_TICKS(100)) == pdTRUE && tx_ok;
}

// Sends a message as fragments; returns the number that were not acknowledged.
static int send_message(const uint8_t* mac, wire::Frame f, const void* data, size_t bytes) {
    int unacknowledged = 0;
    f.magic = wire::MAGIC;
    f.bytes = bytes;
    f.total = wire::fragments(bytes);
    for (int i = 0; i < f.total; i++) {
        const size_t n = wire::fragment_length(bytes, i);
        f.frag = i;
        memcpy(f.payload, (const uint8_t*)data + i * wire::FRAG_BYTES, n);
        if (!send_frame(mac, f, n)) unacknowledged++;
    }
    return unacknowledged;
}

static void start_radio() {
    rx_queue = xQueueCreate(24, sizeof(Packet));
    tx_done = xSemaphoreCreateBinary();
    WiFi.mode(WIFI_STA);
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(CHANNEL, WIFI_SECOND_CHAN_NONE));
    ESP_ERROR_CHECK(esp_now_init());
    esp_now_register_recv_cb(on_recv);
    esp_now_register_send_cb(on_sent);
    ESP_ERROR_CHECK(esp_wifi_config_espnow_rate(WIFI_IF_STA, RATE));
    add_peer(BROADCAST);
}

void setup() {
    Serial.setRxBufferSize(4096);
    Serial.begin(115200);
    delay(3000);
    main_task = xTaskGetCurrentTaskHandle();
    xTaskCreatePinnedToCore(helper, "helper", 4096, nullptr, 1, &helper_task, 1 - xPortGetCoreID());
    load_model();
    start_radio();
}

#if !ROLE_COORDINATOR
// ---- worker -----------------------------------------------------------------
static void reply_with(const uint8_t* mac, const wire::Frame& request, wire::Type type,
                       const void* data, size_t bytes) {
    wire::Frame r = {};
    r.type = type;
    r.session = request.session;
    r.id = request.id;
    send_message(mac, r, data, bytes);
}

void loop() {
    static Packet p;
    static wire::Reassembler message;
    static uint32_t session = 0, done_id = 0;
    static wire::Setup setup_now = {};
    static wire::Ready ready = {};
    static wire::Reply ack = {-1, 0, 0};
    static float final_hidden[wire::MAX_MESSAGE / sizeof(float)];
    if (xQueueReceive(rx_queue, &p, portMAX_DELAY) != pdTRUE) return;
    const wire::Frame& f = p.frame;
    const tinylm::Config& c = engine.config();
    const size_t hidden_bytes = c.dim * sizeof(float);

    if (f.type == wire::HELLO) {
        add_peer(p.mac);
        reply_with(p.mac, f, wire::HELLO_ACK, &model_bytes, sizeof(model_bytes));
        return;
    }
    if ((f.type != wire::CONFIG && f.type != wire::ACTIVATION) || !message.add(f, p.len)) return;
    if (f.session != session) {
        session = f.session;
        done_id = 0;
        ready = {};
    }
    if (f.id < done_id) return;  // stale request
    add_peer(p.mac);

    if (f.type == wire::CONFIG) {
        if (message.size() != sizeof(wire::Setup)) return;
        if (f.id > done_id) {
            memcpy(&setup_now, message.data(), sizeof(setup_now));
            ready.ok = engine.configure(POOL, setup_now.split, c.layers, 0, 0, true,
                                        (tinylm::KvFormat)setup_now.kv_format);
            ready.copied_bytes = engine.copied_bytes();
            ready.used_bytes = engine.used_bytes();
            done_id = f.id;
        }
        reply_with(p.mac, f, wire::READY, &ready, sizeof(ready));
        return;
    }

    const int pos = f.pos & ~NO_OUTPUT;
    const bool wants_output = !(f.pos & NO_OUTPUT);
    if (!ready.ok || message.size() != hidden_bytes || pos >= c.seq || f.split != setup_now.split) return;
    if (f.id > done_id) {
        memcpy(engine.hidden(), message.data(), hidden_bytes);
        engine.run_layers(setup_now.split, c.layers, pos);
        if (wants_output) memcpy(final_hidden, engine.hidden(), hidden_bytes);
        done_id = f.id;
    }  // else: our reply was lost, so send the stored one again
    if (wants_output) reply_with(p.mac, f, wire::HIDDEN, final_hidden, hidden_bytes);
    else reply_with(p.mac, f, wire::TOKEN, &ack, sizeof(ack));
}

#else
// ---- coordinator ------------------------------------------------------------
static const uint32_t REPLY_TIMEOUT_MS = 2500;  // longer than any worker computation
static const uint32_t CONFIG_TIMEOUT_MS = 20000;
static const int MAX_ATTEMPTS = 8;
static uint8_t peer[6];
static bool found = false, configured = false;
static uint32_t session, next_id;
static int position = 0;  // next position in the conversation
static int prefix_len = 0;  // positions holding the fixed system prompt (kept between conversations)
static char ready_line[200];
static float last_logit;  // score of the token returned by the latest step()

struct Inbox {  // what has arrived so far for the current request
    uint32_t id;
    bool has_hidden, has_ack, has_ready;
    float hidden[wire::MAX_MESSAGE / sizeof(float)];
    wire::Ready ready;
};
static Inbox inbox;
static int retransmits = 0;

static bool collect(const bool& wanted, uint32_t timeout_ms) {
    static Packet p;
    static wire::Reassembler message;
    const int64_t end = esp_timer_get_time() + timeout_ms * 1000LL;
    int64_t left;
    while (!wanted && (left = end - esp_timer_get_time()) > 0) {
        if (xQueueReceive(rx_queue, &p, pdMS_TO_TICKS(left / 1000 + 1)) != pdTRUE) continue;
        const wire::Frame& f = p.frame;
        if (f.session != session || f.id != inbox.id || !message.add(f, p.len)) continue;
        if (f.type == wire::TOKEN) inbox.has_ack = true;
        else if (f.type == wire::READY && message.size() == sizeof(inbox.ready)) {
            memcpy(&inbox.ready, message.data(), message.size());
            inbox.has_ready = true;
        } else if (f.type == wire::HIDDEN && message.size() == engine.config().dim * sizeof(float)) {
            memcpy(inbox.hidden, message.data(), message.size());
            inbox.has_hidden = true;
        }
    }
    return wanted;
}

static wire::Frame request(wire::Type type, int split, int pos) {
    wire::Frame f = {};
    f.type = type;
    f.split = split;
    f.session = session;
    f.id = ++next_id;
    f.pos = pos;
    inbox.id = f.id;
    inbox.has_hidden = inbox.has_ack = inbox.has_ready = false;
    return f;
}

// Sends the request again each time `wanted` fails to arrive in time.
static bool await(const bool& wanted, const wire::Frame& f, const void* data, size_t bytes,
                  uint32_t timeout_ms) {
    for (int attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
        if (collect(wanted, timeout_ms)) return true;
        retransmits++;
        send_message(peer, f, data, bytes);
    }
    return false;
}

static bool find_worker() {
    static Packet p;
    session = esp_random();
    next_id = 0;
    wire::Frame f = {};
    f.type = wire::HELLO;
    f.session = session;
    const uint8_t none = 0;
    send_message(BROADCAST, f, &none, 1);
    if (xQueueReceive(rx_queue, &p, pdMS_TO_TICKS(500)) != pdTRUE || p.frame.type != wire::HELLO_ACK ||
        p.frame.session != session) return false;
    memcpy(peer, p.mac, 6);
    add_peer(peer);
    found = true;
    return true;
}


static bool setup_pipeline() {
    const tinylm::Config& c = engine.config();
    const int split = engine.stored_last();
    if (!engine.configure(POOL, 0, split, 0, c.vocab, true, tinylm::KV_BF16)) {
        Serial.println("FAIL,model does not fit on the coordinator");
        return false;
    }
    const wire::Setup setup_now = {split, 0, tinylm::KV_BF16};
    const wire::Frame f = request(wire::CONFIG, split, 0);
    send_message(peer, f, &setup_now, sizeof(setup_now));
    if (!await(inbox.has_ready, f, &setup_now, sizeof(setup_now), CONFIG_TIMEOUT_MS) || !inbox.ready.ok) {
        Serial.println("FAIL,worker did not accept the configuration");
        found = false;
        return false;
    }
    snprintf(ready_line, sizeof(ready_line),
             "READY,layers_here=%d,layers_there=%d,vocab=%d,seq=%d,psram_here=%u/%u,psram_there=%u/%u",
             split, c.layers - split, c.vocab, c.seq, (unsigned)engine.copied_bytes(),
             (unsigned)engine.used_bytes(), (unsigned)inbox.ready.copied_bytes,
             (unsigned)inbox.ready.used_bytes);
    Serial.println(ready_line);
    configured = true;
    return true;
}

// Runs one token through both boards. Without `want_output` no next token is computed.
// Returns the next token, 0 if none was asked for, or -1 if the worker was lost.
static int step(int token, int pos, bool want_output) {
    const tinylm::Config& c = engine.config();
    static float sent[wire::MAX_MESSAGE / sizeof(float)];
    const size_t bytes = c.dim * sizeof(float);
    const int split = engine.stored_last();
    engine.embed(token);
    engine.run_layers(0, split, pos);
    memcpy(sent, engine.hidden(), bytes);  // kept for retransmission
    const wire::Frame f = request(wire::ACTIVATION, split, pos | (want_output ? 0 : NO_OUTPUT));
    send_message(peer, f, sent, bytes);
    if (!await(want_output ? inbox.has_hidden : inbox.has_ack, f, sent, bytes, REPLY_TIMEOUT_MS)) return -1;
    if (!want_output) return 0;
    memcpy(engine.hidden(), inbox.hidden, bytes);
    const float* logits = engine.head();
    const int top = argmax(logits, 0, c.vocab);
    last_logit = logits[top];
    return top;
}

static void generate(int steps, const int* stops, int nstops, const int* prompt, int length) {
    const tinylm::Config& c = engine.config();
    if (!configured && !(found || find_worker() ? setup_pipeline() : false)) {
        Serial.println("FAIL,worker board not found");
        return;
    }
    if (position + length >= c.seq) {
        Serial.println("FAIL,conversation too long: send NEW");
        return;
    }
    retransmits = 0;
    const int64_t t0 = esp_timer_get_time();
    int token = 0;
    for (int i = 0; i < length; i++) {  // read the prompt; only the last token needs an answer
        token = step(prompt[i], position, i == length - 1);
        if (token < 0) goto lost;
        position++;
        if (i % 8 == 7) delay(1);
    }
    {
        const int64_t t1 = esp_timer_get_time();
        int made = 0;
        int64_t last = t1;
        for (;;) {  // `token` is the model's next token, not yet fed back
            const int64_t now = esp_timer_get_time();
            Serial.printf("T,%d,%u\n", token, (unsigned)(now - last));
            last = now;
            made++;
            bool stop = false;
            for (int s = 0; s < nstops; s++) stop |= token == stops[s];
            while (Serial.available()) stop |= Serial.read() == '!';  // the PC asked us to stop
            if (stop || made >= steps || position + 1 >= c.seq) break;
            const int next = step(token, position, true);
            if (next < 0) goto lost;
            position++;
            token = next;
            delay(1);
        }
        const int64_t end = esp_timer_get_time();
        Serial.printf("END,tokens=%d,tokens_per_s=%.3f,prefill_tokens=%d,prefill_s=%.2f,retransmits=%d,pending=%d\n",
                      made, made > 1 ? (made - 1) * 1e6 / (double)(end - t1) : 0.0, length,
                      (t1 - t0) / 1e6, retransmits, token);
    }
    return;
lost:
    found = configured = false;
    prefix_len = 0;
    Serial.println("FAIL,lost the worker board");
}

void loop() {
    static char line[4096];
    static size_t used = 0;
    if (!configured) {
        if (!found && !find_worker()) {
            Serial.println("waiting for worker board...");
            return;
        }
        if (!setup_pipeline()) delay(1000);
        return;
    }
    while (Serial.available()) {
        const char ch = Serial.read();
        if (ch != '\n') {
            if (used < sizeof(line) - 1) line[used++] = ch;
            continue;
        }
        line[used] = 0;
        used = 0;
        if (!strncmp(line, "STATUS", 6)) {  // lets a program that connected late learn the state
            Serial.println(ready_line);
            continue;
        }
        if (!strncmp(line, "CHK", 3)) {  // CHK <ids...>: predict after every token (for testing)
            static int ids[512];
            int count = 0, value, n;
            const char* rest = line + 3;
            while (count < 512 && sscanf(rest, "%d%n", &value, &n) == 1) { ids[count++] = value; rest += n; }
            if (!configured || count == 0 || count >= engine.config().seq) {
                Serial.println("FAIL,not ready or bad input");
                continue;
            }
            position = 0;
            prefix_len = 0;  // CHK overwrites the kept system prompt: send PRE again afterwards
            for (int i = 0; i < count; i++, position++) {
                const int top = step(ids[i], position, true);
                if (top < 0) { found = configured = false; Serial.println("FAIL,lost the worker board"); break; }
                Serial.printf("C,%d,%.5f\n", top, last_logit);
            }
            if (configured) Serial.println("CEND");
            position = 0;
            continue;
        }
        if (!strncmp(line, "NEW", 3)) {  // new conversation: back to just after the system prompt
            position = prefix_len;
            Serial.println("OK");
            continue;
        }
        if (!strncmp(line, "PRE", 3)) {  // PRE <ids...>: read the system prompt once and keep it
            static int ids[128];
            int count = 0, value, n;
            const char* rest = line + 3;
            while (count < 128 && sscanf(rest, "%d%n", &value, &n) == 1) { ids[count++] = value; rest += n; }
            if (!configured || count == 0) {
                Serial.println("FAIL,not ready or bad input");
                continue;
            }
            position = prefix_len = 0;
            bool ok = true;
            for (int i = 0; i < count && ok; i++, position++) ok = step(ids[i], position, false) >= 0;
            if (!ok) { found = configured = false; Serial.println("FAIL,lost the worker board"); continue; }
            prefix_len = position;
            Serial.printf("OK,prefix=%d\n", prefix_len);
            continue;
        }
        static int prompt[512];
        int steps = 0, nstops = 0, length = 0, consumed = 0, stops[4];
        if (sscanf(line, "GEN %d %d%n", &steps, &nstops, &consumed) != 2 || nstops < 0 || nstops > 4 ||
            steps < 1) {
            Serial.println("FAIL,unknown command");
            continue;
        }
        const char* rest = line + consumed;
        int value, n;
        for (int i = 0; i < nstops && sscanf(rest, "%d%n", &value, &n) == 1; i++) { stops[i] = value; rest += n; }
        while (length < 512 && sscanf(rest, "%d%n", &value, &n) == 1) {
            if (value < 0 || value >= engine.config().vocab) break;
            prompt[length++] = value;
            rest += n;
        }
        if (length == 0) {
            Serial.println("FAIL,empty prompt");
            continue;
        }
        generate(steps, stops, nstops, prompt, length);
    }
    delay(5);
}
#endif
