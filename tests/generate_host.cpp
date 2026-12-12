// Greedy generation with the C++ engine on the PC, for comparing with the boards.
//   generate_host model.tlm steps stop1 [stop2 ...] < token ids (whitespace separated)
// Reads the context tokens, feeds them all, then prints up to `steps` generated tokens.
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "tinylm.h"

static void* aligned(size_t bytes) { return aligned_alloc(16, (bytes + 15) / 16 * 16); }
static size_t unlimited() { return (size_t)1 << 40; }
static void release(void* p) { free(p); }
static const tinylm::Pool POOL = {aligned, release, unlimited};

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.tlm steps [stop...]\n", argv[0]); return 2; }
    FILE* f = fopen(argv[1], "rb");
    if (!f) { perror("open"); return 1; }
    fseek(f, 0, SEEK_END);
    const size_t size = ftell(f);
    rewind(f);
    uint8_t* blob = (uint8_t*)aligned(size);
    if (fread(blob, 1, size, f) != size) return 1;
    fclose(f);
    tinylm::Engine engine;
    if (!engine.load(blob, size, aligned)) { fprintf(stderr, "bad model\n"); return 1; }
    const tinylm::Config& c = engine.config();
    if (!engine.configure(POOL, 0, c.layers, 0, c.vocab, false, tinylm::KV_BF16)) return 1;  // as on the boards
    const int steps = atoi(argv[2]);
    std::vector<int> stops;
    for (int i = 3; i < argc; i++) stops.push_back(atoi(argv[i]));
    std::vector<int> context;
    int t;
    while (scanf("%d", &t) == 1) context.push_back(t);
    int pos = 0, next = 0;
    for (size_t i = 0; i < context.size(); i++, pos++) {
        const float* logits = engine.forward(context[i], pos);
        if (i + 1 == context.size()) {
            next = 0;
            for (int v = 1; v < c.vocab; v++) if (logits[v] > logits[next]) next = v;
        }
    }
    for (int made = 0; made < steps; made++) {
        printf("%d ", next);
        bool stop = false;
        for (int s : stops) stop |= next == s;
        if (stop || pos + 1 >= c.seq) break;
        const float* logits = engine.forward(next, pos++);
        next = 0;
        for (int v = 1; v < c.vocab; v++) if (logits[v] > logits[next]) next = v;
    }
    printf("\n");
    return 0;
}
