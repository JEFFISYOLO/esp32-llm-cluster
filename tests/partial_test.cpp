// Two engines loaded from partial model files (the share of each board) must together
// give logits bit-identical to one engine holding the whole model.
//   partial_test full.tlm front.tlm back.tlm
// front: the first layers and the embedding table; back: the other layers, no embedding.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "prompts.h"
#include "tinylm.h"

static void* aligned(size_t bytes) { return aligned_alloc(16, (bytes + 15) / 16 * 16); }
static size_t budget = 0;
static void* pool_alloc(size_t bytes) { return aligned(bytes); }
static void pool_release(void* p) { free(p); }
static size_t pool_available() { return budget; }
static const tinylm::Pool POOL = {pool_alloc, pool_release, pool_available};

static uint8_t* read_file(const char* path, size_t* size) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    *size = ftell(f);
    rewind(f);
    uint8_t* blob = (uint8_t*)aligned(*size);
    if (!blob || fread(blob, 1, *size, f) != *size) { fprintf(stderr, "read failed\n"); exit(1); }
    fclose(f);
    return blob;
}

#define CHECK(cond, message) do { if (!(cond)) { fprintf(stderr, "FAILED: %s\n", message); return 1; } } while (0)

int main(int argc, char** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s full.tlm front.tlm back.tlm\n", argv[0]); return 2; }
    size_t sizes[3];
    uint8_t* blobs[3];
    for (int i = 0; i < 3; i++) blobs[i] = read_file(argv[i + 1], &sizes[i]);
    tinylm::Engine whole, front, back;
    CHECK(whole.load(blobs[0], sizes[0], aligned), "load full");
    CHECK(front.load(blobs[1], sizes[1], aligned), "load front");
    CHECK(back.load(blobs[2], sizes[2], aligned), "load back");
    const tinylm::Config& c = whole.config();
    const int split = front.stored_last();
    CHECK(front.stored_first() == 0 && back.stored_first() == split && back.stored_last() == c.layers,
          "layer ranges do not meet");
    CHECK(front.has_embedding() && !back.has_embedding(), "embedding placement");

    // an engine must refuse work it holds no weights for
    CHECK(!front.configure(POOL, split, c.layers, 0, 0, false), "front accepted layers it lacks");
    CHECK(!back.configure(POOL, 0, split, 0, 0, false), "back accepted layers it lacks");
    CHECK(!back.configure(POOL, split, c.layers, 0, c.vocab, false), "back accepted output rows");
    // a truncated file must be rejected
    tinylm::Engine broken;
    CHECK(!broken.load(blobs[1], sizes[1] / 2, aligned), "truncated front file accepted");

    CHECK(whole.configure(POOL, 0, c.layers, 0, c.vocab, false), "configure full");
    CHECK(front.configure(POOL, 0, split, 0, c.vocab, false), "configure front");
    CHECK(back.configure(POOL, split, c.layers, 0, 0, false), "configure back");

    const int steps = CASE_LEN[1] < 30 ? CASE_LEN[1] : 30;
    for (int pos = 0; pos < steps; pos++) {
        const int token = CASE_TOKENS[1][pos];
        const float* want = whole.forward(token, pos);
        front.embed(token);
        front.run_layers(0, split, pos);
        memcpy(back.hidden(), front.hidden(), c.dim * sizeof(float));
        back.run_layers(split, c.layers, pos);
        memcpy(front.hidden(), back.hidden(), c.dim * sizeof(float));
        const float* got = front.head();  // the front board also scores the output
        if (memcmp(want, got, c.vocab * sizeof(float))) {
            fprintf(stderr, "FAILED: logits differ at position %d\n", pos);
            return 1;
        }
    }
    printf("partial files: %d steps bit-identical (front %zu bytes, back %zu bytes, full %zu bytes)\n",
           steps, sizes[1], sizes[2], sizes[0]);
    return 0;
}
