"""Chat with uLM-28M running on two ESP32-S3 boards.

Flash firmware/chat (coordinator and worker) and the two model files first, then run
(needs pyserial and tokenizers):

  python3 -I python/chat.py <coordinator serial port> [--tokenizer FILE] [--len N]

Type a message and press Enter. Commands: /new  (new conversation), /len N  (reply length),
/quit. Replies stream in as the boards produce them, a little over one token per second.
"""
import argparse
import sys
import time
from pathlib import Path

import serial
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
SYSTEM = "You are a helpful assistant"


def wait_ready(link, seconds=120):
    print("Waiting for the boards...", flush=True)
    end, asked = time.time() + seconds, 0
    while time.time() < end:
        if time.time() - asked > 3:  # in case the boards were ready before we connected
            link.write(b"STATUS\n")
            asked = time.time()
        line = link.readline().decode(errors="replace").strip()
        if line.startswith("READY"):
            print(f"Boards ready ({line[6:]})\n")
            return True
        if line:
            print("  board:", line)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port")
    ap.add_argument("--tokenizer", default=str(ROOT / "downloads" / "ulm-28m" / "tokenizer.json"))
    ap.add_argument("--len", type=int, default=80, dest="length")
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    end_id, eos_id = tok.token_to_id("<|im_end|>"), 2
    link = serial.Serial(args.port, 115200, timeout=1, dsrdtr=False, rtscts=False)
    link.dtr = link.rts = False  # asserted lines can hold the board in reset
    if not wait_ready(link):
        sys.exit("The boards did not report ready.")

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    first, pending, length = True, None, args.length
    # the boards read the system prompt once and keep it, so a conversation starts faster
    link.write(f"PRE {' '.join(map(str, encode(f'<|im_start|>system{chr(10)}{SYSTEM}<|im_end|>{chr(10)}')))}\n".encode())
    deadline = time.time() + 120
    while time.time() < deadline:
        line = link.readline().decode(errors="replace").strip()
        if line.startswith("OK"):
            break
        if line.startswith("FAIL"):
            sys.exit("Board error: " + line)
    while True:
        try:
            message = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message == "/quit":
            break
        if message == "/new":
            link.write(b"NEW\n")
            first, pending = True, None
            print("(new conversation)")
            continue
        if message.startswith("/len "):
            length = max(1, min(400, int(message[5:]))) if message[5:].strip().isdigit() else length
            continue
        if not message:
            continue
        if first:
            ids = encode(f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n")
        else:
            # the board does not feed back the last token it produced: send it first
            ids = [pending] + ([] if pending == end_id else [end_id]) + encode(
                f"\n<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n")
        link.reset_input_buffer()
        link.write(f"GEN {length} 2 {end_id} {eos_id} {' '.join(map(str, ids))}\n".encode())
        started = time.time()
        reply, shown = [], 0
        print("bot> ", end="", flush=True)
        deadline = time.time() + 600
        while time.time() < deadline:
            line = link.readline().decode(errors="replace").strip()
            if not line:
                continue
            fields = line.split(",")
            if fields[0] == "T":
                token = int(fields[1])
                if token in (end_id, eos_id):
                    continue
                reply.append(token)
                text = tok.decode(reply)
                if not text.endswith("�"):  # wait for a complete character
                    print(text[shown:], end="", flush=True)
                    shown = len(text)
            elif fields[0] == "END":
                stats = dict(f.split("=") for f in fields[1:])
                pending, first = int(stats["pending"]), False
                print(f"\n[{stats['tokens']} tokens, {stats['tokens_per_s']} tokens/s after "
                      f"{stats['prefill_s']} s reading {stats['prefill_tokens']} prompt tokens, "
                      f"{stats['retransmits']} resends, {time.time() - started:.0f} s in all]\n")
                break
            elif fields[0] == "FAIL":
                print(f"\nBoard error: {fields[1]}\n")
                first, pending = True, None
                break
        else:
            print("\nNo reply from the boards.")


if __name__ == "__main__":
    main()
