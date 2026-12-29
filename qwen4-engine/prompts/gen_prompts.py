#!/usr/bin/env python3
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = os.path.join(ROOT, "prompts")

chat = [
    ("chat01", "Explain the difference between a mutex and a semaphore in plain language, with one concrete example for each."),
    ("chat02", "Write a short professional email declining a meeting but proposing two alternative times next week."),
    ("chat03", "Summarize the tradeoffs between B-trees and hash indexes for database storage engines."),
    ("chat04", "A user says their Linux laptop battery drains overnight while suspended. List likely causes and diagnostic steps."),
    ("chat05", "Compare TCP and UDP for a real-time multiplayer game. Which would you pick and why?"),
    ("chat06", "Give a step-by-step plan for debugging a memory leak in a long-running Python service."),
    ("chat07", "Explain what a CUDA warp is and why warp divergence hurts performance."),
    ("chat08", "Draft a concise README section describing how to build and run a CMake C++ project."),
]

code = [
    ("code01", "Write a C function `int is_prime(int n)` that returns 1 if n is prime and 0 otherwise. Include edge cases."),
    ("code02", "Write a Python function `def top_k(nums, k):` that returns the k largest numbers in descending order without using heapq.nlargest."),
    ("code03", "Write a Rust function `fn is_palindrome(s: &str) -> bool` that ignores ASCII case and non-alphanumeric chars."),
    ("code04", "Write a SQL query that returns, per customer, the customer_id and total order amount for orders placed in 2025, sorted by total descending, limited to 10."),
    ("code05", "Write a Bash script that takes a directory argument and prints the 10 largest regular files under it in human-readable form."),
    ("code06", "Implement a C++20 function `std::optional<int> parse_port(std::string_view s)` that validates a TCP port number [1,65535]."),
    ("code07", "Write a JavaScript function `debounce(fn, ms)` that returns a debounced version of fn."),
    ("code08", "Write a Go function `func MergeSorted(a, b []int) []int` that merges two sorted slices into one sorted slice."),
]

def write(name, items):
    p = os.path.join(out, name)
    with open(p, "w") as f:
        for k, v in items:
            f.write(json.dumps({"id": k, "prompt": v}, ensure_ascii=False) + "\n")
    print(p, len(items))

write("chat.jsonl", chat)
write("code.jsonl", code)

# single long-context filler prompt builder (deterministic)
base = "You are a helpful assistant. " 
# create prompts of roughly target token counts by repeating a numbered paragraph
def make_long(target_tokens, label):
    para = (f"[{label}] This is a benchmark paragraph about systems programming, GPU kernels, memory hierarchies, "
            "compiler optimizations, and performance measurement. We care about reproducible measurements and clear reports. ")
    # rough heuristic: 1 token ~ 4 chars
    reps = max(1, (target_tokens * 4) // len(para))
    text = (para * reps)[: target_tokens * 4]
    return text + "\n\nQuestion: Summarize the key theme of the text above in one sentence. Answer:"

for n in (8000, 32000, 128000):
    path = os.path.join(out, f"long_{n//1000}k.txt")
    with open(path, "w") as f:
        f.write(make_long(n, f"ctx{n}"))
    print(path, os.path.getsize(path))

# also one short chat prompt for TTFT/throughput microbench
with open(os.path.join(out, "short_chat.txt"), "w") as f:
    f.write("Explain what a GPU kernel is in three sentences.")
print("short_chat.txt")
