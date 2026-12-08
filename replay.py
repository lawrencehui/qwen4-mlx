"""Replay one saved chat request (from `serve` with QWEN4_MLX_DUMP_DIR set) and report whether the model gets
to a tool call.

    python replay.py REQUEST.json --url http://127.0.0.1:8080/v1 --runs 3 [--model NAME] [--max-tokens 8192]

Streams each run and prints, per run: whether a tool call arrived, thinking and text characters, tokens, seconds,
finish reason. A run that loops in its thinking shows no tool call, a large thinking count and finish "length".
Point --url at qwen4-mlx (either profile) or at Ollama's /v1 to compare engines on the same request.
"""
import argparse, json, time, urllib.request


def run(url, body, timeout):
    req = urllib.request.Request(f"{url}/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer local"})
    think = text = 0
    tool = False
    finish = None
    t0 = time.time()
    for line in urllib.request.urlopen(req, timeout=timeout):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        d = json.loads(line[6:])
        if "error" in d:
            return {"error": d["error"]}
        for c in d.get("choices", []):
            delta = c.get("delta", {})
            think += len(delta.get("reasoning") or delta.get("reasoning_content") or "")
            text += len(delta.get("content") or "")
            tool = tool or bool(delta.get("tool_calls"))
            finish = c.get("finish_reason") or finish
        if tool and finish:
            break
    return {"tool_call": tool, "thinking_chars": think, "text_chars": text, "seconds": round(time.time() - t0, 1),
            "finish": finish}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("request")
    p.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", help="override the request's model (Ollama needs its own name)")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--timeout", type=float, default=1800)
    a = p.parse_args()
    body = json.loads(open(a.request).read())
    body.update(stream=True, max_tokens=a.max_tokens)
    body.pop("max_completion_tokens", None)
    if a.model:
        body["model"] = a.model
    n = sum(len(json.dumps(m)) for m in body.get("messages", []))
    print(json.dumps({"request": a.request, "url": a.url, "messages": len(body.get("messages", [])),
                      "message_chars": n, "reasoning_effort": body.get("reasoning_effort"),
                      "chat_template_kwargs": body.get("chat_template_kwargs")}), flush=True)
    for i in range(a.runs):
        print(json.dumps({"run": i, **run(a.url, body, a.timeout)}), flush=True)


if __name__ == "__main__":
    main()
