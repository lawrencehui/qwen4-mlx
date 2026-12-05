"""Draw docs/decode.svg and docs/prefill.svg from the result files (no plotting library needed).

python docs/make_charts.py

Every number is read from results/: bench_profiles_z.json (stock mlx-lm and the two profiles, 2026-12-05 13:40,
wired limit set), final3_512.json and final3_4096.json (pipelined MTP, 2026-12-05 02:12, before the exactness
fixes and without the wired limit), final3_litert_*.log (LiteRT-LM, same window as final3).
"""
import json, pathlib, re

HERE = pathlib.Path(__file__).resolve().parent
R = HERE.parent / "results"
OURS, REF, TEXT, TEXT2, GRID = "#257de0", "#9c9c9c", "#191919", "#666666", "#e7e7e7"


def litert(n):
    t = (R / f"final3_litert_{n}.log").read_text()
    return (float(re.search(r"Prefill speed:\s*([\d.]+)", t).group(1)),
            float(re.search(r"Decode speed:\s*([\d.]+)", t).group(1)))


def data():
    prof = json.loads((R / "bench_profiles_z.json").read_text())["ctx"]
    out = {}
    for n in (512, 4096):
        p = prof[str(n)]
        mtp = json.loads((R / f"final3_{n}.json").read_text())["results"][str(n)]
        best = max(("pmtp2", "pmtp3"), key=lambda k: mtp[k]["summary"]["decode_tps"])
        lp, ld = litert(n)
        out[n] = {
            "decode": [("stock mlx-lm", p["stock"]["decode_tps"], REF), ("LiteRT-LM (Metal)", ld, REF),
                       ("port, exact profile", p["exact"]["decode_tps"], OURS),
                       ("port, fast profile", p["fast"]["decode_tps"], OURS),
                       (f"fast + MTP (block {best[-1]})*", mtp[best]["summary"]["decode_tps"], OURS)],
            "prefill": [("stock mlx-lm", p["stock"]["prefill_tps"], REF), ("LiteRT-LM (Metal)", lp, REF),
                        ("port, exact profile", p["exact"]["prefill_tps"], OURS),
                        ("port, fast profile", p["fast"]["prefill_tps"], OURS)],
        }
    return out


def svg(kind, d, title, unit, fmt):
    W, left, right, bar, gap, group_gap, top = 760, 190, 90, 18, 8, 34, 64
    rows = {n: d[n][kind] for n in (512, 4096)}
    vmax = max(v for n in rows for _, v, _ in rows[n])
    scale = (W - left - right) / vmax
    h = top + sum(len(r) * (bar + gap) for r in rows.values()) + group_gap * 2 + 40
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" '
         f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" aria-label="{title}">',
         f'<rect width="{W}" height="{h}" fill="#ffffff"/>',
         f'<text x="16" y="28" font-size="17" font-weight="600" fill="{TEXT}">{title}</text>',
         f'<text x="16" y="48" font-size="12" fill="{TEXT2}">{unit}; Qwen4-35B-A3B, M1 Max 64 GB, greedy, median of warm runs</text>']
    y = top
    for n, rs in rows.items():
        base = rs[0][1]
        o.append(f'<text x="16" y="{y + 12}" font-size="13" font-weight="600" fill="{TEXT}">{n}-token prompt</text>')
        y += 20
        for name, v, col in rs:
            w = max(4, v * scale)
            o.append(f'<text x="{left - 10}" y="{y + bar - 5}" font-size="12" text-anchor="end" fill="{TEXT}">{name}</text>')
            o.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="{bar}" rx="4" fill="{col}"/>')
            rel = "" if name == "stock mlx-lm" else f"  x{v / base:.2f}"
            o.append(f'<text x="{left + w + 6:.1f}" y="{y + bar - 5}" font-size="12" fill="{TEXT}">{fmt(v)}'
                     f'<tspan fill="{TEXT2}">{rel}</tspan></text>')
            y += bar + gap
        y += group_gap - 20
    o.append(f'<line x1="{left}" y1="{top - 8}" x2="{left}" y2="{y - group_gap + 12}" stroke="{GRID}"/>')
    o.append("</svg>")
    return "\n".join(o)


def main():
    d = data()
    (HERE / "decode.svg").write_text(svg("decode", d, "Decode speed", "tokens per second, higher is better",
                                         lambda v: f"{v:.1f}"))
    (HERE / "prefill.svg").write_text(svg("prefill", d, "Prefill speed", "prompt tokens per second, higher is better",
                                          lambda v: f"{v:.0f}"))
    for n in d:
        for k in ("decode", "prefill"):
            print(n, k, [(a, round(b, 1)) for a, b, _ in d[n][k]])


if __name__ == "__main__":
    main()
