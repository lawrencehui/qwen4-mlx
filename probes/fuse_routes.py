"""Stage F against the unfused projections, per fused weight and row count: where do the bits differ?

python probes/fuse_routes.py MODEL_DIR [--rows ...]

Stage F runs several projections of one input as one quantized matmul on the concatenated packed bytes. Per
output the sum is the same sum; which of mlx's kernels computes it (and so in which order) depends on the row
count M and on the number of outputs N, and N is what fusing changes. For each fused weight of the first layer of
each kind and each M: the fused matmul against the same op on each member's slice of the bytes (what unpatched
mlx-lm runs), elements that differ per member. exact_audit.py found the whole model bitwise in decode (M = 1) and
at M = 2 and not from M = 3 up (2026-12-05); this says which projections cause it.
"""
import argparse, pathlib, sys

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_tok  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 2, 3, 4, 5, 8, 12, 16, 17, 24, 32, 33, 48, 64, 65, 96,
                                                             128, 129, 192, 256, 257, 300, 512, 513, 700, 1024, 1025,
                                                             2048])
    a = ap.parse_args()
    model, tok = qwen4_tok.load(a.model)
    K.patch(model, F=True, R=False, C=False)
    gl = next(l for l in model.layers if l.layer_type == "linear_attention")
    al = next(l for l in model.layers if l.layer_type != "linear_attention")
    dense = [("gdn in (qkv|z|b|a)", gl.linear_attn._fused_in), ("attn (q|k|v|index)", al.self_attn._fused_qkvi),
             ("shared (gate|up)", gl.mlp.shared_expert._fused_gu)]
    for name, f in dense:
        N, Kin = f["w"].shape[0], f["w"].shape[1] * 32 // f["bits"]
        edges = [0] + f["offs"] + [N]
        print(f"\n{name}: outputs {[edges[i + 1] - edges[i] for i in range(len(edges) - 1)]}, inputs {Kin}, "
              f"{f['bits']}-bit group {f['gs']}", flush=True)
        for M in a.rows:
            mx.random.seed(M)
            x = mx.random.normal((1, M, Kin)).astype(mx.bfloat16)
            kw = dict(transpose=True, group_size=f["gs"], bits=f["bits"], mode=f["mode"])
            fused = mx.quantized_matmul(x, f["w"], f["s"], f["b"], **kw)
            cells = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                ref = mx.quantized_matmul(x, f["w"][lo:hi], f["s"][lo:hi], f["b"][lo:hi], **kw)
                bad = int((fused[..., lo:hi].view(mx.uint16) != ref.view(mx.uint16)).sum().item())
                cells.append("same" if not bad else f"{bad}/{ref.size}")
            print(f"  M {M:5d}: " + "  ".join(f"{c:>14s}" for c in cells), flush=True)
    sw = gl.mlp.switch_mlp
    f = sw._fused_gu
    E, H2, Kin = f["w"].shape[0], f["w"].shape[1], f["w"].shape[2] * 32 // f["bits"]
    H = H2 // 2
    print(f"\nexperts gate|up (gather_qmm): {E} experts, outputs [{H}, {H}], inputs {Kin}, {f['bits']}-bit group {f['gs']}",
          flush=True)
    for M in a.rows:
        mx.random.seed(M)
        x = mx.random.normal((1, M, Kin)).astype(mx.bfloat16)
        idx = mx.random.randint(0, E, (1, M, 8)).astype(mx.uint32)
        xe = mx.expand_dims(x, (-2, -3))
        do_sort = idx.size >= 64
        xi, ii, inv = (K.MOE._gather_sort(xe, idx) if do_sort else (xe, idx, None))
        kw = dict(rhs_indices=ii, transpose=True, group_size=f["gs"], bits=f["bits"], mode=f["mode"],
                  sorted_indices=do_sort)
        fused = mx.gather_qmm(xi, f["w"], f["s"], f["b"], **kw)
        cells = []
        for lo, hi in ((0, H), (H, H2)):
            ref = mx.gather_qmm(xi, f["w"][:, lo:hi], f["s"][:, lo:hi], f["b"][:, lo:hi], **kw)
            bad = int((fused[..., lo:hi].view(mx.uint16) != ref.view(mx.uint16)).sum().item())
            cells.append("same" if not bad else f"{bad}/{ref.size}")
        print(f"  M {M:5d} ({'sorted' if do_sort else 'unsorted'}): " + "  ".join(f"{c:>14s}" for c in cells), flush=True)


if __name__ == "__main__":
    main()
