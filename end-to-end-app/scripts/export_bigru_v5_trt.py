"""Export models/bigru_v5.pt -> ONNX -> TensorRT .engine and verify PT vs TRT parity.

Run on Jetson:
    python scripts/export_bigru_v5_trt.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from dog_diving.deselection.features_v5 import extract_clip_features_v5  # noqa: E402
from dog_diving.deselection.ml_bigru import BiGRUClassifier, TensorRTDeselector  # noqa: E402


def export_onnx_and_meta(pt_path: Path, onnx_path: Path, meta_path: Path) -> dict:
    """Load bigru_v5.pt, export ONNX with dynamic T, and save meta.json."""
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    mean = ckpt["mean"].astype(np.float32) if isinstance(ckpt["mean"], np.ndarray) else ckpt["mean"].cpu().numpy().astype(np.float32)
    std = ckpt["std"].astype(np.float32) if isinstance(ckpt["std"], np.ndarray) else ckpt["std"].cpu().numpy().astype(np.float32)
    in_dim = int(mean.shape[0])
    thresh = float(ckpt.get("thresh", 0.90))
    few_points_fallback = bool(ckpt.get("few_points_fallback", True))

    net = BiGRUClassifier(in_dim=in_dim)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    dummy = torch.randn(1, 50, in_dim, dtype=torch.float32)
    torch.onnx.export(
        net,
        dummy,
        str(onnx_path),
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {1: "T"}, "logits": {1: "T"}},
        dynamo=False,
    )

    meta = {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "thresh": thresh,
        "few_points_fallback": few_points_fallback,
        "version": str(ckpt.get("version", "v5")),
        "in_dim": in_dim,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported ONNX -> {onnx_path}")
    print(f"Saved metadata -> {meta_path}")
    return meta


def build_trt_engine(onnx_path: Path, engine_path: Path, *, fp16: bool = True) -> None:
    """Build TensorRT .engine from ONNX using TensorRT Python Builder."""
    import tensorrt as trt  # type: ignore

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, trt_logger)

    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed: {'; '.join(errors)}")

    config = builder.create_builder_config()
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    profile = builder.create_optimization_profile()
    profile.set_shape("input", (1, 1, 26), (1, 50, 26), (1, 300, 26))
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT build_serialized_network returned None")
    engine_path.write_bytes(bytes(serialized))
    print(f"Built TensorRT engine ({'FP16' if fp16 else 'FP32'}) -> {engine_path}")


def verify_parity(
    pt_path: Path,
    engine_path: Path,
    meta_path: Path,
    clips_dir: Path,
    *,
    thresh: float = 0.90,
    few_points_fallback: bool = True,
) -> tuple[float, float]:
    """Compare PT vs TRT probabilities and accepted masks on detections_v4.json clips."""
    pt_clf = BiGRUClassifier.load(pt_path)
    trt_clf = TensorRTDeselector(engine_path, meta_path)

    max_diff = 0.0
    total_pts = 0
    matched_pts = 0
    clip_files = sorted(clips_dir.rglob("detections_v4.json"))
    if not clip_files:
        print(f"No detections_v4.json files found under {clips_dir}; testing synthetic sequence.")
        X = np.random.default_rng(42).normal(size=(50, 26)).astype(np.float32)
        p_pt = pt_clf.predict_proba(X)
        p_trt = trt_clf.predict_proba(X)
        max_diff = float(np.max(np.abs(p_pt - p_trt)))
        m_pt = p_pt >= thresh
        m_trt = p_trt >= thresh
        parity = float(np.mean(m_pt == m_trt))
        print(f"Synthetic parity: max |p_pt - p_trt| = {max_diff:.6f}, mask match = {parity:.4%}")
        return max_diff, parity

    for f in clip_files:
        recs = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(recs, dict):
            recs = recs.get("detections", [])
        v_idx, X = extract_clip_features_v5(recs)
        if len(v_idx) == 0:
            continue
        p_pt = pt_clf.predict_proba(X)
        p_trt = trt_clf.predict_proba(X)
        max_diff = max(max_diff, float(np.max(np.abs(p_pt - p_trt))))

        def _mask(probs: np.ndarray) -> np.ndarray:
            acc = probs >= thresh
            if few_points_fallback and 4 <= int(np.sum(acc)) < 8:
                acc = acc | (probs >= 0.30)
            return acc

        m_pt = _mask(p_pt)
        m_trt = _mask(p_trt)
        total_pts += len(v_idx)
        matched_pts += int(np.sum(m_pt == m_trt))

    parity = matched_pts / max(1, total_pts)
    print(f"Clips={len(clip_files)} pts={total_pts}: max |p_pt - p_trt|={max_diff:.6f}, mask parity={parity:.4%}")
    return max_diff, parity


def main() -> None:
    parser = argparse.ArgumentParser(description="Export bigru_v5.pt to ONNX and TensorRT .engine")
    parser.add_argument("--pt", type=Path, default=_ROOT / "models" / "bigru_v5.pt")
    parser.add_argument("--onnx", type=Path, default=_ROOT / "models" / "bigru_v5.onnx")
    parser.add_argument("--engine", type=Path, default=_ROOT / "models" / "bigru_v5.engine")
    parser.add_argument("--meta", type=Path, default=_ROOT / "models" / "bigru_v5.meta.json")
    parser.add_argument("--clips-dir", type=Path, default=_ROOT / "clips")
    parser.add_argument("--onnx-only", action="store_true", help="Only export ONNX and meta.json")
    parser.add_argument("--fp32", action="store_true", help="Build FP32 engine instead of trying FP16 first")
    args = parser.parse_args()

    meta = export_onnx_and_meta(args.pt, args.onnx, args.meta)
    if args.onnx_only:
        return

    build_trt_engine(args.onnx, args.engine, fp16=not args.fp32)
    max_diff, parity = verify_parity(
        args.pt,
        args.engine,
        args.meta,
        args.clips_dir,
        thresh=meta["thresh"],
        few_points_fallback=meta["few_points_fallback"],
    )
    if not args.fp32 and (max_diff > 1e-2 or parity < 0.995):
        print(f"FP16 drift detected (max_diff={max_diff:.6f}, parity={parity:.4%}); rebuilding in FP32...")
        build_trt_engine(args.onnx, args.engine, fp16=False)
        verify_parity(
            args.pt,
            args.engine,
            args.meta,
            args.clips_dir,
            thresh=meta["thresh"],
            few_points_fallback=meta["few_points_fallback"],
        )


if __name__ == "__main__":
    main()
