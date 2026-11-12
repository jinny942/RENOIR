"""Portable direct low-case TR -> IR -> signed net heat-flux stages.

Run ``python -m renoir_pipeline.thermal --help`` for the five stage commands.
Inputs are aligned native 35 x 258 images, not camera images or color maps.
TR preparation reproduces the historical random 90:10, seed-42 split
(1620/180 frames), which differs from the aligned IR->HF block split.

The original TR->IR trainer is deliberately unchanged: its generator-side
adversarial call conditions the discriminator on target IR, while the
discriminator updates condition on input TR. This historical asymmetry is
part of the reproduced training procedure, not a corrected pix2pix baseline.
Fresh training is not guaranteed to recover the published checkpoint exactly.
"""

from __future__ import annotations

from defense_paths import repo_path
from renoir_pipeline import runtime

import argparse
import csv
import importlib.util
import os
from pathlib import Path
import random
import shlex
import sys


ROOT = repo_path()
TR_IR = ROOT / 'src/renoir_pipeline/models/thermal/direct_low'
THERMAL = ROOT / "src/renoir_pipeline/models/thermal"
SIZE_WH = (35, 258)
FRAME_COUNT = 1800


def _directory(path: Path) -> Path:
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Missing input directory: {path}")
    return path


def _new_output(path: Path) -> Path:
    return runtime.output_directory(path, error_message="Use a new or empty output directory: {path}")


def _native_gray(path: Path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        if image.size != SIZE_WH:
            raise ValueError(f"Expected 35 x 258 pixels, found {image.size}: {path}")
        rgb = np.asarray(image.convert("RGB"))
    if not (np.array_equal(rgb[..., 0], rgb[..., 1])
            and np.array_equal(rgb[..., 0], rgb[..., 2])):
        raise ValueError(f"Expected native grayscale, not a color map: {path}")
    return rgb[..., 0].copy()


def _black_vapor(path: Path, vapor_color: str):
    import numpy as np

    gray = _native_gray(path)
    if not np.all((gray == 0) | (gray == 255)):
        raise ValueError(f"TR must already be a binary phase mask, not camera intensity: {path}")
    return 255 - gray if vapor_color == "white" else gray


def _module(path: Path, name: str):
    if not path.is_file():
        raise FileNotFoundError(f"Missing bundled backend: {path}")
    for directory in (ROOT, path.parent):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import backend: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def prepare_tr_ir(args) -> None:
    """Pair native frames; the explicit bounded mode is a sample-only split."""
    from PIL import Image

    tr_root, ir_root = _directory(args.tr_root), _directory(args.ir_root)
    frame_count = args.max_frames if args.max_frames is not None else FRAME_COUNT
    if not 2 <= frame_count <= FRAME_COUNT:
        raise ValueError("--max-frames must be between2 and1800; omit for the full recipe")
    # A is the IR target; B is TR input. facades1.py returns B,A (b2a).
    sources = {}
    for g in range(frame_count):
        tr = tr_root / args.tr_pattern.format(index=g + args.tr_frame_offset, frame=g)
        ir = ir_root / args.ir_pattern.format(index=g + args.ir_frame_offset, frame=g)
        if not tr.is_file() or not ir.is_file():
            raise FileNotFoundError(f"Missing aligned pair for global frame {g}: {tr}, {ir}")
        _black_vapor(tr, args.vapor_color)
        _native_gray(ir)
        sources[g] = (tr, ir)
    indices = list(range(frame_count))
    random.Random(42).shuffle(indices)
    cut = int(0.9 * frame_count)
    splits = {"train": sorted(indices[:cut]), "test": sorted(indices[cut:])}
    out = _new_output(args.output)
    rows = []
    for split, frames in splits.items():
        for side in ("a", "b"):
            (out / split / side).mkdir(parents=True, exist_ok=True)
        for number, g in enumerate(frames, 1):
            name = f"{number:06d}.png"
            tr, ir = sources[g]
            Image.fromarray(_native_gray(ir)).convert("RGB").save(out / split / "a" / name)
            Image.fromarray(_black_vapor(tr, args.vapor_color)).convert("RGB").save(out / split / "b" / name)
            rows.append({"global_frame": g, "split": split, "paired_filename": name})
    with (out / "split.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["global_frame", "split", "paired_filename"])
        writer.writeheader()
        writer.writerows(rows)
    mode = "full1800-frame recipe" if frame_count == FRAME_COUNT else "SAMPLE-ONLY split, not a full-data benchmark"
    print(f"Prepared {out}: {cut} train + {frame_count-cut} test; A=IR, B=black-vapor TR; seed42; {mode}.")


def _run_backend(module, arguments: list[str]) -> None:
    previous = sys.argv
    try:
        sys.argv = [str(module.__file__), *arguments]
        module.main()
    finally:
        sys.argv = previous


def _training_device(selection: str) -> None:
    # Must be applied before importing torch/backend. Each CLI is a fresh process.
    if selection == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif selection.startswith("cuda:"):
        int(selection.split(":", 1)[1])
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = selection.split(":", 1)[1]
    elif selection != "auto":
        raise ValueError("Training device must be auto, cpu, or cuda:N")


def train_tr_ir(args) -> None:
    dataset = _directory(args.dataset)
    if args.smoke_test and args.epochs != 1:
        raise ValueError("--smoke-test requires --epochs 1 (exactly2train/1test pairs)")
    if args.smoke_test and args.sample:
        raise ValueError("Use --sample or --smoke-test, not both")
    if args.sample:
        mapping_path = dataset / "split.csv"
        with mapping_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        frames = [int(row["global_frame"]) for row in rows]
        if len(set(frames)) != len(frames) or sorted(frames) != list(range(len(frames))) or not 2 <= len(frames) < FRAME_COUNT:
            raise ValueError("Sample mapping must contain2..1799 contiguous unique global frames starting0")
        shuffled = list(range(len(frames)))
        random.Random(42).shuffle(shuffled)
        expected_train = set(shuffled[:int(0.9*len(frames))])
        for row in rows:
            expected_split = "train" if int(row["global_frame"]) in expected_train else "test"
            if row["split"] != expected_split:
                raise ValueError("Sample split.csv does not match seed42 random90:10 preparation")
        expected = (("train", len(expected_train)), ("test", len(frames)-len(expected_train)))
        print("SAMPLE-ONLY training: these weights are an execution demonstration, not the published model.", flush=True)
    else:
        expected = (("train", 2), ("test", 1)) if args.smoke_test else (("train", 1620), ("test", 180))
    for split, count in expected:
        names_a = {p.name for p in (dataset / split / "a").glob("*.png")}
        names_b = {p.name for p in (dataset / split / "b").glob("*.png")}
        if names_a != names_b or len(names_a) != count:
            raise ValueError(f"Expected {count} matched {split}/a,b pairs; use prepare-tr-ir")
    output = args.output.expanduser().resolve()
    backend_args = ["--data-root", str(dataset), "--train-dir", "train", "--test-dir", "test",
                    "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                    "--save-dir", str(output), "--generator", "conv", "--pixel-loss", "mse",
                    "--lambda-pixel", "100", "--lambda-ssim", "10"]
    print(shlex.join([sys.executable, str(TR_IR / "train.py"), *backend_args]), flush=True)
    if args.dry_run:
        return
    _new_output(output)
    _training_device(args.device)
    os.environ.setdefault("MPLBACKEND", "Agg")
    import numpy as np
    import torch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    backend = _module(TR_IR / "train.py", "_low_case_original_trir_trainer")
    _run_backend(backend, backend_args)


def _device(name: str):
    import torch

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; choose --device cpu")
    return device


def _images(root: Path, pattern: str) -> list[Path]:
    paths = sorted(_directory(root).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No input images match {pattern}: {root}")
    if len({path.name for path in paths}) != len(paths):
        raise ValueError("Image basenames must be unique")
    return paths


def infer_tr_ir(args) -> None:
    import numpy as np
    from PIL import Image
    import torch

    paths = _images(args.tr_root, args.pattern)
    if args.max_frames is not None:
        paths = paths[:args.max_frames]
    for path in paths:
        _black_vapor(path, args.vapor_color)
    device = _device(args.device)
    architecture = _module(TR_IR / "cgan" / "generator.py", "_low_case_trir_generator")
    model = architecture.Generator().to(device)
    state = torch.load(args.checkpoint.expanduser().resolve(), map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    out = _new_output(args.output)
    ir_out = out / "IR"
    ir_out.mkdir()
    temperatures = []
    with torch.no_grad():
        for start in range(0, len(paths), args.batch_size):
            chunk = paths[start:start + args.batch_size]
            gray = np.stack([_black_vapor(path, args.vapor_color) for path in chunk]).astype(np.float32)
            inputs = torch.from_numpy(gray[:, None] / 255.0 * 2.0 - 1.0).repeat(1, 3, 1, 1).to(device)
            predicted = model(inputs).detach().cpu().permute(0, 2, 3, 1).numpy()
            # Exact saved low-case conversion: truncate RGB uint8, then PIL luminance.
            # Averaging channels or rounding first changes the published fields.
            rgb = np.clip((predicted * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            for path, pixels in zip(chunk, rgb):
                image = Image.fromarray(pixels).convert("L")
                image.save(ir_out / path.name)
                gray_ir = np.asarray(image, dtype=np.float32)
                temperatures.append(105.0 + gray_ir * (30.0 / 255.0))
            print(f"TR -> IR: {start + len(chunk)}/{len(paths)}", flush=True)
    np.savez_compressed(out / "temperature_C.npz", temperature_C=np.stack(temperatures),
                        filenames=np.asarray([path.name for path in paths]))
    print(f"Saved native IR PNGs and temperature_C.npz in {out}; decode105..135 degC.")


def _aligned_hf():
    return _module(THERMAL / "heat_flux.py", "_low_case_aligned_hf")


def train_ir_hf(args) -> None:
    ir_root, q_root = _directory(args.ir_root), _directory(args.q_root)
    output = args.output.expanduser().resolve()
    arguments = ["--out-root", str(output), "--device", args.device,
                 "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                 "--base-channels", "16", "--seed", str(args.seed), "--lr", "0.0002",
                 "--ir-root", str(ir_root), "--q-root", str(q_root), "--reference-flux", str(args.reference_flux), "--threads", str(args.threads)]
    if args.global_frames is not None:
        arguments += ["--global-frames", args.global_frames]
    print(f"Aligned native IR root: {ir_root}\nRaw signed q-flux root: {q_root}", flush=True)
    if args.dry_run:
        print(shlex.join([sys.executable, str(THERMAL / "heat_flux.py"), *arguments]))
        return
    _new_output(output)
    backend = _aligned_hf()
    backend.IR_ROOT = ir_root
    backend.Q_ROOT = q_root
    _run_backend(backend, arguments)


def infer_ir_hf(args) -> None:
    import numpy as np
    import torch

    paths = _images(args.ir_root, args.pattern)
    temperatures = np.stack([105.0 + _native_gray(path).astype(np.float32) * (30.0 / 255.0)
                             for path in paths])
    device = _device(args.device)
    backend = _aligned_hf()
    model, normalization = backend.load_generator(args.checkpoint.expanduser().resolve(), device)
    out = _new_output(args.output)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(paths), args.batch_size):
            temperature = temperatures[start:start + args.batch_size, None]
            inputs = torch.from_numpy((temperature - 100.0) / 40.0).to(device)
            net = model(inputs) * normalization["q_scale"] + normalization["q_offset"]
            predictions.append(net[:, 0].cpu().numpy())
    net = np.concatenate(predictions)
    if not np.isfinite(net).all():
        raise ValueError("Nonfinite predicted heat-flux values")
    # Signed, physical output: no clipping and no imposed frame-mean normalization.
    np.savez_compressed(out / "net_heat_flux_kW_m2.npz", net_heat_flux_kW_m2=net,
                        temperature_C=temperatures, filenames=np.asarray([path.name for path in paths]))
    print(f"Saved {len(paths)} signed net-HF fields in {out}; no clipping/nominal-mean normalization.")


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="stage", required=True)
    prepare = commands.add_parser("prepare-tr-ir", help="Make the exact 1800-frame random90:10 paired dataset")
    prepare.add_argument("--tr-root", type=Path, required=True)
    prepare.add_argument("--ir-root", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--vapor-color", choices=["black", "white"], default="black")
    prepare.add_argument("--tr-pattern", default="{index:06d}.png")
    prepare.add_argument("--ir-pattern", default="{index:06d}.png")
    prepare.add_argument("--tr-frame-offset", type=int, default=1,
                         help="Filename index = zero-based global frame + offset; default1")
    prepare.add_argument("--ir-frame-offset", type=int, default=1)
    prepare.add_argument("--max-frames", type=int,
                         help="Explicit sample-only firstNframes (2..1799); omit for the full1800")
    prepare.set_defaults(func=prepare_tr_ir)
    train = commands.add_parser("train-tr-ir", help="Train the original conv cGAN with100*MSE+10*SSIM loss")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--batch-size", type=int, default=1)
    train.add_argument("--seed", type=int, default=23)
    train.add_argument("--device", default="auto")
    train.add_argument("--dry-run", action="store_true")
    train.add_argument("--sample", action="store_true",
                       help="Permit a verified sample-only split from prepare-tr-ir --max-frames")
    train.add_argument("--threads", type=int)
    train.add_argument("--smoke-test", action="store_true",
                       help="Testing only: permit exactly2train/1test pairs; requires --epochs1")
    train.set_defaults(func=train_tr_ir)
    infer = commands.add_parser("infer-tr-ir", help="Predict native IR PNGs and decoded physical temperature")
    infer.add_argument("--tr-root", type=Path, required=True)
    infer.add_argument("--checkpoint", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--pattern", default="*.png")
    infer.add_argument("--vapor-color", choices=["black", "white"], default="black")
    infer.add_argument("--batch-size", type=int, default=192,
                       help="Historical inference batch192; changing batch/GPU may change uint8 rounding")
    infer.add_argument("--device", default="auto")
    infer.add_argument("--max-frames", type=int, help="Only infer the firstNsorted input PNGs")
    infer.set_defaults(func=infer_tr_ir)
    hf = commands.add_parser("train-ir-hf", help="Train aligned low-case IR->signed-net-HF with100-frame block splits")
    hf.add_argument("--ir-root", type=Path, required=True,
                    help="Original aligned saved IR000001..001800.png; decode105..135degC")
    hf.add_argument("--q-root", type=Path, required=True,
                    help="Raw heat-flux CSVs; g maps to q_flux index g+2")
    hf.add_argument("--reference-flux", type=float, required=True, help="Reference heat flux in kW/m² for the signed net target")
    hf.add_argument("--output", type=Path, required=True)
    hf.add_argument("--epochs", type=int, default=40)
    hf.add_argument("--batch-size", type=int, default=16)
    hf.add_argument("--seed", type=int, default=23)
    hf.add_argument("--device", default="cuda:0")
    hf.add_argument("--dry-run", action="store_true")
    hf.add_argument("--global-frames",
                    help="Explicit sparse sample, e.g0,1,300,400; historical block memberships retained")
    hf.add_argument("--threads", type=int, default=4)
    hf.set_defaults(func=train_ir_hf)
    predict = commands.add_parser("infer-ir-hf", help="Predict unclipped physical net-HF from native IR PNGs")
    predict.add_argument("--ir-root", type=Path, required=True)
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--pattern", default="*.png")
    predict.add_argument("--batch-size", type=int, default=16)
    predict.add_argument("--device", default="auto")
    predict.set_defaults(func=infer_ir_hf)
    return cli


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    for key in ("batch_size", "epochs", "threads", "max_frames"):
        if getattr(args, key, None) is not None and getattr(args, key) < 1:
            raise ValueError(f"{key} must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
