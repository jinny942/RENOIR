"""Portable native-resolution JEON TR preparation, Case7 training and rollout.

Run from the checkout root (all input/output paths are explicit)::

    python -m renoir_pipeline.tr prepare --input-dir data/raw/low/TR_cropped --output-dir data/phase/low
    python -m renoir_pipeline.tr train --case low --stage pretrain --data-dir data/phase/low --output-dir outputs/tr/low_pretrain
    python -m renoir_pipeline.tr train --case low --stage finetune --data-dir data/phase/low --init-checkpoint outputs/tr/low_pretrain/best.pt --output-dir outputs/tr/low
    python -m renoir_pipeline.tr predict --checkpoint outputs/tr/low/best.pt --data-dir data/phase/low --output-dir outputs/prediction/low

Prepare each additional case separately. The canonical other case finetunes
also initialize from *low_pretrain/best.pt*, not the final low-case checkpoint.
Pretraining a different case from scratch is supported as a new experiment.
The recipes retain the original 12 training blocks, physics and loss weights;
--epochs/--batch-size/--frame-range are explicit experimental or smoke overrides.
These historical ranges select training SOURCE ordinals; recurrent targets may
cross a range boundary. The trainer's per-batch val_l1 uses training batches,
and recurrent selection starts are not strictly held out from all rollout
targets. Do not treat these recipe diagnostics as a leakage-free test score.

Training writes best.pt, last.pt, config.json and the trainer's diagnostics.
Predict accepts those checkpoints (or compatible interpolated model_state +
config checkpoints). It includes the seed in tr/frame_000000.png and writes
phase_prediction.npz with phase_phi, vapor, global_frame, time_ms. TR PNGs are
35 x 258, black=vapor, white=liquid; prepared TRAINING PNGs use the opposite
polarity. Time is relative to the seed at the native 1 ms cadence. Checkpoints
are pickle-based: use only checkpoints from sources you trust.
"""
from __future__ import annotations

from defense_paths import repo_path
from renoir_pipeline import runtime

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = repo_path()
TRAINING = ROOT / 'src/renoir/boiling/training'
TRAINER = TRAINING / "train_bubble_phi_case7_exact_tau.py"
PREPARER = ROOT / 'src/renoir/boiling/prep/export_binary_vapor_sequence.py'
NATIVE_HW = (258, 35)


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def fresh_output(path, *, resume=False):
    return runtime.output_directory(path, create=False, resume=resume,
        error_message="Refusing to overwrite nonempty output {path}; choose a new directory")


def prepared_paths(data_dir):
    base = Path(data_dir).expanduser().resolve()
    phase = base / "binary_vapor_white"
    heater = base / "zero_heater_mask_native.png"
    if not phase.is_dir() or not heater.is_file():
        raise FileNotFoundError(f"Expected {phase} and {heater}; run prepare first")
    files = sorted(p for p in phase.glob("*.png") if re.fullmatch(r"\d+", p.stem))
    if not files or [int(p.stem) for p in files] != list(range(len(files))):
        raise ValueError("Prepared files must be zero-padded, contiguous ordinals starting at zero")
    return phase, heater, files


def run_command(command, dry_run=False, threads=2):
    runtime.run_command(command, cwd=ROOT, dry_run=dry_run, threads=threads)


def prepare(args):
    from PIL import Image

    source = args.input_dir.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    # Use the preparer's exact ordering, not a second independently defined order.
    import importlib.util
    spec = importlib.util.spec_from_file_location("_jeon_binary_preparer", PREPARER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    files = module.image_files(source)
    if args.max_frames:
        files = files[:args.max_frames]
    if not files:
        raise ValueError(f"No input images in {source}")
    for path in files:
        with Image.open(path) as image:
            if image.size != NATIVE_HW[::-1]:
                raise ValueError(f"{path}: expected pre-cropped 35 x 258 input, got {image.size}; no implicit crop/resize")
    output = fresh_output(args.output_dir)
    run_command([sys.executable, PREPARER, "--input-dir", source, "--output-dir", output,
                 "--threshold-method", "fixed", "--fixed-threshold", 127,
                 "--vapor-polarity", "bright", "--max-frames", args.max_frames,
                 "--write-zero-heater-mask"], args.dry_run)


def train(args):
    config_path = args.config or ROOT / f"configs/training/tr_{args.case}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if str(config["case"]) != args.case:
        raise ValueError("--case must match the recipe's case")
    phase, heater, files = prepared_paths(args.data_dir)
    settings = dict(config["common"], **config["stages"][args.stage])
    ranges = args.frame_range or config["frame_ranges"]
    if not args.frame_range and len(files) < 1800:
        raise ValueError("The full K12 recipe requires at least 1800 prepared frames; for a smoke test, explicitly set --frame-range 0:30")
    for frame_range in ranges:
        if not re.fullmatch(r"\d+:\d+", frame_range):
            raise ValueError(f"Invalid frame range {frame_range!r}; expected start:end")
        start, end = map(int, frame_range.split(":"))
        if start >= end or start >= len(files) - 1:
            raise ValueError(f"Empty or unavailable frame range {frame_range}")
    if args.stage == "finetune" and args.init_checkpoint is None:
        raise ValueError("Finetuning requires --init-checkpoint; canonical initialization is the low-case pretrain best.pt")
    if args.stage == "pretrain" and args.init_checkpoint is not None and not args.resume:
        raise ValueError("Pretrain starts from scratch; use --stage finetune, or --resume to resume pretraining")
    if args.resume and args.init_checkpoint is None:
        raise ValueError("--resume requires an explicit --init-checkpoint")
    if args.init_checkpoint is not None and not args.init_checkpoint.is_file():
        raise FileNotFoundError(args.init_checkpoint)
    for key in ("epochs", "batch_size"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    if args.device != "auto":
        settings["device"] = args.device
    output = fresh_output(args.output_dir, resume=args.resume)
    command = [sys.executable, TRAINER, "--bubble-dir", phase,
               "--heater-mask-path", heater, "--output-dir", output]
    for frame_range in ranges:
        command += ["--frame-range", frame_range]
    for key, value in settings.items():
        command += ["--" + key.replace("_", "-"), value]
    if args.init_checkpoint is not None:
        command += ["--init-checkpoint", args.init_checkpoint.expanduser().resolve()]
    if args.resume:
        command += ["--resume-epoch-from-checkpoint"]
    if args.no_amp:
        command += ["--no-amp"]
    run_command(command, args.dry_run, args.threads)


def predict(args):
    import numpy as np
    from PIL import Image
    import torch

    sys.path.insert(0, str(TRAINING))
    import train_bubble_phi_case7_exact_tau as case7
    from train_bubble_phi_archive6transport_case import make_features_for_history

    torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    checkpoint_path = args.checkpoint.expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), dict) or "model_state" not in checkpoint:
        raise ValueError("Checkpoint must contain model_state and the training config dictionary")
    cfg = checkpoint["config"]
    required = {"history_k", "image_height", "image_width", "base_channels", "alpha", "beta"}
    if not required <= cfg.keys():
        raise ValueError(f"Checkpoint missing configuration keys: {sorted(required - cfg.keys())}")
    hw = (int(cfg["image_height"]), int(cfg["image_width"]))
    if hw != NATIVE_HW:
        raise ValueError(f"Only the native JEON Case7 geometry {NATIVE_HW} is supported, got {hw}")
    # Other research variants need their own conditioning/priors; never silently drop them.
    unsupported = [key for key in ("cycle_phase_period", "bottom_view_age_features",
        "bottom_view_source_memory_features", "bottom_view_site_prior_features",
        "bottom_view_prior_tau_feature", "bottom_view_prior_weight",
        "bottom_view_signed_tau_components") if cfg.get(key, 0)]
    if unsupported:
        raise ValueError(f"Not the canonical no-prior JEON configuration: enabled {unsupported}")
    k = int(cfg["history_k"])
    refine_steps = int(cfg.get("refine_steps", 0))
    channels_in = 2 * k + 6
    channels_out = 1 + refine_steps
    if int(cfg.get("model_input_channels", channels_in)) != channels_in or int(cfg.get("model_output_channels", channels_out)) != channels_out:
        raise ValueError("Checkpoint architecture requires conditioning not supported by the canonical predictor")
    model = case7.Case7TauUNet(channels_in, int(cfg["base_channels"]), channels_out,
                              activation=str(cfg.get("activation", "gelu")))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    _, heater_path, files = prepared_paths(args.data_dir)
    if args.start >= len(files):
        raise ValueError(f"Seed ordinal {args.start} is unavailable in {len(files)} prepared frames")
    ordinals = [max(0, args.start - offset) for offset in range(k, -1, -1)]
    history = []
    for ordinal in ordinals:
        with Image.open(files[ordinal]) as image:
            if image.size != hw[::-1]:
                raise ValueError(f"Unexpected native frame size: {files[ordinal]}: {image.size}")
        history.append(case7.phi_from_bubble(case7.load_binary_mask(files[ordinal], hw)))
    with Image.open(heater_path) as image:
        heater_array = np.asarray(image.convert("L"))
        if image.size != hw[::-1] or np.any(heater_array):
            raise ValueError("Canonical JEON data requires a native-size all-zero heater mask")
    if args.conditioning != "experimental":
        value = -1.0 if args.conditioning == "all-vapor" else 1.0
        history = [np.full(hw, value, dtype=np.float32) for _ in ordinals]
    heater = case7.load_binary_mask(heater_path, hw)
    static = case7.build_static_features(heater, *case7.build_coords(hw))
    step_keys = dict(alpha=float(cfg["alpha"]), beta=float(cfg["beta"]),
        refine_steps=refine_steps, refine_gamma=float(cfg.get("refine_gamma", .25)),
        anti_erasure_eta=float(cfg.get("anti_erasure_eta", 0)),
        anti_erasure_mode=str(cfg.get("anti_erasure_mode", "legacy")),
        prob_sharpness=float(cfg.get("prob_sharpness", 10)),
        bottom_view_tau_gate_strength=float(cfg.get("bottom_view_tau_gate_strength", 0)),
        bottom_view_tau_gate_eta=float(cfg.get("bottom_view_tau_gate_eta", .8)),
        tau_output_scale=float(cfg.get("tau_output_scale", 1)),
        tau_output_bias=float(cfg.get("tau_output_bias", 0)),
        resolvent_bc=str(cfg.get("resolvent_bc", "periodic")),
        resolvent_iters=int(cfg.get("resolvent_iters", 32)))
    output = fresh_output(args.output_dir)
    tr_dir = output / "tr"
    tr_dir.mkdir(parents=True)
    phase = np.empty((args.steps + 1, *hw), dtype=np.float32)
    phase[0] = history[-1]
    scale = float(cfg.get("phase_saturation_tanh_scale", 0))
    with torch.inference_mode():
        for step in range(1, args.steps + 1):
            features = make_features_for_history(history, static, history_k=k)
            features_t = torch.from_numpy(features[None]).to(device)
            current = torch.from_numpy(history[-1][None, None]).to(device)
            raw, _ = case7.case7_refined_step(current, model(features_t), **step_keys)
            prediction = torch.tanh(scale * raw) if scale > 0 else raw
            field = prediction[0, 0].cpu().numpy().astype(np.float32)
            if not np.isfinite(field).all():
                raise FloatingPointError(f"Nonfinite predicted phase at step {step}")
            phase[step] = field
            history = (history + [field])[-(k + 1):]
            if step == 1 or step % 100 == 0 or step == args.steps:
                print(f"Predicted {step}/{args.steps} native 1 ms steps", flush=True)
    vapor = phase < 0
    for frame, mask in enumerate(vapor):
        Image.fromarray(np.where(mask, 0, 255).astype(np.uint8)).save(tr_dir / f"frame_{frame:06d}.png")
    np.savez_compressed(output / "phase_prediction.npz", phase_phi=phase, vapor=vapor,
                        global_frame=args.start + np.arange(args.steps + 1, dtype=np.int32),
                        time_ms=np.arange(args.steps + 1, dtype=np.int32))
    metadata = {"checkpoint": str(checkpoint_path), "data_dir": str(args.data_dir.resolve()),
                "start_ordinal": args.start, "steps": args.steps, "includes_seed": True,
                "conditioning": args.conditioning, "history_k": k, "native_shape_hw": list(hw),
                "cadence_ms": 1, "time_origin": "seed", "tr_png_convention": "black=vapor; white=liquid",
                "phase_convention": "phi<0 is vapor", "device": str(device)}
    (output / "prediction.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.steps + 1} TR frames and phase_prediction.npz in {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Fixed127 threshold of pre-cropped, bright-vapor native TR images")
    prep.add_argument("--input-dir", type=Path, required=True)
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--max-frames", "--maxframes", type=nonnegative, default=1800, help="0 means all; full K12 recipe uses 1800")
    prep.add_argument("--dry-run", action="store_true")
    prep.set_defaults(function=prepare)
    training = commands.add_parser("train", help="Actual Case7 scratch pretraining or checkpoint-initialized finetuning")
    training.add_argument("--case", choices=("low", "mid_low", "mid_high", "high"), required=True)
    training.add_argument("--stage", choices=("pretrain", "finetune"), required=True)
    training.add_argument("--data-dir", type=Path, required=True)
    training.add_argument("--output-dir", type=Path, required=True)
    training.add_argument("--config", type=Path, help="Optional operational JSON recipe override")
    training.add_argument("--init-checkpoint", type=Path, help="Required for finetuning: canonical recipe uses low-case pretrain best.pt; trusted files only")
    training.add_argument("--resume", action="store_true", help="Explicitly resume epoch numbering from --init-checkpoint; --epochs is final epoch")
    training.add_argument("--epochs", type=positive)
    training.add_argument("--batch-size", type=positive)
    training.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    training.add_argument("--threads", type=positive, default=2)
    training.add_argument("--frame-range", action="append", help="Explicit alternate/smoke sampling range start:end; repeatable; replaces K12 ranges")
    training.add_argument("--no-amp", action="store_true")
    training.add_argument("--dry-run", action="store_true", help="Print resolved trainer command without training")
    training.set_defaults(function=train)
    inference = commands.add_parser("predict", help="Native experimental-history seeded autoregressive Case7 rollout")
    inference.add_argument("--checkpoint", type=Path, required=True, help="Trusted checkpoint with model_state and config")
    inference.add_argument("--data-dir", type=Path, required=True, help="Prepared data; overrides checkpoint's stored data paths")
    inference.add_argument("--output-dir", type=Path, required=True)
    inference.add_argument("--start", type=nonnegative, default=100, help="Zero-based prepared-frame seed ordinal")
    inference.add_argument("--steps", type=nonnegative, default=1000, help="1 ms prediction steps; output additionally includes seed")
    inference.add_argument("--conditioning", choices=("experimental", "all-vapor", "all-liquid"), default="experimental")
    inference.add_argument("--device", default="auto")
    inference.add_argument("--threads", type=positive, default=2)
    inference.set_defaults(function=predict)
    args = parser.parse_args(argv)
    try:
        args.function(args)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
