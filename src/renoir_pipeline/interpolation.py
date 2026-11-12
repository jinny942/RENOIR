"""Train endpoint TR→IR cGANs and run an endpoint-to-target renoir_pipeline.

TR uses linear checkpoint-parameter interpolation. Temperature uses the
weighted average of two independently evaluated cGAN OUTPUTS, never averaged
cGAN weights. Quantitative outputs are Celsius arrays; PNGs are display only.
Run ``python -m renoir_pipeline.interpolation --help`` from the checkout root.
"""
from __future__ import annotations

from defense_paths import repo_path
from renoir_pipeline import runtime

import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path
import random
import re
import sys

ROOT = repo_path()
BACKEND = ROOT / 'src/renoir_pipeline/models/thermal/endpoint_temperature.py'
TRAIN_DEFAULTS = dict(epochs=40, batch_size=16, base_channels=16, lr=2e-4,
                      weight_decay=1e-5, lambda_l1=80., lambda_grad=8.,
                      lambda_adv=.35, num_workers=0, seed=11, max_frames=1800)
DEPLOYMENT_KEYS = {
    "history_k", "image_height", "image_width", "base_channels", "activation",
    "model_input_channels", "model_output_channels", "alpha", "beta",
    "refine_steps", "refine_gamma", "anti_erasure_eta", "anti_erasure_mode",
    "phase_saturation_tanh_scale", "prob_sharpness", "resolvent_bc",
    "resolvent_iters", "tau_output_scale", "tau_output_bias",
    "cycle_phase_period", "cycle_phase_harmonics",
}


def _load_torch(path):
    """Checkpoints are pickle-based: load only files from trusted sources."""
    import torch
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def _backend():
    import matplotlib
    matplotlib.use("Agg")
    if not BACKEND.is_file():
        raise FileNotFoundError(f"Missing included multiflux training backend: {BACKEND}")
    spec = importlib.util.spec_from_file_location("_publishable_multihf_temperature", BACKEND)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {BACKEND}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fresh_directory(path):
    return runtime.output_directory(path)


def _json(path, content):
    Path(path).write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def interpolation_weight(low, high, target, *, allow_extrapolation=False):
    if not all(math.isfinite(x) for x in (low, high, target)) or not low < high:
        raise ValueError("Finite heat fluxes with low < high are required")
    if not allow_extrapolation and not low <= target <= high:
        raise ValueError("This command supports interpolation only: low <= target <= high")
    return (target - low) / (high - low)


def validate_tr_configs(low, high):
    """Check architecture/rollout physics, not dataset paths or training losses."""
    if not isinstance(low, dict) or not isinstance(high, dict):
        raise ValueError("Both TR checkpoints must include a configuration dictionary")
    required = {"history_k", "image_height", "image_width", "base_channels"}
    for config in (low, high):
        if not required <= config.keys():
            raise ValueError(f"Missing required Case7 architecture keys: {sorted(required-config.keys())}")
    keys = DEPLOYMENT_KEYS | {k for k in set(low) | set(high) if k.startswith("bottom_view_")}
    different = [k for k in sorted(keys) if low.get(k) != high.get(k)]
    if different:
        raise ValueError(f"TR architecture/rollout configurations differ: {', '.join(different)}")
    if (int(low["image_height"]), int(low["image_width"])) != (258, 35):
        raise ValueError("The JEON interpolation workflow requires native 258×35 geometry")


def interpolate_model_state(low_state, high_state, weight):
    """Preserve matching integer/bool buffers; reject incompatible endpoints."""
    import torch
    if not isinstance(low_state, dict) or not isinstance(high_state, dict):
        raise ValueError("Both TR checkpoints must contain model_state dictionaries")
    if not low_state or low_state.keys() != high_state.keys():
        raise ValueError("TR model_state keys differ or are empty")
    result = {}
    for name, low in low_state.items():
        high = high_state[name]
        if not isinstance(low, torch.Tensor) or not isinstance(high, torch.Tensor):
            raise TypeError(f"Expected a tensor for model_state[{name!r}]")
        if low.shape != high.shape or low.dtype != high.dtype:
            raise ValueError(f"TR state shape/dtype mismatch at {name}")
        low, high = low.detach().cpu(), high.detach().cpu()
        if low.is_floating_point() or low.is_complex():
            if not torch.isfinite(low).all() or not torch.isfinite(high).all():
                raise ValueError(f"Nonfinite TR endpoint tensor: {name}")
            result[name] = low.clone() if weight == 0 else high.clone() if weight == 1 else (1-weight)*low + weight*high
            if not torch.isfinite(result[name]).all():
                raise ValueError(f"Nonfinite interpolated tensor: {name}")
        else:
            if not torch.equal(low, high):
                raise ValueError(f"Unequal nonfloating TR buffer cannot be interpolated: {name}")
            result[name] = low.clone()
    return result


def interpolate_tr(args):
    import torch
    weight = interpolation_weight(args.low_heat_flux, args.high_heat_flux, args.target_heat_flux,
                                  allow_extrapolation=getattr(args, "allow_extrapolation", False))
    target = args.output.expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    low, high = _load_torch(args.low_checkpoint), _load_torch(args.high_checkpoint)
    validate_tr_configs(low.get("config"), high.get("config"))
    state = interpolate_model_state(low.get("model_state"), high.get("model_state"), weight)
    config_source = low
    if getattr(args, "config_checkpoint", None) is not None:
        config_source = _load_torch(args.config_checkpoint)
        validate_tr_configs(low["config"], config_source.get("config"))
    config = copy.deepcopy(config_source["config"])
    config["heat_flux"] = args.target_heat_flux
    # The rollout CLI receives target data explicitly. Do not embed source
    # data/checkpoint paths or inherit optimizer/selection scores as target facts.
    for key in ("bubble_dir", "heater_mask_path", "output_dir", "init_checkpoint"):
        config.pop(key, None)
    if args.target_phase_dir:
        data = args.target_phase_dir.expanduser().resolve()
        config["bubble_dir"] = str(data / "binary_vapor_white")
        config["heater_mask_path"] = str(data / "zero_heater_mask_native.png")
    kind = "extrapolation" if weight < 0 or weight > 1 else "interpolation"
    payload = {"model_state": state, "config": config, "epoch": 0,
               "interpolation": {"method": f"linear TR model-state {kind}",
                                 "derived_state_not_archived_selection": True,
                                 "source_heat_fluxes": [args.low_heat_flux, args.high_heat_flux],
                                 "target_heat_flux": args.target_heat_flux, "weight_high": weight,
                                 "source_epochs": [low.get("epoch"), high.get("epoch")]}}
    target.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against a concurrently created target.
    with target.open("xb") as stream:
        torch.save(payload, stream)
    print(f"TR checkpoint: {target} (high-source weight={weight:g})")


def _validate_native_binary(path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        if image.size != (35, 258) or image.mode not in ("1", "L", "RGB"):
            raise ValueError(f"Expected native 35×258 grayscale binary TR, got {image.size}/{image.mode}: {path}")
        if image.mode == "RGB":
            rgb = np.asarray(image)
            if not (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2])):
                raise ValueError(f"TR RGB channels must be identical grayscale, not a color map: {path}")
        pixels = np.asarray(image.convert("L"))
    if not np.isin(pixels, [0, 255]).all():
        raise ValueError(f"TR must be binary 0/255, not colorized or grayscale temperature: {path}")
    return pixels


def train_trir(args):
    import numpy as np
    import torch
    options = dict(TRAIN_DEFAULTS)
    if args.config:
        supplied = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(supplied, dict) or set(supplied) - options.keys():
            raise ValueError(f"Training config accepts only: {', '.join(options)}")
        options.update(supplied)
    for key in options:
        if getattr(args, key, None) is not None:
            options[key] = getattr(args, key)
    for key in ("epochs", "batch_size", "base_channels", "max_frames", "num_workers", "seed"):
        if not isinstance(options[key], int):
            raise ValueError(f"{key} must be an integer")
    if min(options[k] for k in ("epochs", "batch_size", "base_channels")) < 1:
        raise ValueError("epochs, batch_size and base_channels must be positive")
    if options["base_channels"] % 4:
        raise ValueError("base_channels must be divisible by 4 for GroupNorm")
    if not 10 <= options["max_frames"] <= 1800 or options["num_workers"] < 0:
        raise ValueError("Use 10..1800 frames and nonnegative num_workers")
    for key in ("lr", "weight_decay", "lambda_l1", "lambda_grad", "lambda_adv"):
        if not math.isfinite(float(options[key])) or options[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if options["lr"] == 0:
        raise ValueError("Learning rate must be positive")
    heat_fluxes = list(dict.fromkeys(args.heat_fluxes))
    backend = _backend()
    backend.PREPARED_ROOT = args.prepared_root.expanduser().resolve()
    backend.DATASET_ROOT = args.ir_root.expanduser().resolve()
    backend.FRAME_COUNT = options["max_frames"]
    # Check every required input before creating output or allocating the cache.
    for q in heat_fluxes:
        for ordinal in range(backend.FRAME_COUNT):
            phase, _ = backend.prepared_tr_path(q, ordinal)
            _validate_native_binary(phase)
            ir = backend.temperature_csv_path(q, ordinal)
            if not ir.is_file():
                raise FileNotFoundError(ir)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; pass --device cpu for a smoke test")
    backend.OUT_ROOT = _fresh_directory(args.output_dir)
    torch.manual_seed(options["seed"])
    np.random.seed(options["seed"])
    random.seed(options["seed"])
    train_args = argparse.Namespace(**options, device=args.device, force_cache=False, force_train=False)
    _json(backend.OUT_ROOT / "training.json", {
        **options, "heat_fluxes": heat_fluxes, "device": args.device,
        "prepared_root": str(backend.PREPARED_ROOT), "ir_root": str(backend.DATASET_ROOT),
        "input_size_hw": [258, 35], "temperature_normalization_C": [100., 140.],
        "split": "Original per-heat-flux random frame 80/10/10 split; NOT temporally disjoint",
        "small_run": backend.FRAME_COUNT != 1800,
    })
    for q in heat_fluxes:
        print(backend.train_one(q, train_args))


def _load_temperature_model(backend, path, expected_heat_flux, device):
    payload = _load_torch(path)
    if payload.get("model") != "black_vapor_tr_to_temperature_cgan":
        raise ValueError(f"Not the 7-channel multiflux TR→IR checkpoint: {path}")
    config = payload.get("config", {})
    if float(payload.get("heat_flux", config.get("heat_flux", -1))) != expected_heat_flux:
        raise ValueError(f"Unexpected source heat flux in {path}")
    for key, expected in (("temperature_min_C", 100.), ("temperature_max_C", 140.)):
        value = payload.get(key, config.get(key))
        if value != expected:
            raise ValueError(f"Checkpoint {key}={value}; expected {expected}: {path}")
    model = backend.Generator(in_ch=7, base=int(config.get("base_channels", 16))).to(device)
    model.load_state_dict(payload["gen_state"], strict=True)
    model.eval()
    return model


def predict_temperature(args):
    import numpy as np
    from PIL import Image
    import torch
    weight = interpolation_weight(args.low_heat_flux, args.high_heat_flux, args.target_heat_flux)
    if args.batch_size < 1 or not args.vmin < args.vmax:
        raise ValueError("Positive batch size and vmin < vmax are required")
    paths = list(args.tr_dir.glob(args.glob))
    if not paths:
        raise FileNotFoundError(f"No input TR PNGs: {args.tr_dir}/{args.glob}")
    def frame_number(path):
        match = re.search(r"(\d+)$", path.stem)
        if match is None:
            raise ValueError(f"TR filename needs a numeric final frame index: {path.name}")
        return int(match.group(1))
    paths.sort(key=frame_number)
    indices = [frame_number(path) for path in paths]
    if len(indices) != len(set(indices)):
        raise ValueError("Duplicate numeric TR frame indices")
    for path in paths:
        _validate_native_binary(path)
    backend = _backend()
    device = torch.device(args.device)
    low = _load_temperature_model(backend, args.low_checkpoint, args.low_heat_flux, device)
    high = _load_temperature_model(backend, args.high_checkpoint, args.high_heat_flux, device)
    output = _fresh_directory(args.output_dir)
    fields, pngs = output / "fields", output / "temperature_png"
    fields.mkdir()
    pngs.mkdir()
    with torch.inference_mode():
        for start in range(0, len(paths), args.batch_size):
            chunk = paths[start:start+args.batch_size]
            vapor = np.stack([(_validate_native_binary(p) < 128).astype(np.float32) for p in chunk])
            features = np.stack([backend.phase_features(mask) for mask in vapor])
            tensor = torch.from_numpy(features).to(device)
            low_c = backend.denormalize_temperature(low(tensor).cpu().numpy()[:, 0])
            high_c = backend.denormalize_temperature(high(tensor).cpu().numpy()[:, 0])
            mixed_c = ((1-weight)*low_c + weight*high_c).astype(np.float32)
            if not np.isfinite(mixed_c).all():
                raise ValueError("Nonfinite temperature prediction")
            for i, path in enumerate(chunk):
                np.savez_compressed(fields/f"{path.stem}.npz", temperature_C=mixed_c[i],
                                    temperature_low_C=low_c[i], temperature_high_C=high_c[i],
                                    vapor=vapor[i].astype(np.uint8), input_frame_index=frame_number(path),
                                    target_heat_flux_kW_m2=args.target_heat_flux, weight_high=weight)
                scaled = np.clip((mixed_c[i]-args.vmin)/(args.vmax-args.vmin), 0., 1.)
                rgb = (backend.plt.get_cmap("jet")(scaled)[..., :3]*255).astype(np.uint8)
                Image.fromarray(rgb, mode="RGB").save(pngs/f"{path.stem}.png")
    _json(output/"prediction.json", {
        "method": "Weighted average of two cGAN temperature OUTPUTS on the identical TR input",
        "source_heat_fluxes": [args.low_heat_flux, args.high_heat_flux],
        "target_heat_flux": args.target_heat_flux, "weight_high": weight,
        "frames": len(paths), "first_input_index": indices[0], "last_input_index": indices[-1],
        "input_semantics": "Native 35×258 PNG: vapor 0, liquid 255; 7 phase features",
        "quantitative_fields": "fields/*.npz: temperature_C, temperature_low_C, temperature_high_C",
        "temperature_normalization_C": [100., 140.], "display_C": [args.vmin, args.vmax],
        "display_cmap": "jet", "input_indices": "Copied filename indices; no inferred global frame/time offset",
    })
    print(f"Wrote {len(paths)} quantitative Celsius fields and temperature PNGs to {output}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    mix = commands.add_parser("interpolate-tr", help="Interpolate compatible Case7 RENOIR checkpoint weights")
    mix.add_argument("--low-checkpoint", type=Path, required=True)
    mix.add_argument("--high-checkpoint", type=Path, required=True)
    mix.add_argument("--output", type=Path, required=True)
    mix.add_argument("--target-phase-dir", type=Path, help="Optional prepared target directory (not required by renoir_pipeline.tr predict)")
    mix.add_argument("--allow-extrapolation", action="store_true", help="Explicitly permit weights outside [0,1] for paper sensitivity studies; default interpolation stays bounded")
    mix.add_argument("--config-checkpoint", type=Path, help="Optional trusted target checkpoint supplying compatible config ONLY, never its trained weights")
    train = commands.add_parser("train-trir", help="Train the original multiflux 7-channel cGAN from paired TR/IR data")
    train.add_argument("--prepared-root", type=Path, required=True, help="Contains case-specific jeon_tr_<heat-flux> directories.")
    train.add_argument("--ir-root", type=Path, required=True, help="Contains case-specific <heat-flux>/IR_numbered directories.")
    train.add_argument("--output-dir", type=Path, required=True, help="New/empty directory for models and training caches")
    train.add_argument("--heat-fluxes", type=int, nargs="+", required=True)
    train.add_argument("--config", type=Path, help="Optional numerical defaults, e.g. configs/training/thermal_intermediate.json; CLI flags win")
    train.add_argument("--device", default="cuda:0")
    for key, value in TRAIN_DEFAULTS.items():
        train.add_argument("--"+key.replace("_", "-"), type=type(value), default=None,
                           help=f"Default {value}" + ("; use 10 for a one-epoch smoke test" if key == "max_frames" else ""))
    infer = commands.add_parser("predict-temperature", help="Average cGAN outputs on the same interpolated TR PNGs")
    infer.add_argument("--low-checkpoint", type=Path, required=True)
    infer.add_argument("--high-checkpoint", type=Path, required=True)
    infer.add_argument("--tr-dir", type=Path, required=True, help='renoir_pipeline.tr predict output/tr; black-vapor native 35×258 PNGs')
    infer.add_argument("--glob", default="*.png")
    infer.add_argument("--output-dir", type=Path, required=True)
    infer.add_argument("--device", default="cuda:0")
    infer.add_argument("--batch-size", type=int, default=16)
    infer.add_argument("--vmin", type=float, default=110.)
    infer.add_argument("--vmax", type=float, default=130.)
    for command in (mix, infer):
        command.add_argument("--low-heat-flux", type=float, required=True)
        command.add_argument("--high-heat-flux", type=float, required=True)
        command.add_argument("--target-heat-flux", type=float, required=True)
    mix.set_defaults(func=interpolate_tr)
    train.set_defaults(func=train_trir)
    infer.set_defaults(func=predict_temperature)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
