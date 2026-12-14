"""Command-line interface for DeepVerse (``deepverse info|init|pack|export``)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import sys
from pathlib import Path

from . import __version__
from .comm import list_comm_presets
from .config import load_config, save_config
from .datasets import open_dataset
from .io import ScenarioCatalog, build_default_config, pack_scenario
from .physics.constants import CONFIG_EXTENSIONS, DEFAULT_SHARD_SIZE
from .radar import get_radar_preset, list_radar_presets


def _cmd_info(args: argparse.Namespace) -> int:
    target = Path(args.path).resolve()
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1

    if target.is_file():
        if target.suffix.lower() not in CONFIG_EXTENSIONS:
            print(
                f"Error: unsupported file {target.name!r}. Pass a scenario directory, "
                f"packed/exported store directory, or config file ({', '.join(CONFIG_EXTENSIONS)}).",
                file=sys.stderr,
            )
            return 1
        cfg = load_config(target)
        print(f"DeepVerse Config: {target}")
        print(f"  Scenario:   {cfg.scenario} (folder={cfg.dataset_folder or 'relative'})")
        print(f"  BS IDs:     {cfg.basestations} | Scenes: {'auto (all)' if cfg.scenes is None else len(cfg.scenes)}")
        if cfg.radar.enable:
            cf_str = f"{cfg.radar.carrier_freq/1e9:.3g} GHz" if cfg.radar.carrier_freq else "scenario default"
            print(
                f"  Radar:      enabled | f_0={cf_str} | "
                f"{cfg.radar.fmcw.n_samples_per_chirp}x{cfg.radar.fmcw.n_chirps} | "
                f"noise={cfg.radar.impairments.enable_noise}"
            )
        else:
            print("  Radar:      disabled")
        if cfg.comm.enable:
            print(
                f"  Comm:       enabled | BW={cfg.comm.ofdm.bandwidth_hz/1e6:.3g} MHz | "
                f"K={cfg.comm.ofdm.subcarriers} | doppler={cfg.comm.enable_doppler}"
            )
        else:
            print("  Comm:       disabled")
        print(
            f"  Sensors:    camera={cfg.sensors.camera}, lidar={cfg.sensors.lidar}, position={cfg.sensors.position}"
        )
        return 0

    manifest_path = target / "manifest.json"
    if target.is_dir() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        st_type = manifest.get("store_type", "unknown")
        print(f"DeepVerse Store ({st_type}): {target}")
        print(f"  Scenario:   {manifest.get('scenario_name')}")
        print(f"  Format:     {manifest.get('format')} ({len(manifest.get('shards', []))} shards, shard_size={manifest.get('shard_size')})")
        print(f"  Scenes:     {len(manifest.get('scene_ids', []))}")
        if st_type == "exported_dataset":
            print(f"  Modalities: {', '.join(manifest.get('modalities', []))}")
            print(f"  RecipeHash: {str(manifest.get('recipe_hash', ''))[:16]}")
        elif st_type == "sharded_paths":
            wp = manifest.get("wireless_params") or {}
            cf = wp.get("carrier_freq")
            cf_str = f"{float(cf)/1e9:.3g} GHz" if cf is not None else "unknown"
            print(f"  Carrier:    {cf_str} | BS: {manifest.get('bs_ids_1based')} | UE: {manifest.get('num_ue')}")
            print(f"  Links:      {len(manifest.get('links', []))}")
        return 0

    catalog = ScenarioCatalog.discover(target)
    print(f"DeepVerse Scenario: {catalog.scenario_name} ({catalog.scenario_root})")
    if catalog.wireless_params is not None:
        wp = catalog.wireless_params
        print(
            f"  Wireless:   {wp.carrier_freq/1e9:.3g} GHz | TxPower={wp.tx_power_dbm} dBm | "
            f"BS={catalog.bs_ids_1based} | UEs={catalog.num_ue_estimate} | Doppler={wp.doppler_available}"
        )
    else:
        print("  Wireless:   none detected")
    print(f"  Scenes:     {catalog.num_scenes}")
    print(f"  Cameras:    {[c.sensor_id for c in catalog.cameras] or 'none'}")
    print(f"  LiDARs:     {[l.sensor_id for l in catalog.lidars] or 'none'}")
    print(f"  Mobility:   {catalog.mobility_file or 'none'}")
    print(f"  Config:     {catalog.detected_config_path or 'none (zero-config defaults apply)'}")
    print(f"  Presets:    {', '.join(list_radar_presets())}")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    scenario_dir = Path(args.scenario).resolve()
    catalog = ScenarioCatalog.discover(scenario_dir)
    cfg = build_default_config(catalog)

    preset: str | None = args.preset
    rotation: tuple[float, float, float] | None = (
        tuple(float(x) for x in args.rotation) if args.rotation is not None else None
    )
    enable_noise: bool | None = args.enable_noise

    if args.interactive:
        presets = list_radar_presets()
        print(f"Initializing config for scenario '{catalog.scenario_name}' ({catalog.num_scenes} scenes)")
        print(f"Available radar presets: {', '.join(presets)}")
        chosen = input(f"Radar preset [Enter for {preset or 'default'}]: ").strip()
        if chosen:
            preset = chosen
        rot_str = input("Radar antenna rotation gamma,beta,alpha deg [Enter for none]: ").strip()
        if rot_str:
            try:
                parts = [float(x.strip()) for x in rot_str.split(",")]
            except ValueError:
                print("Error: rotation values must be numeric.", file=sys.stderr)
                return 2
            if len(parts) != 3:
                print("Error: rotation must have 3 comma-separated numbers.", file=sys.stderr)
                return 2
            rotation = (parts[0], parts[1], parts[2])
        noise_str = input("Enable thermal AWGN noise? [Y/n]: ").strip().lower()
        if noise_str in ("n", "no"):
            enable_noise = False
        elif noise_str in ("y", "yes"):
            enable_noise = True

    if preset is not None:
        cfg.radar = get_radar_preset(
            preset,
            rotation=rotation,
            enable_noise=enable_noise,
        )
    elif rotation is not None or enable_noise is not None:
        if rotation is not None and not isinstance(cfg.radar.tx_antenna, list):
            cfg.radar.tx_antenna.rotation = rotation
        if rotation is not None and not isinstance(cfg.radar.rx_antenna, list):
            cfg.radar.rx_antenna.rotation = rotation
        if enable_noise is not None:
            cfg.radar.impairments.enable_noise = enable_noise

    out_path = Path(args.output).resolve() if args.output else (scenario_dir / "param" / "config.yaml")
    saved = save_config(cfg, out_path)
    print(f"Saved DeepVerse config to {saved}")
    return 0


def _cmd_pack(args: argparse.Namespace) -> int:
    out_dir = pack_scenario(
        args.scenario,
        args.output,
        shard_size=args.shard_size,
        format=args.format,
        num_workers=args.workers,
        resume=not args.overwrite,
        overwrite=args.overwrite,
    )
    print(f"Packed scenario shards to {out_dir}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    with open_dataset(
        args.source,
        radar=args.radar,
        comm=args.comm,
        device=args.device,
        dtype=args.dtype,
        quiet=True,
    ) as ds:
        out_dir = ds.export(
            args.output,
            modalities=args.modalities,
            shard_size=args.shard_size,
            format=args.format,
            resume=not args.overwrite,
            overwrite=args.overwrite,
        )
    print(f"Exported modalities {args.modalities} to {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deepverse",
        description="DeepVerse 6G CLI — inspect scenarios, initialize configs, pack shards, and export datasets.",
    )
    parser.add_argument("--version", action="version", version=f"deepverse {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # info
    p_info = sub.add_parser(
        "info",
        help="Inspect a DeepVerse scenario, config file (.yaml/.json/.m), packed store, or export.",
    )
    p_info.add_argument(
        "path",
        help="Path to scenario directory, config file, packed store, or export directory.",
    )
    p_info.set_defaults(func=_cmd_info)

    # init
    p_init = sub.add_parser("init", help="Generate a validated param/config.yaml for a scenario.")
    p_init.add_argument("scenario", help="Path to scenario directory.")
    p_init.add_argument("--preset", default=None, help=f"Radar preset ({', '.join(list_radar_presets())}).")
    p_init.add_argument(
        "--rotation",
        nargs=3,
        type=float,
        metavar=("GAMMA", "BETA", "ALPHA"),
        default=None,
        help="Radar antenna Euler rotation in degrees.",
    )
    p_init.add_argument(
        "--no-noise",
        action="store_false",
        dest="enable_noise",
        default=None,
        help="Disable thermal AWGN.",
    )
    p_init.add_argument("-o", "--output", default=None, help="Output YAML/JSON path (default: <scenario>/param/config.yaml).")
    p_init.add_argument("-i", "--interactive", action="store_true", help="Prompt interactively for settings.")
    p_init.set_defaults(func=_cmd_init)

    # pack
    p_pack = sub.add_parser("pack", help="Pack per-scene .mat files into compressed CSR shards.")
    p_pack.add_argument("scenario", help="Path to source scenario directory.")
    p_pack.add_argument("output", help="Destination directory for packed shards.")
    p_pack.add_argument(
        "--shard-size",
        type=int,
        default=DEFAULT_SHARD_SIZE,
        help=f"Scenes per shard (default: {DEFAULT_SHARD_SIZE}).",
    )
    p_pack.add_argument("--format", choices=["auto", "h5", "npz"], default="auto", help="Shard format.")
    p_pack.add_argument("--workers", type=int, default=4, help="Parallel .mat reader threads.")
    p_pack.add_argument("--overwrite", action="store_true", help="Rebuild existing shards from scratch.")
    p_pack.set_defaults(func=_cmd_pack)

    # export
    p_exp = sub.add_parser("export", help="Synthesize and export modalities to resumable shards.")
    p_exp.add_argument("source", help="Path to scenario directory, config file, or packed path store.")
    p_exp.add_argument("output", help="Destination directory for exported dataset shards.")
    p_exp.add_argument(
        "-m",
        "--modalities",
        nargs="+",
        required=True,
        help="Modalities to export (e.g. radar range_angle range_doppler comm best_beam).",
    )
    p_exp.add_argument(
        "--radar",
        default=None,
        help=f"Optional radar hardware preset name ({', '.join(list_radar_presets())}).",
    )
    p_exp.add_argument(
        "--comm",
        default=None,
        help=f"Optional comm hardware preset name ({', '.join(list_comm_presets())}).",
    )
    p_exp.add_argument("--device", default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    p_exp.add_argument("--dtype", choices=["complex64", "complex128"], default="complex64")
    p_exp.add_argument(
        "--shard-size",
        type=int,
        default=DEFAULT_SHARD_SIZE,
        help=f"Scenes per shard (default: {DEFAULT_SHARD_SIZE}).",
    )
    p_exp.add_argument("--format", choices=["auto", "h5", "npz"], default="auto", help="Shard format.")
    p_exp.add_argument("--overwrite", action="store_true", help="Rebuild existing export from scratch.")
    p_exp.set_defaults(func=_cmd_export)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except (FileNotFoundError, ValueError, KeyError, RuntimeError, ImportError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
