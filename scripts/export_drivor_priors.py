"""Export top-K multimodal DrivoR trajectories on NAVSIM mini for OT-MPC evaluation.

Must be executed with the host ``navsim`` conda environment (PyTorch + CUDA +
``navsim`` / ``toad-igo``), e.g.::

    /home/xfyai/miniforge3/envs/navsim/bin/python scripts/export_drivor_priors.py \
        --max-scenes 100 --out results/drivor_mini_priors.npz

Saves a compact ``.npz`` mapping NAVSIM ``scene_token`` -> top-K Ego-Local
proposals ``(S, K, 8, 3)`` ``[x, y, heading]`` and predicted PDM scores
``(S, K)``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

TOAD_ROOT = Path("/home/xfyai/workspace/projects/toad-igo")
if str(TOAD_ROOT) not in sys.path:
    sys.path.insert(0, str(TOAD_ROOT))

os.environ.setdefault("OPENSCENE_DATA_ROOT", "/data/datasets/openscene")
os.environ.setdefault("NUPLAN_MAPS_ROOT", "/data/datasets/nuplan/maps")

from navsim.agents.drivoR.drivor_agent import DrivoRAgent  # noqa: E402
from navsim.common.dataclasses import SceneFilter  # noqa: E402
from navsim.common.dataloader import SceneLoader  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logs-dir",
        default="/data/datasets/openscene/navsim_logs/mini",
    )
    parser.add_argument(
        "--sensor-blobs-dir",
        default="/data/datasets/openscene/sensor_blobs/mini",
    )
    parser.add_argument(
        "--checkpoint",
        default=str(
            TOAD_ROOT
            / "weights/nav1_30epochs_with_134k_simscale_103ktrainval_random_bouquet.pth"
        ),
    )
    parser.add_argument("--max-scenes", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--out", default="results/drivor_mini_priors.npz")
    args = parser.parse_args()

    os.environ.setdefault("OPENSCENE_DATA_ROOT", "/data/datasets/openscene")
    os.environ.setdefault("NUPLAN_MAPS_ROOT", "/data/datasets/nuplan/maps")

    cfg_path = TOAD_ROOT / "navsim/planning/script/config/common/agent/drivoR.yaml"
    agent_yaml = OmegaConf.load(cfg_path)
    cfg = agent_yaml.config
    cfg.use_cem = False
    cfg.fom_enabled = False
    if "image_backbone" in cfg:
        cfg.image_backbone.model_weights = str(
            TOAD_ROOT / "weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading DrivoR on {device} from {args.checkpoint}")
    agent = DrivoRAgent(
        config=cfg,
        lr_args={"name": "AdamW", "base_lr": 1e-4, "base_batch_size": 64},
        checkpoint_path=args.checkpoint,
    )
    agent.initialize()
    agent.to(device)
    agent.eval()

    sensor_cfg = agent.get_sensor_config()
    scene_filter = SceneFilter(num_history_frames=4, num_future_frames=8)
    loader = SceneLoader(
        data_path=Path(args.logs_dir),
        original_sensor_path=Path(args.sensor_blobs_dir),
        scene_filter=scene_filter,
        sensor_config=sensor_cfg,
    )
    all_tokens = sorted(loader.tokens)
    print(
        f"Exporting DrivoR top-{args.top_k} priors for up to {args.max_scenes} "
        f"complete NAVSIM mini scenes (pool={len(all_tokens)})..."
    )

    feature_builder = agent.get_feature_builders()[0]
    scene_tokens: list[str] = []
    frame_tokens: list[str] = []
    proposals_out: list[np.ndarray] = []
    scores_out: list[np.ndarray] = []
    skipped = 0

    t0 = time.perf_counter()
    with torch.no_grad():
        for tok in all_tokens:
            if len(scene_tokens) >= args.max_scenes:
                break
            try:
                scene = loader.get_scene_from_token(tok)
            except FileNotFoundError:
                skipped += 1
                continue
            agent_input = scene.get_agent_input()
            feats = feature_builder.compute_features(agent_input)
            batch = {
                k: v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor) else v
                for k, v in feats.items()
            }
            out = agent.forward(batch)
            props = out["proposals"][0].detach().cpu().numpy()       # (64, 8, 3)
            pdm = out["pdm_score"][0].detach().cpu().numpy()         # (64,)

            order = np.argsort(-pdm)[: args.top_k]
            scene_tokens.append(str(scene.scene_metadata.scene_token))
            frame_tokens.append(str(tok))
            proposals_out.append(props[order].astype(np.float32))
            scores_out.append(pdm[order].astype(np.float32))

            done = len(scene_tokens)
            if done % 25 == 0 or done == args.max_scenes:
                print(
                    f"  [{done}/{args.max_scenes}] skipped={skipped} "
                    f"elapsed={time.perf_counter() - t0:.1f}s"
                )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        scene_tokens=np.asarray(scene_tokens),
        frame_tokens=np.asarray(frame_tokens),
        proposals_local=np.stack(proposals_out, axis=0),
        scores=np.stack(scores_out, axis=0),
    )
    print(f"Saved {len(scene_tokens)} DrivoR prior scenes to {out_path}")


if __name__ == "__main__":
    main()
