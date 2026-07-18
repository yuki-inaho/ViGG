# RGB-D sequence registration with a VGGT prior

This note records a tested local setup and a 30-frame sequential RGB-D
workflow.  It deliberately keeps the VGGT prior scale-free where two-view
geometry requires it.

## Tested environment

- Ubuntu 20.04, Python 3.9.25
- NVIDIA driver 580.159.04, RTX 4090
- PyTorch 2.0.1+cu118, CUDA toolkit 11.8
- Open3D 0.17.0, PyTorch3D 0.7.4, MinkowskiEngine 0.5.4

The local environment is `.venv-cu118`; it is intentionally ignored by Git.
The repository's original `requirements.txt` targets CUDA 11.7, so do not mix
its `torch+cu117` wheel with the CUDA 11.8 PyTorch3D or MinkowskiEngine wheels.

The tested installation is:

```sh
uv venv --python 3.9 .venv-cu118
uv pip install --python .venv-cu118/bin/python \
  --index-url https://download.pytorch.org/whl/cu118 \
  torch==2.0.1+cu118 torchvision==0.15.2+cu118
uv pip install --python .venv-cu118/bin/python \
  kornia==0.7.0 ninja==1.11.1 numpy==1.24.1 open3d==0.17.0 \
  opencv-python==4.8.0.76 igraph==0.11.4 easydict==1.10 tqdm==4.66.1 yacs==0.1.8
uv pip install --python .venv-cu118/bin/python fvcore iopath
uv pip install --python .venv-cu118/bin/python pytorch3d==0.7.4 \
  -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py39_cu118_pyt201/download.html
```

Install the project-specific CUDA 11.8 / `sm_89` MinkowskiEngine wheel from
the [local release](https://github.com/yuki-inaho/MinkowskiEngine/releases/tag/v0.5.4-cu118-sm89)
with `--no-deps`, because PyTorch is already pinned above.

```sh
uv pip install --python .venv-cu118/bin/python --no-deps \
  https://github.com/yuki-inaho/MinkowskiEngine/releases/download/v0.5.4-cu118-sm89/MinkowskiEngine-0.5.4-cp39-cp39-linux_x86_64.whl
```

## FCGF checkpoint fallback

The original FCGF host in `modules/FCGF/extract_features.py` has had a known
DNS/link outage.  The FCGF maintainer's official Google Drive fallback was
used instead.  Download only the needed 3DMatch file, rather than its whole
model/data folder:

```sh
uv pip install --python .venv-cu118/bin/python gdown
gdown 'https://drive.google.com/uc?id=1XSlRGKVyeCttBhz4-m9q9JPCLX8aYoNv' \
  -O "$HOME/.cache/torch/hub/checkpoints/ResUNetBN2C-32feat-3conv.pth"
sha256sum "$HOME/.cache/torch/hub/checkpoints/ResUNetBN2C-32feat-3conv.pth"
# expected: a23cfd3d33b5aef2bd2518a51d16acb5a78e554ea89c0d32f052f99b86178e32
```

This remains the exact 3DMatch model selected by ViGG.  The fallback was taken
from the FCGF maintainer's response to [FCGF issue #76](https://github.com/chrischoy/FCGF/issues/76);
[issue #77](https://github.com/chrischoy/FCGF/issues/77) records the same DNS
failure.  `PointCloudExtractor` now initializes FCGF lazily, so FPFH-only runs
do not fail merely because this optional checkpoint is absent.

## Thirty-frame VGGT-prior run

The executable consumes unmasked `rgb/` and `mapped_depth_dense/` images plus
the existing VGGT `camera_to_global` pose NPZ.  It processes pairs sequentially
(`0→1`, `1→2`, …), and merges every newly registered RGB-D cloud into frame 0's
RGB camera coordinate system at a 2.5 mm voxel size.

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-cu118/bin/python \
  scripts/register_rgbd_sequence_with_vggt_prior.py \
  --session-dir "$SESSION_DIR" \
  --vggt-pose-npz "$VGGT_POSE_NPZ" \
  --output-dir "$OUTPUT_DIR" \
  --frame-count 30
```

Set `SESSION_DIR`, `VGGT_POSE_NPZ`, and `OUTPUT_DIR` to local paths outside
the repository.  Do not commit those paths, source images, depth maps, poses,
or generated point clouds.

For a new output directory, no extra flag is needed.  Pass `--overwrite` only
when deliberately replacing files in an existing output directory.

### Prior and metric estimation

For a pair `i→j`, the script derives `T_j_from_i = inv(C_j) @ C_i` from VGGT's
`camera_to_global` matrices.  It normalizes the translation before constructing
`E = [t]_x R`, so the Sampson epipolar test is independent of VGGT's absolute
translation scale.  Dense depth then backprojects the surviving LightGlue
matches, allowing a median metric translation seed with the VGGT rotation.  A
3-D RANSAC and SVD inlier refit estimate the final metric `T_j_from_i`.

This is intentional: Open3D's correspondence RANSAC accepts no initial pose.
The prior therefore controls both the scale-free correspondence gate and the
RANSAC input selection, while RGB-D determines the final metric translation.

Outputs are:

- `sequential_vggt_prior_registration.npz`: per-frame transforms to frame 0
  and all adjacent pair transforms;
- `registration_summary.json`: correspondence/inlier and prior-deviation
  statistics for every pair;
- `registered_sequential_30_frames_voxel_0.0025m.ply`: colored merged cloud.
