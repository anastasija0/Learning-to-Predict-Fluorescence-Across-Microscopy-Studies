# `docker/`: the training image

The image every RCP pod runs (`registry.rcp.epfl.ch/ml-lmc-cs433/lmc:v1`):
- PyTorch 2.5.1 with CUDA 12.4 and cuDNN 9 (`pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`);
- the packages of `requirements.txt`, pinned by `constraints.txt` so pip cannot replace the CUDA build of torch;
- `escnn` 1.0.11 for the D4-equivariant networks, installed with `--no-deps`. Its `py3nj` dependency needs a
  Fortran compiler and is used only for 3D groups.

| File | What |
|---|---|
| [`Dockerfile`](Dockerfile) | The image. It checks on build that torch was not replaced and that `lmdb`, `zstandard`, `pydantic`, `imagecodecs` and `escnn` import. |
| [`requirements.txt`](requirements.txt) | The Python packages (numpy, scikit-image, tifffile, lmdb, pydantic, optuna, ...). |
| [`constraints.txt`](constraints.txt) | Exact versions of torch, torchvision, torchaudio and triton. |

```bash
docker build -t registry.rcp.epfl.ch/ml-lmc-cs433/lmc:v1 docker/
docker push registry.rcp.epfl.ch/ml-lmc-cs433/lmc:v1
```

Without Docker, the same environment is `pip install -r docker/requirements.txt -c docker/constraints.txt` plus
the two `escnn` lines of the Dockerfile, then `pip install -e ".[train]"` from the repository folder.

`scripts/cv_lmc2.sh` installs `lmdb` and `zstandard` itself (`pip --user`) if a job's image lacks them. An image
built before they were added to `requirements.txt` therefore still works.
