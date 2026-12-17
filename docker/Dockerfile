FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends git tmux \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt constraints.txt /tmp/
RUN pip install -r /tmp/requirements.txt -c /tmp/constraints.txt \
 && python -c "import torch; assert torch.__version__.startswith('2.5.1'), f'torch was replaced: {torch.__version__}'" \
 && python -c "import lmdb, zstandard, pydantic, imagecodecs"

# escnn for model.equivariant. --no-deps: its py3nj dependency needs a Fortran compiler and is only used for 3D
# groups; the 2D groups (D4, C4, C8, D8) need just these four, all with wheels.
RUN pip install --no-deps escnn==1.0.11 \
 && pip install lie-learn pymanopt autograd joblib -c /tmp/constraints.txt \
 && python -c "import escnn.gspaces, torch; escnn.gspaces.flipRot2dOnR2(4); assert torch.__version__.startswith('2.5.1')"

CMD ["bash"]
