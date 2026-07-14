#! /usr/bin/bash

# Distributed training launcher for UniverSat PASTIS-R project.
# Usage:
#   bash dist_train.sh [CONFIG_NAME] [GPUS]
# Examples:
#   bash dist_train.sh universat-base_pastis_lp 2
#   bash dist_train.sh universat-base_pastis_ft 2 --amp
# export TORCH_COMPILE_DISABLE=1
# export TORCHDYNAMO_DISABLE=1

cd "$(dirname "${BASH_SOURCE[0]}")" && pwd > /dev/null

# ---------------------------------------------------------------------------
# User-configurable paths
# ---------------------------------------------------------------------------
export MM_ARCHIVE_DATA_HOME="/mnt/ht2-nas2/EO_test/openmmlab-archive/dat"
export MM_ARCHIVE_CKPT_HOME="/mnt/htzzb2/EO_test/00-zhumx/Working/checkpoints/universat-chpts/pretrained_chpts"

export CONDA_HOME="/mnt/ht2-nas2/EO_test/miniconda3"
export CONDA_ENV_NAME='zz-openmm'

# ---------------------------------------------------------------------------
# Distributed settings
# ---------------------------------------------------------------------------
CONFIG_NAME=${1:-"universat-base_pastis_lp"}
GPUS=${2:-2}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
PORT=${PORT:-29500}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}

# ---------------------------------------------------------------------------
# Resolve MMSeg root and project paths
# ---------------------------------------------------------------------------
SRCDIR=$PWD
cd "$PWD/../../../"
MMSEG_ROOT=$PWD

# PYTHONPATH must include the MMSeg root so that "projects.universat..." is
# importable, plus the base UniverSat project and the PASTIS sub-project roots.
# export PYTHONPATH="$MMSEG_ROOT":"$SRCDIR/../":"$SRCDIR":"$PYTHONPATH"
export PYTHONPATH="$MMSEG_ROOT":"$PYTHONPATH"

PYINTERPRETER="$CONDA_HOME/envs/$CONDA_ENV_NAME/bin/python3"

WORK_DIR="/mnt/htzzb2/EO_test/00-zhumx/Working/outputs/openmmlab_archive_work_dirs/"$(basename "$MMSEG_ROOT")"/"$(basename "$SRCDIR")"/$CONFIG_NAME"
mkdir -p "$WORK_DIR"

echo "SRCDIR: $SRCDIR"
echo "MMSEG_ROOT: $MMSEG_ROOT"
echo "Config : $SRCDIR/configs/$CONFIG_NAME.py"
echo "GPUs   : $GPUS"
echo "WorkDir: $WORK_DIR"
echo "PYTHONPATH: $PYTHONPATH"

# ---------------------------------------------------------------------------
# Launch with torchrun (recommended) or fall back to torch.distributed.launch
# ---------------------------------------------------------------------------
if command -v torchrun >/dev/null 2>&1; then
    torchrun \
        --nnodes=$NNODES \
        --node_rank=$NODE_RANK \
        --master_addr=$MASTER_ADDR \
        --nproc_per_node=$GPUS \
        --master_port=$PORT \
        "$MMSEG_ROOT/tools/train.py" \
        "$SRCDIR/configs/$CONFIG_NAME.py" \
        --launcher pytorch \
        --work-dir "$WORK_DIR" \
        "${@:3}"
else
    PYTHONPATH="$MMSEG_ROOT":"$SRCDIR/../":"$SRCDIR":"$PYTHONPATH" \
    $PYINTERPRETER -m torch.distributed.launch \
        --nnodes=$NNODES \
        --node_rank=$NODE_RANK \
        --master_addr=$MASTER_ADDR \
        --nproc_per_node=$GPUS \
        --master_port=$PORT \
        "$MMSEG_ROOT/tools/train.py" \
        "$SRCDIR/configs/$CONFIG_NAME.py" \
        --launcher pytorch \
        --work-dir "$WORK_DIR" \
        "${@:3}"
fi