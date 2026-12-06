#!/usr/bin/env bash
# Install the NVIDIA HPC SDK (nvc, the OpenACC compiler) on Ubuntu, Kaggle or Colab.
# It is a large download (several GB) and takes 5-15 minutes.
#
#   bash setup/install_nvhpc.sh                  # newest version in NVIDIA's apt repository
#   NVHPC_PKG=nvhpc-24-11 bash setup/install_nvhpc.sh   # a specific version
#
# CUDA 13 dropped Pascal GPUs (P100, sm_60). If OpenACC builds fail on a P100,
# install an older SDK whose default CUDA is 12.x, for example nvhpc-24-11.
set -euo pipefail
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
KEY=/usr/share/keyrings/nvidia-hpcsdk-archive-keyring.gpg
curl -fsSL https://developer.download.nvidia.com/hpc-sdk/ubuntu/DEB-GPG-KEY-NVIDIA-HPC-SDK | $SUDO gpg --dearmor --yes -o "$KEY"
echo "deb [signed-by=$KEY] https://developer.download.nvidia.com/hpc-sdk/ubuntu/amd64 /" | $SUDO tee /etc/apt/sources.list.d/nvhpc.list > /dev/null
$SUDO apt-get update -y -qq
PKG="${NVHPC_PKG:-$(apt-cache search --names-only '^nvhpc-[0-9]+-[0-9]+$' | awk '{print $1}' | sort -V | tail -1)}"
echo "Installing $PKG"
DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq "$PKG"
BIN=$(ls -d /opt/nvidia/hpc_sdk/Linux_x86_64/*/compilers/bin | sort -V | tail -1)
echo
echo "Installed. Add the compilers to PATH:"
echo "  export PATH=$BIN:\$PATH"
echo "In a notebook:  import os; os.environ['PATH'] = '$BIN:' + os.environ['PATH']"
