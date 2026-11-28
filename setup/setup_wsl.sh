#!/usr/bin/env bash
# =====================================================================
# setup_wsl.sh
# Instala ROCm + PyTorch para a RX 9060 XT dentro do Ubuntu 24.04 ou 22.04 (WSL2)
# Baseado no guia oficial da AMD: "Install PyTorch for Radeon GPUs on WSL" (ROCm 7.2)
#
# Como rodar (dentro do Ubuntu, NAO como root):
#   bash setup_wsl.sh
# =====================================================================
set -euo pipefail

VENV="$HOME/ia-env"
WHEELS="https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2"

passo() { echo; echo "==================== $1 ===================="; }

# ---------------------------------------------------------------------
passo "0. Conferindo o sistema"
# ---------------------------------------------------------------------
. /etc/os-release
echo "Sistema: $PRETTY_NAME"
# Ubuntu 24.04 (noble) usa Python 3.12 -> wheels "cp312"
# Ubuntu 22.04 (jammy) usa Python 3.10 -> wheels "cp310"
case "${VERSION_CODENAME:-}" in
  noble) PY=cp312 ;;
  jammy) PY=cp310 ;;
  *)
    echo "ATENCAO: este script funciona no Ubuntu 24.04 ou 22.04."
    echo "Instale com:  wsl --install -d Ubuntu-24.04   (no PowerShell do Windows)"
    exit 1 ;;
esac
ROCM_DEB="https://repo.radeon.com/amdgpu-install/7.2/ubuntu/${VERSION_CODENAME}/amdgpu-install_7.2.70200-1_all.deb"
echo "Usando wheels Python: $PY"
if [ "$(id -u)" -eq 0 ]; then
  echo "Rode como seu usuario normal (sem sudo). O script pede a senha quando precisar."
  exit 1
fi
if [ ! -e /dev/dxg ]; then
  echo "ATENCAO: /dev/dxg nao existe. O WSL nao esta enxergando a GPU."
  echo "Confira se o driver AMD Adrenalin para WSL2 esta instalado no Windows e rode 'wsl --update'."
  exit 1
fi

# ---------------------------------------------------------------------
passo "1. Pacotes basicos do Ubuntu"
# ---------------------------------------------------------------------
sudo apt update
sudo apt install -y wget python3-pip python3-venv python3-dev

# ---------------------------------------------------------------------
passo "2. Instalador da AMD (amdgpu-install)"
# ---------------------------------------------------------------------
cd /tmp
wget -q --show-progress -O amdgpu-install.deb "$ROCM_DEB"
sudo apt install -y ./amdgpu-install.deb

# ---------------------------------------------------------------------
passo "3. ROCm para WSL (pode demorar uns 10 minutos)"
# ---------------------------------------------------------------------
# usecase=wsl,rocm -> instala o runtime que conversa com o driver do Windows
# --no-dkms        -> no WSL quem controla a GPU e o driver do Windows, nao o kernel do Linux
sudo amdgpu-install -y --usecase=wsl,rocm --no-dkms

echo
echo "GPUs que o ROCm enxerga:"
/opt/rocm/bin/rocminfo | grep -E "Marketing Name|Name: +gfx" || true

# ---------------------------------------------------------------------
passo "4. Ambiente virtual Python em $VENV"
# ---------------------------------------------------------------------
# venv = uma "caixa" isolada de bibliotecas, pra nao misturar com o Python do sistema
python3 -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install --upgrade pip wheel

# ---------------------------------------------------------------------
passo "5. PyTorch compilado para ROCm (wheels oficiais da AMD)"
# ---------------------------------------------------------------------
pip uninstall -y torch torchvision torchaudio triton 2>/dev/null || true
pip install \
  "$WHEELS/torch-2.9.1%2Brocm7.2.0.lw.git7e1940d4-${PY}-${PY}-linux_x86_64.whl" \
  "$WHEELS/torchvision-0.24.0%2Brocm7.2.0.gitb919bd0c-${PY}-${PY}-linux_x86_64.whl" \
  "$WHEELS/torchaudio-2.9.0%2Brocm7.2.0.gite3c6ee2b-${PY}-${PY}-linux_x86_64.whl" \
  "$WHEELS/triton-3.5.1%2Brocm7.2.0.gita272dfa8-${PY}-${PY}-linux_x86_64.whl"

# ---------------------------------------------------------------------
passo "6. Correcao do runtime para WSL (passo do guia da AMD)"
# ---------------------------------------------------------------------
# O PyTorch vem com uma copia propria da libhsa-runtime64, que nao funciona no WSL.
# Apagando ela, ele passa a usar a versao do ROCm para WSL instalada no passo 3.
location=$(pip show torch | grep Location | awk -F ": " '{print $2}')
rm -f "$location"/torch/lib/libhsa-runtime64.so*

# ---------------------------------------------------------------------
passo "7. Bibliotecas extras"
# ---------------------------------------------------------------------
pip install matplotlib pandas scikit-learn jupyter

# ---------------------------------------------------------------------
passo "8. Teste final"
# ---------------------------------------------------------------------
python -c 'import torch' 2>/dev/null && echo "import torch: OK" || echo "import torch: FALHOU"
python -c "import torch; print('GPU disponivel:', torch.cuda.is_available())"
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0))" || true

echo
echo "Pronto! Para usar o ambiente nas proximas vezes:"
echo "  source ~/ia-env/bin/activate"
