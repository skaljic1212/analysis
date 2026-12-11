#!/usr/bin/env bash
# Download the large files that don't fit in git (needs: pip install gdown).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models input_videos
dl() { [ -f "$2" ] && echo "have $2" || gdown -q -O "$2" "https://drive.google.com/uc?id=$1"; }
dl 1BahaQ-U5Wxkmz9xcK5NRn4koFpV-tbya models/best.pt          # player/ball/referee detector
dl 1aDfTlM0zz4jMxbvkIx3Ro3PLZjRzhLZT models/ball.pt          # dedicated ball detector
dl 1S80r2fIoa7ZjSjPaWZqK3G5RcZ4tek8H input_videos/08fd33_4.mp4
# Pitch keypoint model (32 landmarks) from roboflow/sports (MIT license)
dl 1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf models/pitch.pt
