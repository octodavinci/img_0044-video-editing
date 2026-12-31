#!/usr/bin/env bash
# Rebuild the final video from the original clip:  ./build.sh path/to/clip.mp4
# Needs ffmpeg, curl, unzip, python3 with numpy scipy opencv-python-headless pillow onnxruntime soundfile
set -euo pipefail
clip=$(realpath "$1"); root=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$root/work"; cd "$root/work"
mkdir -p src matte pad seq mseq out models rife scripts; cp "$root"/scripts/* scripts/
ffmpeg -v error -y -i "$clip" -vf "scale=720:1280:in_color_matrix=smpte170m" src/%04d.png
ffmpeg -v error -y -i src/%04d.png -vf "pad=768:1280:24:0,fillborders=24:24:0:0:mode=smear" pad/%04d.png
[ -f Anton.ttf ] || curl -sSfL -o Anton.ttf https://raw.githubusercontent.com/google/fonts/main/ofl/anton/Anton-Regular.ttf
[ -f models/rvm.onnx ] || curl -sSfL -o models/rvm.onnx https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50_fp32.onnx
if [ ! -d rife/rife-ncnn-vulkan-20221029-ubuntu ]; then
  curl -sSfL -o rife/r.zip https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-ubuntu.zip
  (cd rife && unzip -qo r.zip)
fi
chmod +x rife/rife-ncnn-vulkan-20221029-ubuntu/rife-ncnn-vulkan
python3 scripts/rvm.py 1 240 0          # cut her out of every frame
python3 scripts/retime.py               # speed changes and slow motion
pids=(); for k in 0 1 2 3; do python3 scripts/render.py r $k 4 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
python3 scripts/score2.py               # soundtrack (scripts/sfx.py: effects only)
ffmpeg -v error -y -framerate 24 -i out/%04d.png -i score2.wav -c:v libx264 -preset fast -crf 17 -maxrate 25M -bufsize 40M \
  -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -c:a aac -b:a 256k -movflags +faststart final.mp4
echo "Done: $PWD/final.mp4"
