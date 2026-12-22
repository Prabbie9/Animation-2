#!/bin/bash
# Encode one segment per scene (skips segments that are already up to date), join, add sound.
set -e
cd "$(dirname "$0")"
mkdir -p out/segments
FF=$(command -v ffmpeg || python3 -c "import imageio_ffmpeg as i;print(i.get_ffmpeg_exe())")
: > out/segments/list.txt
while read -r name a b; do
  o=out/segments/$name.mp4
  ok=1; fs=()
  for ((i=a;i<b;i++)); do f=$(printf out/frames/%04d.png $i); fs+=("$f"); [ -s "$f" ] || { ok=0; miss=$i; break; }; done
  if [ $ok = 0 ]; then
    # frames not on this machine: a finished segment is good enough
    [ -s "$o" ] || { echo "$name: frame $miss missing and no finished segment"; [ -n "$PARTIAL" ] && continue; exit 1; }
  elif [ ! -s "$o" ] || [ -n "$(find "${fs[@]}" -newer "$o" -print -quit)" ]; then
    "$FF" -y -v error -framerate 30 -start_number "$a" -i out/frames/%04d.png -frames:v $((b-a)) \
      -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
      -c:v libx264 -preset slow -crf 19 -g 30 -video_track_timescale 30000 "$o" </dev/null
  fi
  echo "file '$name.mp4'" >> out/segments/list.txt
  echo "$name ok"
done <<L
1_spring 0 204
2_summer 204 387
3_autumn 387 558
4_winter 558 714
5_epilogue 714 900
L
[ -n "$PARTIAL" ] && exit 0   # PARTIAL=1 ./build.sh: only encode the scenes that are complete
"$FF" -y -v error -f concat -safe 0 -i out/segments/list.txt -i out/sound.wav -c:v copy -c:a aac -b:a 256k -t 30 -movflags +faststart out/duel.mp4
ls -la out/duel.mp4
