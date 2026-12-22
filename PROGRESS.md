# Four Seasons Duel – progress note
Goal: 30 s wordless ink-wash samurai short, 1920x1080@30, MP4 with sound. Delivered at `out/duel.mp4`.
## Pipeline (all in src/, plain Python: numpy, numba, opencv, scipy – `pip install numpy numba opencv-python-headless scipy pillow`)
- human.py  CC0 MakeHuman body (assets/mh) with age targets | pose.py stance->IK skeleton | cloth.py kimono/hakama XPBD sim
- figure.py samurai geometry, face strokes, hair strands, sword | painter.py pose -> ink painting | ink.py brush/paper engine
- t_fig.py still test sheet: `python3 src/t_fig.py out.png A:young:chudan:0,B:old:jodan:20 [fov] [head]`
- world.py painted seasons | motion.py choreography (frames 0-900) | sim.py cloth takes -> out/cache/takes | film.py shots, trails, weather, bleeds
- sound.py synthesised soundtrack | build.sh joins everything
## Rebuild
1. `cd src && python3 sim.py`  (40 s, only if out/cache/takes is missing or motion changed)
2. `python3 src/film.py seg 0 900`  (resumable: skips frames already in out/frames; delete frames to redo them)
3. `python3 src/sound.py && bash build.sh` (encodes one segment per scene in out/segments, joins to out/duel.mp4)
Scenes: spring 0-204, summer 204-387, autumn 387-558, winter 558-714, epilogue 714-900.
Scene segments are committed in out/segments: build.sh reuses them when the frames are missing, so finished scenes never need re-rendering.
Only run one render at a time (4 workers x 2.7 GB; two at once runs out of memory).
## Status
- [x] brush engine, bodies, cloth, faces, still paintings
- [x] world, choreography, effects, season bleeds
- [x] sound (one flute note only, at 25.6 s, swelling as the children take the stance)
- [x] every 9th frame of the film reviewed: trails now crescents, armholes closed, close-ups polished; only cuts leave ink, not wind-ups; petal rests on the blade at f172
- [x] full render, every scene checked as a frame sequence, pop check (`python3 src/pops.py`) clean
- [x] joined and verified: out/duel.mp4 (1920x1080, 30 fps, 900 frames, 30.0 s, AAC stereo), sound in sync with all clashes
DONE. Nothing pending. To change something: edit, delete the affected frames in out/frames (or all of a scene's), re-run steps 2-3.
Frames are not in git, so re-doing part of a scene on a fresh machine means rendering that whole scene (steps 1-3).
