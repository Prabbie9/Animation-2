# Four Seasons Duel – progress note
Goal: 30 s wordless ink-wash samurai short, 1920x1080@30, MP4 with sound. Delivered at `out/duel.mp4`.
## Pipeline (all in src/, plain Python: numpy, numba, opencv, scipy – `pip install numpy numba opencv-python-headless scipy pillow`)
- human.py  CC0 MakeHuman body (assets/mh) with age targets | pose.py stance->IK skeleton | cloth.py kimono/hakama XPBD sim
- figure.py samurai geometry, face strokes, hair strands, sword | painter.py pose -> ink painting | ink.py brush/paper engine
- t_fig.py still test sheet: `python3 src/t_fig.py out.png A:young:chudan:0,B:old:jodan:20 [fov] [head]`
## Status
- [x] brush engine, bodies, cloth, faces, still paintings look good
- [ ] world (seasons) [ ] choreography [ ] effects/transitions [ ] sound [ ] final render + check
