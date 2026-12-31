# img_0044-video-editing

"365 Days. 1 Match." New Year 2027 vertical edit, 1080x1920, 24 fps.

## Videos

| File | What it is |
|---|---|
| `videos/2027_one_match_edit_v3.mp4` | **Final**, 19.2 s, full quality |
| `videos/HappyNewYear2027.mp4` | Same final, lighter file (17 MB) |
| `videos/2027_for_jailer_theme.mp4` | Final with sound effects only, for adding a song in Instagram |
| `videos/2027_one_match_edit_v2.mp4` | Second version, before the soundtrack was rebuilt |
| `videos/2027_one_match_edit.mp4` | First version, 13.3 s |

Key moments: 2026 blast at 8.4 s, the "7" explodes at 14.4 s (put a song's drop here).

## Code

- `build.sh`: every step from the original clip to the final video. It collects commands that were run one at a time; the script itself has not been run end to end.
- `scripts/tl.py`: timing. `retime.py`: slow motion. `rvm.py`: subject cutout. `render.py`: picture effects.
- `scripts/score2.py`: soundtrack. `sfx.py`: effects-only version. `audio.py`: the older v2 soundtrack.
- `scripts_v1/`: code for the first version.

The original clip is not included. Downloaded models, tools and rendered frames go in `work/`, which git ignores.
