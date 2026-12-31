rm -rf prev; mkdir prev; for i in $@; do ffmpeg -v error -y -i out/$(printf %04d $i).png -vf scale=360:-1 prev/$(printf %04d $i).png; done
ffmpeg -v error -y -pattern_type glob -i 'prev/*.png' -vf tile=6x3 -frames:v 1 sheet.jpg
