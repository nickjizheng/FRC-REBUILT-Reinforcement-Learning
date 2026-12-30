"""Export the measured 10 Hz spectator view with its four synchronized feeds."""
import argparse
import json
from pathlib import Path
import subprocess


def stamp(tick):
    return f"0:{tick//600:02d}:{tick//10%60:02d}.{tick%10}0"


def titles(rows, title):
    lines = ["""[Script Info]
ScriptType: v4.00+
PlayResX: 1152
PlayResY: 812
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Text,Segoe UI,23,&H00F6F4F0,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"""]
    def put(a, b, x, y, text, size=23, color="F6F4F0", align=5):
        line = rf"{{\an{align}\pos({x},{y})\fs{size}\1c&H{color}&}}{text}"
        lines.append(f"Dialogue: 0,{stamp(a)},{stamp(b)},Text,,0,0,0,,{line}")
    n = len(rows)
    put(0,n,20,23,title,21,"EAD5B9",4)
    for i,name in enumerate(("INTAKE   /   FRONT","SHOOTER   /   REAR","NAVIGATION   /   LEFT","RIGHT")):
        put(0,n,144+i*288,635,name,16,"EAD5B9")
    for i,row in enumerate(rows):
        t,phase,_,_,load,shots,goals = row[:7]
        put(i,i+1,377,23,f"{t/10:05.1f} s")
        put(i,i+1,530,23,phase.replace("_"," ").capitalize(),23,"CBE782")
        put(i,i+1,755,23,f"Held   {load}      Shots   {shots}",21)
        put(i,i+1,1130,23,f"{goals}  FUEL",27,"77D2FF",6)
    return "\n".join(lines)+"\n"


def export(folder):
    import imageio_ffmpeg
    folder = folder.resolve()
    rows = json.loads((folder/"path.json").read_text())
    if not rows or len(rows) != int((folder/"complete").read_text()):
        raise ValueError("An entire published replay is required")
    if (folder/"original_tail.json").is_file():
        title, name = "ORIGINAL   /   FINAL VOLLEY", "original-final-volley.mp4"
    elif (folder/"recorded.json").is_file():
        meta=json.loads((folder/"recorded.json").read_bytes())
        if meta.get("control") == "route":
            title = "ROUTE " + meta["reference"].split("_")[0] + "   /   PHYSX RERUN"
            name = "recorded-route-physics.mp4"
        else:
            title, name = "ORIGINAL   /   FULL MATCH", "full-match.mp4"
    elif (folder/"physical.json").is_file():
        meta = json.loads((folder/"physical.json").read_bytes())
        if meta.get("control") == "route":
            title = "ROUTE " + meta["source"].split("_")[0] + "   /   LIVE PHYSICS"
            name = "recorded-route-physics.mp4"
        else:
            title, name = "PHYSX RERUN   /   OFFICIAL", "full-physical-rerun.mp4"
    else:
        raise ValueError("A physical recording is required")
    if any(row[0] != rows[0][0]+i or not (folder/"frames"/f"{i:04d}.jpg").exists()
           for i,row in enumerate(rows)):
        raise ValueError("Non-contiguous frame sequence")
    (folder/"counters.ass").write_text(titles(rows,title),encoding="utf8")
    filters = ("[0:v]split=2[a][b];[a]crop=1152:576:0:0,pad=1152:650:0:46:0x0F1822[top];"
               "[b]crop=1152:162:0:576[bottom];[top][bottom]vstack,ass=counters.ass,format=yuv420p[v]")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-nostdin","-y",
                    "-threads","2","-framerate","10","-i","frames/%04d.jpg","-filter_complex_threads","2",
                    "-filter_complex",filters,"-map","[v]","-frames:v",str(len(rows)),"-an","-c:v","libx264",
                    "-threads","2","-crf","17","-preset","veryfast","-movflags","+faststart","output.part.mp4"],
                   cwd=folder,check=True)
    (folder/"output.part.mp4").replace(folder/name)
    print(folder/name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    export(p.parse_args().out)
