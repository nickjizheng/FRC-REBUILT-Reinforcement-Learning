"""Synchronized playback of two archived team matches. No pose or FUEL synthesis."""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from frc_rebuilt.official_field import HUB_CENTER_Y_M
from frc_rebuilt.rules import FIELD_LENGTH_M, FIELD_WIDTH_M, HUB_FOOTPRINT_M, BUMP_DEPTH_M, BUMP_WIDTH_M
from scripts.rl.team_dashboard import TeamView

BG, FG, SUB, DIM = "#0d1520","#eef5fc","#a4bcd2","#263949"
COLORS = ("#50e3bb","#b19aff","#ffd34f")
WIDTH,HEIGHT = 1600,900
SCALE = 730/FIELD_LENGTH_M
LABELS = dict(shoot="Shooting",collect="Collecting",exit="Leaving",home="Home pickup",
              ferry="Ferrying",**{"return":"Returning"})
N = 1600


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf",size)


def label(d, x,y,text,size=19,color=FG,align="lm",bold=True):
    d.text((x,y),str(text),color,font(size,bold),anchor=align)


def field(d,left):
    cx,cy = left+365,359
    h=FIELD_WIDTH_M*SCALE/2
    d.rectangle((left,cy-h,left+730,cy+h),"#1a2634",outline="#4a6178",width=2)
    for i in range(-8,9):
        x=cx+i*SCALE
        d.line((x,cy-h+2,x,cy+h-2),fill="#455a6e" if not i else "#213142",width=2 if not i else 1)
    for i in range(-3,4):
        y=cy+i*SCALE
        d.line((left+2,y,left+728,y),fill="#213142")
    a=HUB_FOOTPRINT_M*SCALE/2
    half=BUMP_DEPTH_M*SCALE/2
    for side,tint,shade in [(-1,"#4e95e0","#203f60"),(1,"#be6471","#472e40")]:
        x=cx+side*HUB_CENTER_Y_M*SCALE
        for state in (-1,1):
            start=cy+state*a
            end=start+state*BUMP_WIDTH_M*SCALE
            d.rectangle((x-half,min(start,end),x+half,max(start,end)),shade)
            d.line((x,start,x,end),tint,2)
            d.line((x,end,x,cy+state*h),tint,4)
            d.line((x-half,end,x+half,end),tint,3)
        d.rectangle((x-a,cy-a,x+a,cy+a),shade,tint,3)
        d.regular_polygon((x,cy,a*.69),6,30,fill=BG,outline=tint,width=2)
    label(d,left+15,cy-h+23,"HOME",15,"#8ab7eb")
    label(d,cx,cy-h+23,"NEUTRAL",15,SUB,"mm")


def setup(run,indices):
    v=TeamView(run)
    img=Image.new("RGB",(WIDTH,HEIGHT),BG)
    d=ImageDraw.Draw(img)
    label(d,42,43,"Blue alliance   /   Recorded matches",31)
    label(d,800,45,"POSITION  •  HOPPER  •  SCORE",17,SUB,"mm")
    d.line((42,86,1558,86),DIM,4)
    d.line((800,115,800,833),DIM,2)
    games=[]
    for left,i in zip((42,828),indices,strict=True):
        replay=v.replay(i)
        r=replay["result"]
        paths=replay["paths"]
        if (len(paths)!=3 or any(len(p)!=N for p in paths)
                or sum(p[-1][3] for p in paths)!=r["sensor"]):
            raise ValueError("Expected complete 160 s three-robot match with matching sensor")
        games.append((left,paths,r))
        field(d,left)
        layout="Official" if r["layout"]=="official" else "Randomized"
        mode="PPO training" if r["explore"] else "Evaluation"
        label(d,left,122,f"Run {i}   /   {layout}",26)
        label(d,left,154,f"{mode}    ·    Seed {r['seed']}",17,SUB,bold=False)
        label(d,left+616,140,"FUEL",16,SUB,"rm")
        for offset,name,anchor in [(0,"ROBOT","lm"),(224,"PHASE","lm"),(408,"ON BOARD","lm"),(730,"SCORED","rm")]:
            label(d,left+offset,575,name,16,SUB,anchor)
        for j,col in enumerate(COLORS):
            y=624+72*j
            d.line((left,y-28,left+730,y-28),DIM,1)
            label(d,left,y,f"R{j+1}",23,col)
            label(d,left+53,y,("Right trench","Left trench","Behind HUB")[j],19,FG,bold=False)
    d.line((42,822,1558,822),DIM,2)
    label(d,42,857,"Trails show the last 6 s. Yellow rings mark a robot in ferry mode.",19,SUB,bold=False)
    label(d,1558,857,"10 Hz telemetry   /   Individual FUEL positions unavailable",18,SUB,"rm",False)
    return img,games


def frame(bg, games, t):
    img=bg.copy()
    d=ImageDraw.Draw(img)
    label(d,1558,42,f"{t//600}:{t//10%60:02d}.{t%10}    /    2:40",28,FG,"rm")
    d.line((42,86,42+1516*t/(N-1),86),COLORS[0],4)
    for left,paths,r in games:
        label(d,left+730,137,sum(p[t][3] for p in paths),46,COLORS[2],"rm")
        coords=[]
        for j,(p,col) in enumerate(zip(paths,COLORS,strict=True)):
            trail=[(left+365+row[1]*SCALE,359+row[0]*SCALE) for row in p[max(0,t-60):t+1]]
            if len(trail)>1:
                d.line(trail,col,3,joint="curve")
            x,y=trail[-1]
            load,score,phase=p[t][2:]
            coords.append((x,y,phase))
            row=624+72*j
            label(d,left+224,row,LABELS[phase],21,COLORS[2] if phase=="ferry" else FG)
            label(d,left+437,row,load,22,col,"rm")
            a=left+452
            d.rounded_rectangle((a,row-5,a+142,row+5),5,DIM)
            if load:
                d.rounded_rectangle((a,row-5,a+min(142,2*load),row+5),4,col)
            label(d,left+730,row,score,26,FG,"rm")
        for j,(x,y,phase) in enumerate(coords):
            if phase=="ferry":
                d.ellipse((x-25,y-25,x+25,y+25),outline=COLORS[2],width=3)
            d.ellipse((x-18,y-18,x+18,y+18),COLORS[j],BG,2)
            label(d,x,y-1,j+1,20,BG,"mm")
    return img


def export(run,indices,out):
    bg,games=setup(run,indices)
    scores="-".join(str(r["team_score"]) for _,_,r in games)
    dest=out/f"recorded-routes-{scores}.mp4"
    out.mkdir(parents=True,exist_ok=True)
    part=dest.with_suffix(".part.mp4")
    encoder=[imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-loglevel","error","-y",
             "-f","rawvideo","-pix_fmt","rgb24","-s",f"{WIDTH}x{HEIGHT}","-r","10","-i","-",
             "-an","-filter_threads","2","-c:v","libx264","-threads","2","-crf","16",
             "-pix_fmt","yuv420p","-preset","veryfast","-movflags","+faststart",str(part)]
    with subprocess.Popen(encoder,stdin=subprocess.PIPE) as video:
        for t in range(N):
            video.stdin.write(frame(bg,games,t).tobytes())
    if video.returncode:
        raise RuntimeError("Video encoding failed")
    part.replace(dest)
    print(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--indices",type=int,nargs=2,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    export(args.run,args.indices,args.out)
