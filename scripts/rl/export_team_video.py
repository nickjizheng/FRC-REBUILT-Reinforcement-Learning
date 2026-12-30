"""Export a recorded team match with a field scoreboard, bare field, or camera strip."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

import numpy as np

if __name__=="__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root/"src")]

from frc_rebuilt.rl.team_timing import AUTO_TICKS, HZ, MATCH_FRAMES, active_tick, frame_count

COLORS=("BBE350","FF9AB1","4FD3FF")  # ASS uses BGR
POSITIONS=("RIGHT","LEFT","HUB")
PHASES={"home":"Home pickup","exit":"Exit","ferry":"Ferry","return":"Return","collect":"Collect","shoot":"Shoot",
        "disabled":"Disabled"}


def stamp(tick):
    return f"0:{tick//600:02d}:{tick//10%60:02d}.{tick%10}0"


def rapid_return(track,tick):
    """Verify a same-ID traversal when a 30 Hz queue visit fits between 10 Hz samples.

    Require downward blue rim entry, overlap with the throat opening and
    that same FUEL at a neutral-side exit on the credited tick.
    """
    from frc_rebuilt.isaac_scene import HubRouter as Hub
    from frc_rebuilt.rules import FUEL_RADIUS_M
    if tick < 2 or tick >= len(track):
        return False
    hub=Hub.HUBS["blue"]
    a,b,c=track[tick-2:tick+1]
    if not (a[2]>Hub.RIM_Z and Hub.EXIT_Z<b[2]<=Hub.THROAT_Z+FUEL_RADIUS_M):
        return False
    for z,apothem in ((Hub.RIM_Z,Hub.RIM_APOTHEM),(Hub.THROAT_Z,Hub.THROAT_APOTHEM)):
        # A ball straddling the sensor at the last sample may complete
        # the crossing on the first 30 Hz substep. Use its observed XY,
        # never interpolate across the discontinuity to the chute.
        x,y,_=a+(b-a)*min(1.,(a[2]-z)/(a[2]-b[2]))
        radius=max(abs(x),.5*abs(x)+np.sqrt(.75)*abs(y-hub["sensor_y"]))
        if radius>apothem-FUEL_RADIUS_M+.005:
            return False
    # Allow sub-frame chute motion, up to one ball radius laterally.
    return (min(abs(c[0]-x) for x in Hub.EXIT_X)<=FUEL_RADIUS_M and
            -.011<=c[1]-hub["exit_y"]<=.13 and abs(c[2]-Hub.EXIT_Z)<=FUEL_RADIUS_M)


def read(run,index,out):
    def digest(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f,"sha256").hexdigest()
    result=json.loads((run/f"{index:04}_result.json").read_bytes())
    capture=json.loads((run/f"{index:04}_capture.json").read_bytes())
    render=json.loads((out/"team_render.json").read_bytes())
    archive=Path(capture["archive"])
    pause = result.get("pause_ticks",0)
    N = frame_count(pause)
    if (capture.get("pause_ticks",0)!=pause or render["frames"]!=N
            or digest(archive)!=render["sha256"] or capture["frames"]!=N or result["index"]!=index
            or result["verified"]!=render["scores"] or result["team_score"]!=sum(render["scores"])
            or result["sensor"]!=result["team_score"] or capture["sensor"]!=result["sensor"]):
        raise ValueError("Team counter, sensor or physical recording mismatch")
    data=np.load(archive,mmap_mode="r",allow_pickle=False)
    from scripts.rl.render_team_record import validate
    validate(data)
    if len(data)!=N or (pause and capture.get("sensor_events") is None):
        raise ValueError("Missing recorded ticks or raw HUB triggers")
    if pause:
        auto = data["goals"][AUTO_TICKS+pause]
        if auto.tolist()!=result.get("auto_goals") or int(auto.sum())!=result.get("auto_score"):
            raise ValueError("AUTO score differs from the end of the disabled interval")
    screen=np.array(json.loads((out/"screen.json").read_bytes()))
    focus=np.array(json.loads((out/"focus.json").read_bytes()))
    if (focus.shape!=(N,) or screen.shape!=(N,3,2) or not np.isin(focus,[0,1,2]).all()
            or not np.isfinite(screen).all() or not np.isin(data["phase"],list(PHASES)).all()):
        raise ValueError("Camera overlays are incomplete")
    events=np.zeros((N,3),int)
    for ev in capture["events"]:
        if not 1<=ev["tick"]<N or not 0<=ev["robot"]<3:
            raise ValueError("Invalid event coordinates")
        if pause and AUTO_TICKS<ev["tick"]<=AUTO_TICKS+pause and ev.get("launch"):
            raise ValueError("Ferry launch during disabled interval")
        events[ev["tick"],ev["robot"]]+=len(ev["goal"])
    if not np.array_equal(np.cumsum(events,axis=0),data["goals"]):
        raise ValueError("A credited goal did not match the event archive")
    pos=data["fuel"][:,0]
    parked=(pos[:,:,0]>8.5)&(pos[:,:,2]<-1.6)
    entries=parked[1:]&~parked[:-1]
    triggers=capture.get("sensor_events")
    seen=set()
    rapid=[]
    for ev in capture["events"]:
        tick=ev["tick"]
        for ball in ev["goal"]:
            if not 1<=tick<N or not 0<=ball<entries.shape[1] or (tick,ball) in seen:
                raise ValueError("Goal does not match a unique physical FUEL arrival")
            if not entries[tick-1,ball]:
                if triggers is None and not rapid_return(pos[:,ball],tick):
                    raise ValueError(f"Goal does not match a unique physical FUEL arrival at {tick}, ID {ball}")
                rapid.append(dict(tick=tick,ball=ball))
            seen.add((tick,ball))
    if triggers is not None and (len(triggers)!=len(seen) or set(map(tuple,triggers))!=seen):
        raise ValueError("Blue HUB trigger IDs and credited arrivals differ")
    result.update(frames=N,seconds=N//HZ,sha256=render["sha256"],all_queue_entries=int(entries.sum()),
                  rapid_returns=rapid,raw_triggers_checked=triggers is not None,verified_goal_events=len(seen),
                  camera_frames=np.bincount(focus,minlength=3).tolist())
    return data,focus,screen,result


def captions(height):
    lines=[f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1152
PlayResY: {height}
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Text,Segoe UI,22,&H00F6F4F0,&H00FFFFFF,&H0022180F,&H0022180F,-1,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"""]
    def put(a,b,x,y,label,size=21,color="F6F4F0",align=5,edge=0):
        text=rf"{{\an{align}\pos({x},{y})\fs{size}\bord{edge}\1c&H{color}&}}{label}"
        lines.append(f"Dialogue: 0,{stamp(a)},{stamp(b)},Text,,0,0,0,,{text}")
    return lines,put


def hub_label(tick,parity):
    from frc_rebuilt.rules import hub_active_at, fuel_score_is_eligible
    if hub_active_at("blue",tick/10,parity):
        return "HUB ACTIVE","BBE350"
    if fuel_score_is_eligible("blue",tick/10,parity):
        return "SCORING GRACE","77D2FF"
    return "HUB INACTIVE","C5B5AB"


def field_scoreboard(data,parity):
    """All graphics stay in the 72 px header above the original field frame."""
    from frc_rebuilt.rules import MATCH_SEGMENTS
    lines,put=captions(648)
    N = len(data)
    pause = N-MATCH_FRAMES
    def bar(a,b,x,y,w,h,color):
        shape=rf"{{\p1}}m 0 0 l {w} 0 {w} {h} 0 {h}{{\p0}}"
        put(a,b,x,y,shape,16,color,7)

    bar(0,N,24,17,5,38,"FFAE59")
    put(0,N,44,36,"BLUE",21,"FFCA84",4)
    put(0,N,170,35,"FUEL",17,"EAD5B9",4)
    # Segments show elapsed time in each official match phase. Draw the
    # advancing line below the clock, separated by small gaps at boundaries.
    for s in MATCH_SEGMENTS:
        start,end = int(10*s.start_s),int(10*s.end_s)
        x = 336 + round(start*.3)
        length = round((end-start)*.3)-3
        if start>=AUTO_TICKS:
            start,end=start+pause,end+pause
        bar(0,N,x,49,length,4,"584330")
        put(start,end,336,26,s.phase.value.replace("_"," ").upper(),20,"F6F4F0",4)
        if end<N:
            bar(end,N,x,49,length,4,"FFAE59")
        for t in range(start,end):
            w=round(length*(t-start+1)/(end-start))
            if w:
                bar(t,t+1,x,49,w,4,"FFAE59")
    if pause:
        put(AUTO_TICKS,AUTO_TICKS+pause,336,26,"DISABLED",20,"77D2FF",4)
    put(0,N,814,26,"/  2:40",19,"EAD5B9",6)
    for t,row in enumerate(data):
        game = active_tick(t,pause)
        put(t,t+1,157,34,int(row["goals"].sum()),37,"77D2FF",6)
        put(t,t+1,744,25,f"{game//600}:{game//10%60:02d}.{game%10}",23,"F6F4F0",6)
        status,color=hub_label(game,parity)
        if AUTO_TICKS<=t<AUTO_TICKS+pause:
            status,color="AUTO GRACE","77D2FF"
        put(t,t+1,1126,36,status,22,color,6)
    return "\n".join(lines)+"\n"


def overlays(data,focus,screen,runlabel):
    N = len(data)
    lines,put=captions(842)
    put(0,N,20,20,runlabel,16,"EAD5B9",4)
    put(0,N,1130,20,"TEAM  /  FUEL",16,"EAD5B9",6)
    for i,side in enumerate(POSITIONS):
        put(0,N,200+i*240,21,f"R{i+1}   {side}",18,COLORS[i],4)
    for t,row in enumerate(data):
        def show(*args):
            put(t,t+1,*args)
        game=active_tick(t,N-MATCH_FRAMES)
        show(20,48,f"{game//600}:{game//10%60:02d}.{game%10}  /  2:40",23,"F6F4F0",4)
        show(1130,46,str(int(row["goals"].sum())),34,"77D2FF",6)
        active=int(focus[t])
        for i,r in enumerate(row):
            x=200+i*240
            show(x+201,21,f'{r["goals"]} scored',18,"F6F4F0",6)
            show(x,47,PHASES[r["phase"]],19,"F6F4F0",4)
            show(x+201,47,f'{r["load"]} held',18,"EAD5B9",6)
            sx,sy=screen[t,i]
            x0=int(np.clip(sx+22,20,1132))
            y0=int(np.clip(sy+70-26,87,628))
            show(x0,y0,"R"+str(i+1),20 if i==active else 17,COLORS[i],5,2)
        for k,cam in enumerate(("INTAKE  /  FRONT","SHOOTER  /  REAR","NAV  /  LEFT","RIGHT")):
            show(144+k*288,663,f"R{active+1}    {cam}",17,COLORS[active])
    return "\n".join(lines)+"\n"


def export(run,index,out,view="field"):
    import imageio_ffmpeg
    data,focus,screen,result=read(run,index,out)
    N = len(data)
    if int((out/"complete").read_text())!=N or any(not (out/"frames"/f"{t:04d}.jpg").is_file() for t in range(N)):
        raise ValueError("Wait for all recorded frames")
    route=result.get("control")=="route"
    trial="all_transfers" in result
    title=(f"FERRY TRIAL  /  {index:02d}" if trial else
           ("ROUTE" if route else "POLICY")+f" {index:02d}  /  RERUN")
    if result.get("pause_ticks"):
        mode="FIXED POLICY" if result.get("rollout_only") else ("PPO" if result["explore"] else "EVAL")
        title=f"AUTO + {mode}  /  {index:02d}"
    if view=="cameras":
        (out/"counts.ass").write_text(overlays(data,focus,screen,title),encoding="utf8")
        filters=("[0:v]split=2[a][b];[a]crop=1152:576:0:0,pad=1152:680:0:70:0x0F1822[top];"
                 "[b]crop=1152:162:0:576[bottom];[top][bottom]vstack,ass=counts.ass,format=yuv420p[v]")
    elif view=="field":
        (out/"field.ass").write_text(field_scoreboard(data,result["parity"]),encoding="utf8")
        filters="[0:v]crop=1152:576:0:0,pad=1152:648:0:72:0x0F1822,ass=field.ass,format=yuv420p[v]"
    elif view=="bare":
        filters="[0:v]crop=1152:576:0:0,format=yuv420p[v]"
    else:
        raise ValueError("Unknown replay view")
    part=f"team-{view}.part.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-loglevel","error","-y","-threads","2",
                    "-framerate","10","-i","frames/%04d.jpg","-filter_complex_threads","2",
                    "-filter_complex",filters,"-map","[v]","-frames:v",str(N),"-an","-c:v","libx264",
                    "-crf","17","-preset","veryfast","-threads","2","-movflags","+faststart",part],
                   cwd=out,check=True)
    kind="trial" if trial else "rerun"
    suffix="" if view=="cameras" else "-"+view
    name=f'team-{index:02}-{kind}-{result["team_score"]}{suffix}.mp4'
    (out/part).replace(out/name)
    result.update(video=name,view=view)
    result.setdefault("control","route" if route else "policy")
    if view!="cameras":
        result.pop("camera_frames")
    (out/f"verification{suffix}.json").write_text(json.dumps(result,indent=2))
    print(out/name)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--index",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--view",choices=("field","bare","cameras"),default="field")
    args=p.parse_args()
    export(args.run,args.index,args.out,args.view)
