"""Play a 10 Hz reconstruction, measured final volley, or growing PhysX rerun."""
import argparse
import json
import time
from pathlib import Path
import tkinter as tk
from PIL import Image, ImageTk

NAVY = "#0d1824"
SLATE = "#21374b"
PALE = "#a9bfd3"
GOLD = "#ffcf63"
MINT = "#71e8d4"


def segments(rows, *, by_volley=False):
    """Find completed scoring trips and extended pauses between launches."""
    starts = [i for i, row in enumerate(rows)
              if row[1] == "exit" and (not i or rows[i - 1][1] != "exit")]
    cycles = []
    ranges=list(zip(starts, starts[1:] + [len(rows)]))
    # A ball can score after the robot starts driving out for the next trip.
    # In a completed re-drive the next trigger provides an unambiguous cut.
    cuts=[next((i for i in range(a,b) if rows[i][1]=="shoot"),None) for a,b in ranges]
    for j,(a,b) in enumerate(ranges):
        count = rows[b - 1][6] - rows[a][6]
        if by_volley and None not in cuts:
            end=cuts[j+1] if j+1<len(cuts) else len(rows)
            count=rows[end-1][6]-rows[cuts[j]][6]
        if count:
            cycles.append((a, b, count))
    waits = {}
    start = None
    for i, row in enumerate(rows):
        if row[1] != "shoot":
            start = None
        elif start is None or row[5] != rows[i - 1][5]:
            if start is not None and i - start > 40:
                for j in range(start + 15, i - 4):
                    waits[j] = i - 4
            start = i
    return cycles, waits


class Replay:
    def __init__(self, out):
        self.out = out
        marker = out / "physical.json"
        self.physical = json.loads(marker.read_bytes()) if marker.is_file() else None
        self.route = bool(self.physical and self.physical.get("control") == "route")
        record = out / "recorded.json"
        recorded = json.loads(record.read_bytes()) if record.is_file() else {}
        self.route_archive = recorded.get("control") == "route"
        self.tail = self.physical is None and (out / "original_tail.json").is_file()
        self.complete = self.physical is None
        self.next_poll = 0.
        self.published = None
        self.rows = json.loads((out / "path.json").read_bytes()) if self.complete else []
        self.end = len(self.rows) - 1
        self.duration = int(self.physical["ticks"]) if self.physical else self.end
        self.cycles, self.waits = ([], {}) if self.tail else segments(self.rows,by_volley=self.route_archive)
        self.frame = -1
        self.clock = 0.
        self.paused = False
        self.speed = 1.
        self.buffering = False
        self.last_request = None
        self.win = tk.Tk()
        if self.route_archive:
            self.win.title("FRC   /   Isaac Sim     •     Physical route rerun")
        elif self.route:
            self.win.title("FRC   /   Isaac Sim     •     282 route with live FUEL physics")
        elif self.physical:
            self.win.title("FRC   /   Isaac Sim     •     PhysX rerun")
        elif self.tail:
            self.win.title("FRC   /   Isaac Sim     •     Original final volley")
        else:
            self.win.title(f"FRC   /   Isaac Sim     •     {self.rows[-1][6]} FUEL    |    Full match replay")
        self.win.configure(bg=NAVY)
        self.win.resizable(False, False)
        self.w = self.win
        scale = min(1., (self.w.winfo_screenwidth() - 54) / 1152,
                    (self.w.winfo_screenheight() - 110) / 878)
        self.width = width = 4 * int(288 * scale)
        self.height = round(width * 738 / 1152)
        self.zoom = width/1152

        def bar(h, bg=NAVY):
            box = tk.Frame(self.w, bg=bg, width=width, height=round(h*self.zoom))
            box.pack()
            box.pack_propagate(False)
            return box

        def label(parent, text, size, color="white", side="left", pad=10):
            item = tk.Label(parent, bg=parent["bg"], fg=color, bd=0, text=text,
                            font=("Segoe UI", -round(size*self.zoom), "bold"))
            item.pack(side=side, padx=round(pad*self.zoom))
            return item

        def button(parent, text, fn, n, side="left"):
            item = tk.Button(parent, text=text, command=fn, width=n, bd=0, relief="flat",
                             bg=SLATE, fg="white", activebackground="#44647c",
                             activeforeground="white", cursor="hand2", takefocus=0,
                             font=("Segoe UI", -round(15*self.zoom), "bold"),
                             padx=0, pady=round(4*self.zoom))
            item.pack(side=side, padx=round(4*self.zoom))
            return item

        top = bar(45)
        heading = "PhysX RERUN" if self.physical else "FULL MATCH"
        if self.route_archive:
            heading = "PhysX RERUN"
        if self.route:
            heading = "ROUTE  " + self.physical["source"].split("_")[0]
        label(top, "Original final volley" if self.tail else heading, 15, PALE, pad=14)
        self.timer = label(top, "", 19)
        self.phase = label(top, "", 18, MINT)
        self.score = label(top, "", 21, GOLD, "right", 15)
        self.stats = label(top, "", 17, "white", "right")
        self.image = tk.Canvas(self.w, width=width, height=self.height, bg=NAVY,
                               highlightthickness=0, bd=0)
        self.image.pack()
        self.bitmap = self.image.create_image(0, 0, anchor="nw")
        for j, name in enumerate(("01   INTAKE  /  FRONT", "02   SHOOTER  /  REAR",
                                  "03   NAVIGATION  /  LEFT", "04   RIGHT")):
            x = j*width//4
            y = width//2
            self.image.create_rectangle(x, y-25*self.zoom, x+width//4, y, fill=NAVY, outline=SLATE)
            self.image.create_text(x+width//8, y-13*self.zoom, text=name, fill="#dfedf6",
                                   font=("Segoe UI", -round(13*self.zoom), "bold"))
            if j:
                self.image.create_line(x, y, x, self.height, fill=NAVY, width=2)
        self.track = tk.Canvas(self.w, width=width, height=round(22*self.zoom), highlightthickness=0,
                               bg=NAVY, bd=0, cursor="hand2")
        self.track.pack()
        mid = round(11*self.zoom)
        self.track.create_line(8, mid, width-8, mid, fill=SLATE, width=5)
        self.progress = self.track.create_line(8, mid, 8, mid, fill=MINT, width=5)
        self.handle = self.track.create_oval(0, 0, 1, 1, fill=MINT, outline="")
        def scrub(event):
            self.seek(round(self.duration * (event.x - 8)/(width-16)))
        self.track.bind("<Button-1>", scrub)
        self.track.bind("<B1-Motion>", scrub)
        bottom = bar(42)
        self.play = button(bottom, "Pause", self.toggle, 8)
        button(bottom, "Replay", lambda: self.seek(0, True), 8)
        self.rate = button(bottom, "1×", self.change_rate, 6)
        if not self.tail:
            label(bottom, "CYCLE", 13, PALE)
        self.jumps = []
        def update_cycles():
            # A scoring trip is only shown once its first goal has been measured.
            for j, (start, _, count) in enumerate(self.cycles):
                title = f"{j+1}   +{count}"
                if j < len(self.jumps):
                    self.jumps[j].configure(text=title)
                    continue
                x = self.timeline_x(start)
                self.track.create_line(x, mid-6, x, mid+6, fill="white", width=2)
                action = lambda a=start: self.seek(a, True)
                self.jumps.append(button(bottom, title, action, 9))
                if j < 9:
                    self.w.bind(str(j+1), lambda e, fn=action: fn())
        self.update_cycles = update_cycles
        self.update_cycles()
        if not self.tail:
            self.skip = button(bottom, "Skip wait", self.skip_wait, 11, "right")
        footer = bar(27)
        description = "Recorded route and counts    /    Reconstructed camera views and FUEL motion"
        if self.route:
            description = "Recorded route    /    Physical contacts and scoring    •    Original " + str(self.physical["original_goals"]) + " FUEL"
        elif self.physical:
            description = ("Neural control    /    PhysX contacts and scoring     •     "
                           f"Original {self.physical['original_goals']} FUEL for comparison")
        elif self.route_archive:
            description = "Route rerun    /    Measured FUEL positions and scores    •    Re-rendered camera views"
        elif self.tail or (self.out / "recorded.json").is_file():
            description = "Recorded FUEL positions and counts    /    Re-rendered camera views"
        label(footer, description, 13, PALE)
        step = 5 if self.tail else 50
        self.hint = f"Space to pause    •    ←  →  {step/10:g} s"
        self.message = label(footer, self.hint, 13, PALE, "right")
        self.w.bind("<space>", lambda e: self.toggle())
        self.w.bind("<Left>", lambda e: self.seek(self.frame-step))
        self.w.bind("<Right>", lambda e: self.seek(self.frame+step))
        self.w.bind("<Home>", lambda e: self.seek(0, True))
        self.w.bind("<End>", lambda e: self.seek(self.end, False))
        self.w.bind("<Escape>", lambda e: self.w.destroy())
        self.w.bind("s", lambda e: self.skip_wait())
        self.w.update_idletasks()
        x = max(0, (self.w.winfo_screenwidth() - self.w.winfo_reqwidth()) // 2)
        y = max(0, (self.w.winfo_screenheight() - self.w.winfo_reqheight()) // 2 - 40)
        self.w.geometry(f"+{x}+{y}")
        self.w.lift()
        self.last = time.monotonic()
        self.tick()

    def timeline_x(self, i):
        return 8 + (self.width-16) * i/max(1, self.duration)

    def refresh(self, now):
        """Poll the atomic counter snapshot separately from camera playback."""
        if self.complete or now < self.next_poll:
            return
        self.next_poll = now + .25
        path = self.out / "path.json"
        # Read the marker first so the final published rows cannot be skipped.
        complete = (self.out / "complete").exists()
        try:
            stamp = path.stat()
            key = stamp.st_mtime_ns, stamp.st_size
            if key == self.published and not complete:
                return
            rows = json.loads(path.read_bytes())
        except (OSError, json.JSONDecodeError):
            return
        if not rows or len(rows) < len(self.rows):
            return
        self.rows = rows
        self.end = len(rows) - 1
        self.published = key
        self.complete = complete
        self.cycles, self.waits = segments(rows)
        self.update_cycles()

    def seek(self, i, run=None):
        self.clock = max(0, min(self.end, i))
        self.last = time.monotonic()
        if run is not None:
            self.paused = not run
            self.play.configure(text="Play" if self.paused else "Pause")

    def skip_wait(self):
        if self.frame in self.waits:
            self.seek(self.waits[self.frame], True)

    def toggle(self):
        if self.physical and self.buffering and self.frame >= 0 and not self.paused:
            self.clock = self.frame
        self.paused = not self.paused
        self.play.configure(text="Play" if self.paused else "Pause")

    def change_rate(self):
        self.speed = {1.: 2., 2.: 4., 4.: .5, .5: 1.}[self.speed]
        self.rate.configure(text=f"{self.speed:g}×")

    def display(self, i):
        path = self.out / "frames" / f"{i:04d}.jpg"
        if i > self.end or not path.exists():
            if self.tail:
                self.message.configure(text=f"Rendering    {self.rows[i][0]/10:.1f} s", fg=GOLD)
                return False
            if self.physical:
                note = "Buffering"
                if (self.out / "error.txt").exists():
                    note = "Rerun stopped"
                elif self.complete:
                    note = "Missing frame"
                self.message.configure(text=f"{note}    {i/10:.1f} s", fg=GOLD)
                return False
            if self.last_request != i:
                try:
                    (self.out / "seek.txt").write_text(f"{i} {time.time_ns()}")
                except OSError:
                    pass
                self.last_request = i
            self.message.configure(text=f"Rendering    {i/10:.1f} s", fg=GOLD)
            return False
        with Image.open(path) as pixels:
            if self.width != pixels.width:
                pixels = pixels.resize((self.width, self.height), Image.Resampling.BILINEAR)
            self.photo = ImageTk.PhotoImage(pixels)
        self.image.itemconfigure(self.bitmap, image=self.photo)
        t, mode, _, _, held, shots, goals = self.rows[i][:7]
        cycle = next((k for k, (a, b, _) in enumerate(self.cycles) if a <= i < b), -1)
        waiting = i in self.waits
        phase = "Waiting to fire" if waiting else mode.replace("_", " ").capitalize()
        self.phase.configure(text=(f"Cycle {cycle+1}    /    " if cycle >= 0 else "") + phase)
        timer = f"{t/10:.1f} s" if self.tail else f"{t/10:05.1f}  /  {self.duration/10:.1f} s"
        self.timer.configure(text=timer)
        self.stats.configure(text=f"Held   {held}        Launched   {shots}")
        score = str(goals) if self.physical or self.tail or self.route_archive else f"{goals}   /   {self.rows[-1][6]}"
        self.score.configure(text=f"{score}   FUEL scored")
        self.message.configure(text=self.hint if not waiting
                               else f"Next volley near {self.waits[i]/10+.4:.1f} s", fg=PALE)
        if not self.tail:
            self.skip.configure(state="normal" if waiting else "disabled",
                                fg=NAVY, bg=GOLD if waiting else SLATE, disabledforeground="#8295a5")
        for j, jump in enumerate(self.jumps):
            jump.configure(bg=MINT if j == cycle else SLATE, fg=NAVY if j == cycle else "white")
        x, mid = self.timeline_x(i), round(11*self.zoom)
        self.track.coords(self.progress, 8, mid, x, mid)
        self.track.coords(self.handle, x-6, mid-6, x+6, mid+6)
        if i == 0 or (i == self.end and self.complete) or self.frame < 0 or self.rows[self.frame][1] != mode:
            print("PLAY", i, phase, held, shots, goals, flush=True)
        self.frame = i
        return True

    def tick(self):
        now = time.monotonic()
        self.refresh(now)
        if self.frame >= 0 and not self.paused and not self.buffering:
            self.clock += (now-self.last)*10*self.speed
        self.last = now
        if self.physical or self.tail or self.route_archive:
            # Hold the first unpublished frame. Never seek forward to the live
            # edge when the next batch arrives, or loop a partial capture.
            if self.complete and self.clock >= self.end:
                self.clock = self.end
                if not self.paused:
                    self.paused = True
                    self.play.configure(text="Play")
            elif self.clock > self.end:
                self.clock = min(self.clock, self.end if self.frame < self.end else self.end+1)
        elif self.clock >= self.end+24:
            self.clock = 0
        i = int(self.clock) if self.physical else min(int(self.clock), self.end)
        if self.frame != i or self.buffering:
            self.buffering = not self.display(i)
        self.w.after(75 if self.buffering else 16, self.tick)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    Replay(p.parse_args().out).win.mainloop()
