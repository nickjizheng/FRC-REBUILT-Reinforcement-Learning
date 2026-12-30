"""Field-relative autonomous routes for three independent 8011-style robots.

Only team poses, velocities, time, storage, shots and load from the normal state enter
the routine. Actuation, aim, chamber, collision and HUB logic remain in Isaac.
"""
import math
import numpy as np


DEFAULT_SWEEP = dict(travel=.90, far=.22, limit=.29, wide=.035, rate=1.57,
                     pinch=.845, offset=True, release=164, ramp=1.93, bay=1.57,
                     center_y=.08, center_go=50, center_end=88, center_load=59,
                     pickup_until=-1.89, cross=False, reverse=True, turn=4.13, park=5.19,
                     bay_x=2.67)


def build(options=None):
    cfg = {**DEFAULT_SWEEP, **(options or {})}
    return [Sweep(i, cfg) for i in range(3)]


def commands(drivers, tick, states):
    """Reserve lanes with broadcast robot poses. Never use a FUEL position."""
    xy = states[:, :2] * 8.
    wings = xy[:2]
    middle = drivers[2]
    # Entry is a one-way release. A wing delayed in the pinch retains
    # its lane until it has turned outward and cleared the crossing.
    if np.all((np.abs(wings[:, 0]) > 1.29) & (wings[:, 1] < -1.18)) and all(
            d.phase in ("return", "shoot") or d.again for d in drivers[:2]):
        middle.released = True
    # The HUB robot shares the right BUMP. Never start the crossing
    # until the previous user has peeled away into its own shooting bay.
    middle.bump_free = bool(wings[0, 0] > 2.43 and wings[0, 1] < -4.94) or drivers[0].again
    return np.stack([d.command(tick, p) for d, p in zip(drivers, states, strict=True)])


def spline(nodes):
    """Sample cubic Hermite arcs with common tangents across waypoint joins.

    Columns are side, downfield, continuous heading in degrees, and m/s.
    """
    p=np.array(nodes,dtype=float)
    m=np.gradient(p,axis=0)
    u=np.arange(25)[:,None]/25
    a=2*u**3-3*u*u+1
    parts=[a*x+(1-a)*y+(u**3-2*u*u+u)*v+(u**3-u*u)*w
           for x,y,v,w in zip(p,p[1:],m,m[1:])]
    return np.vstack([*parts,p[-1]])


class AutoLow:
    """8011 PID AutoLow in the simulator's mirrored wing coordinates.

    WPILib (X,Y) becomes (Y-4.035, X-8.27). Heading becomes 90-heading.
    Clockwise arcs therefore turn counterclockwise in this frame. Use
    AutoLowOnlyOneSide's 0.5 m wider turnaround for two approaching wings.
    """

    def __init__(self, cfg):
        outer = cfg.get("outer", 2.165)
        depth = cfg.get("arc_depth", -.8)
        inner = cfg.get("inner", 1.465)
        reach = cfg.get("reach", 0.)
        turn = cfg.get("return_radius", .8)
        self.parts = [
            ("line", cfg.get("outside",3.365), cfg.get("straight_end", -2.57), 0., 0., 2.80, 90),
            ("circle", outer, depth, .40, 60., 2.80, 180),
            ("line", inner, reach, 0., 0., 1.40, 180),
            ("circle", inner, reach-turn, turn, cfg.get("end_angle", 220.), 2., None),
        ]
        self.index = 0
        self.last = None

    def update(self, x, y):
        while self.index < len(self.parts):
            kind, cx, cy, r, end, speed, heading = self.parts[self.index]
            dx, dy = x-cx, y-cy
            theta = math.atan2(dy, dx)
            if self.last is None:
                self.start = self.last = theta
                self.needed = (math.radians(end)-theta) % math.tau
                self.progress = 0.
                self.integral = np.zeros(2)
                self.previous = None
            if kind == "line":
                # AutoMoveOpen hands off at 10 cm or an 80 degree overshoot.
                dist = math.hypot(dx, dy)
                if dist > .10 and math.cos(theta-self.start) > math.cos(math.radians(80)):
                    return -speed*dx/dist, -speed*dy/dist, heading
            else:
                self.progress += math.remainder(theta-self.last, math.tau)
                self.last = theta
                a = math.radians(end)
                close = math.hypot(dx-r*math.cos(a), dy-r*math.sin(a)) < .15
                if self.progress < self.needed and not (close and self.progress >= self.needed/2):
                    # AutoMoveCircle.h PID (2, .1, .1), at the simulator's 100 ms.
                    normal = np.array([math.cos(theta), math.sin(theta)])
                    error = r*normal - [dx, dy]
                    self.integral = np.clip(self.integral+.1*error, -10., 10.)
                    rate = (error-self.previous)/.1 if self.previous is not None else np.zeros(2)
                    self.previous = error
                    v = speed*np.array([-normal[1],normal[0]]) + 2*error+.1*self.integral+.1*rate
                    v *= speed/max(1e-6, math.hypot(*v))
                    return v[0], v[1], math.degrees(theta)+90 if heading is None else heading
            self.index += 1
            self.last = None
        return None


class Sweep:
    """Use the same curve in the reflected wing frame, with a delayed near sweep."""
    def __init__(self,i,cfg):
        self.i=i
        self.sign=-1 if i==1 else 1
        self.center=i==2
        self.cfg=cfg
        self.phase="exit"
        self.released=False
        self.bump_free=False
        self.spent=0
        self.again=False
        self.exit_tick=None
        self.clear_tick=None
        self.sweeping=False
        self.swept=False
        self.brake_tick=None
        self.at=0
        self.gain=cfg.get("travel",.70)
        self.reverse=cfg.get("reverse",False)
        self.low=AutoLow(cfg) if not self.center and cfg.get("auto_low",False) else None
        if self.center:
            nodes=[(0,-5.70,90,1.85),(.95,-5.33,78,1.8),(1.55,-4.61,85,1.92),
                   (1.57,-3.37,90,2.05),(1.48,-2.58,114,1.84),(.79,-2.12,150,1.85),
                   (.01,-1.98,110,1.57),(-.17,max(-.25,cfg["center_y"]+.12),94,1.52)]
            if cfg.get("cross",False):
                # Go under the pinch, then cut across the near face from
                # left to right already lined up for the return BUMP.
                nodes[6:]=[(.01,-1.98,113,1.59),(-.38,-1.12,97,1.64),
                           (-.48,-.34,54,1.49),(.09,-.04,9,1.48),(.93,-.04,0,1.56)]
        else:
            far=cfg.get("far",.03)
            pinch=cfg.get("pinch",.90)
            rate=cfg.get("rate",1.36)
            # Outer wing turns in earlier, opposite wing sweeps diagonally
            # toward home. They meet at offset depths to keep intakes apart.
            diagonal=i==1 and cfg.get("offset",False)
            nodes=[(3.36,-3.89,90,2.65),(3.33,-2.57,94,2.55),
                   (3.24+cfg["wide"],-1.36,134,2.03),(3.19,-.42,167,1.76),
                   (2.41,far,184,rate),(1.53,far-(.24 if diagonal else .02),198 if diagonal else 183,rate),
                   (pinch+.12 if diagonal else pinch,-.50 if diagonal else -.15,219,1.30),
                   (1.49,-1.13,263,1.72),(1.57,-1.94,270,1.97),(1.54,-2.72,270,2.2)]
            if self.reverse:
                for k,heading in enumerate((179,158,104,90,90),5):
                    xx,yy,_,speed=nodes[k]
                    nodes[k]=xx,yy,heading,speed
        self.path=spline(nodes)
        self.dist=np.r_[0,np.linalg.norm(np.diff(self.path[:,:2],axis=0),axis=1).cumsum()]

    def follow(self,x,y):
        k=self.at
        p=self.path[k:k+47,:2]-[x,y]
        self.at=k+int(np.argmin((p*p).sum(1)))
        # Advance along the path by a physical distance, so a blocked robot
        # cannot continue running an open-loop clock through the other side.
        def ahead(d):
            return int(min(len(self.path)-1,np.searchsorted(self.dist,self.dist[self.at]+d)))
        a=self.path[self.at]
        b=self.path[ahead(.41)]
        delta=b[:2]-a[:2]
        direction=delta/max(.01,np.linalg.norm(delta))
        # Tangent velocity plus cross-track correction, with curvature lead.
        v=direction*a[3]+2.3*(a[:2]-[x,y])
        return *v,self.path[ahead(.34),2]

    def command(self,tick,p):
        sign=self.sign
        x,y=float(p[0])*8*sign,float(p[1])*8
        vx,vy=float(p[4])*4*sign,float(p[5])*4
        heading=math.atan2(float(p[2]),sign*float(p[3]))
        omega=sign*float(p[6])*6
        load=round(float(p[8])*8)
        park=np.array([0,0,0,-1,1,-1,-1],np.float32)
        def return_heading(normal):
            # The two wings mirror this angle. Turn the intake downfield
            # through the pinch, then unwind while translating to the BUMP.
            # Latch the end so a rebound cannot restart the sweep.
            angle=self.cfg.get("middle_scoop" if self.center else "wing_scoop")
            if angle is None or self.swept:
                return normal
            if not self.sweeping and y>.30:
                self.sweeping=True
            if self.sweeping:
                if self.center:
                    done=x>=self.cfg.get("middle_unwind",.66) or y<.04
                else:
                    done=y<=self.cfg.get("wing_unwind",.23)
                if not done:
                    return angle
                self.swept=True
            return normal
        def drive(dx,dy,yaw,roller=False,open_hopper=True):
            err=math.radians(yaw)-heading
            turn=1.36*math.atan2(math.sin(err),math.cos(err))-.19*omega
            if self.low is not None and y> -1.6 and not self.again:
                # Reserve each half of the pinch. A loaded chassis can
                # coast inward after the arc has already turned home.
                dx=max(dx,3.55*(self.cfg.get("guard",.79)-x)-.65*min(0.,vx))
            # Reserve braking room to keep some bumper on the home side.
            if dy>0 or y>0:
                dy=min(dy,2.9*(self.cfg.get("limit",.18)-y)-.52*max(0.,vy))
            scale=3.213*(.70 if roller else self.gain)
            k=max(scale,math.hypot(dx,dy))
            return np.clip([sign*dx/k,dy/k,sign*turn,1 if roller else -1,
                            1 if open_hopper else -1,-1,-1],-1,1).astype(np.float32)
        if tick>=200:
            return park
        if self.phase=="shoot":
            self.spent=self.spent+1 if not load else 0
            if load:
                park[3]=park[5]=1
                return park
            if self.spent<2 or p[13]<=0:
                return park
            self.again=True
            self.phase="exit"
            self.exit_tick=tick
        if self.again:
            if y< -2.48 and self.phase=="exit":
                if self.center:
                    # The pivot from the shooting pose carries the intake
                    # toward the HUB. Lead outwards, then rejoin the lane.
                    lead=self.cfg.get("exit_lead",0.)*min(1.,max(0.,(-y-3.10)/1.05))
                    return drive(2.7*(1.54+lead-x)-.45*vx,2.56 if x>1.18+lead*.5 else .95,90)
                # Rotate into the outside lane while the hopper retracts.
                folded=p[10]<.11
                # Empty magazine does not mean the front roller is clear.
                # Pulse the deployed rollers, then retry the normal fold.
                elapsed=tick-self.exit_tick
                if p[10]>.97 and elapsed>=11 and (elapsed-11)%15<5:
                    return drive(2*(3.25-x),2*(-5.37-y),90,True)
                aligned=abs(x-3.33)<.18 and abs(heading-math.pi/2)<.24 and abs(omega)<1.45
                dy=2.65 if folded and aligned else min(.68,2.0*(-5.25-y)-.45*vy)
                return drive(3*(3.33-x)-.52*vx,dy,90,False,False)
            self.phase="collect"
            if self.clear_tick is None:
                self.clear_tick=tick
            if self.center:
                return drive(2.1*(.32-x)-.4*vx,1.85,110,True)
            # Curl in from the perimeter for the next load.
            u=min(1.,max(0.,(y+2.35)/2.15))
            speed=.82 if tick-self.clear_tick<7 else 2.05-.62*u
            return drive(2*(3.30-1.55*u*u-x)-.3*vx,speed,96+82*u,True)
        if self.phase=="exit" and y> -2.55:
            self.phase="collect"
        if self.low is not None and self.low.index<4:
            velocity=self.low.update(x,y)
            if self.low.index>=3:
                self.phase="return"
            if velocity is not None and self.low.index<4:
                dx,dy,yaw=velocity
                if self.reverse and self.low.index==3:
                    # Keep the 8011 circular translation. On a fully loaded
                    # BUMP approach keep the scoop uphill for ground clearance.
                    yaw=return_heading(180.-min(80.,1.12*math.degrees(max(0.,self.low.progress))))
                return drive(dx,dy,yaw,y> -2.47)
            self.at=225
        if self.phase in ("exit","collect"):
            dx,dy,yaw=self.follow(x,y)
            if self.center:
                if y> -2.34 and (not self.released or tick<self.cfg["center_go"]):
                    self.at=min(self.at,150)
                    return drive(-3.2*x-.5*vx,3.5*(self.cfg.get("stage",-2.08)-y)-.52*vy,100,True)
                end=(self.at>=238 if self.cfg.get("cross",False) else y>self.cfg.get("center_y",-.36))
                if end or load>=self.cfg.get("center_load",55) or tick>=self.cfg.get("center_end",73):
                    self.phase="return"
            elif self.at>=self.cfg.get("release",172) or tick>=self.cfg.get("wing_end",60):
                self.phase="return"
            if self.phase!="return":
                return drive(dx,dy,yaw,y> -2.47)
        shallow=self.cfg.get("short_home",False)
        if not self.center and y< -4.64:
            # A turn on the crest can bleed most of the sideways velocity.
            # Finish driving into the assigned bay before aim owns the drive.
            target=self.cfg["bay_x"]
            if x<target-.13 or y> -self.cfg["park"]:
                depth=self.cfg.get("bay_depth",5.26) if shallow else 5.66
                yaw=math.degrees(math.atan2(-depth+3.6449,target))
                return drive(3.5*(target-x)-.62*vx,2.7*(-depth-y)-.80*vy,yaw)
            if shallow and math.hypot(vx,vy)>.40:
                # Avoid feeding a large sideways velocity to the moving
                # shot solver just before stopping. Brake into the final yaw.
                if self.brake_tick is None:
                    self.brake_tick=tick
                if tick-self.brake_tick<3:
                    return drive(0.,0.,math.degrees(math.atan2(y+.20*vy+3.6449,x+.20*vx)))
        if y< -(self.cfg.get("center_park",5.13) if self.center else self.cfg["park"]):
            self.phase="shoot"
            if load:
                park[5]=1
            return park
        if self.center:
            if not self.bump_free and y< -1.36:
                return drive(2.8*(1.49-x)-.5*vx,2.8*(-1.94-y)-.6*vy,90)
            dx=2.6*(1.53-x)-.42*vx
            dy=-2.4
            if x<1.15 and y> -2.45:
                dy=max(-1.65,2.5*(-1.85-y)-.35*vy)
            if y<=-self.cfg.get("center_turn",4.06):
                dx=-self.cfg.get("center_split",1.50)
            if shallow and y< -3.82:
                dy=max(dy,min(-1.30,2.95*(-5.39-y)-.65*vy))
            return drive(dx,dy,return_heading(90 if y>-3.84 else -73),load<59 and y>-.90)
        if y> -1.39 and self.at<216 and tick<72:
            dx,dy,yaw=self.follow(x,y)
            return drive(dx,dy,yaw,y>self.cfg.get("pickup_until",-.90))
        dx=2.7*(1.54-x)-.63*vx if y> -self.cfg.get("turn",3.96) else self.cfg.get("bay",1.65)
        if self.low is not None and y> -2.55:
            # Allow for the full diagonal of a rotating intake alongside
            # the staged middle robot. Re-center before the BUMP.
            extra=self.cfg.get("pass_width",0.)*min(1.,max(0.,(y+2.55)/1.12))
            dx=2.65*(1.54+extra-x)-.92*vx
        # Start rotating on the downslope. At the expected firing pose the
        # shooter on the rear centerline should point directly at the HUB.
        u=max(0.,min(1.,(-y-(3.68 if shallow else 3.93))/1.13))
        # Keep a continuous rear-facing heading through the bay handoff.
        # A deeper virtual target would force a second turn while braking.
        final=(math.degrees(math.atan2(-self.cfg.get("bay_depth",5.26)+3.6449,self.cfg["bay_x"]))
               if shallow else math.degrees(math.atan2(-5.97+3.6449,2.04)))
        yaw=(90 if self.reverse else -90)*(1-u)+final*u
        if self.low is not None and not self.reverse:
            # AutoRLow[4:6] = 132 deg WPILib = -42 deg in this frame.
            # Turn the tail toward the HUB on the way to the BUMP.
            yaw=self.cfg.get("ramp_yaw",-42.)
        dy=-self.cfg.get("ramp",2.01)
        if shallow and y< -3.70:
            dy=max(dy,min(-.98,2.45*(-self.cfg.get("bay_depth",5.26)-y)-.98*vy))
        return drive(dx,dy,return_heading(yaw),y>self.cfg.get("pickup_until",-.90))
