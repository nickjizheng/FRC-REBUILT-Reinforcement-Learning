"""CPU PPO over the decisions that led to each physical scoring outcome."""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral

import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical, Independent, Normal
from torch.nn import functional as F

from .map_navigation import MAP_BATCH, NAVIGATION_KINDS, MapNavigation, map_stats, snapshot
from .shift_timing import CHANNELS, STRATEGY


DRIVE = ("collect", "return", "outbound")
BINARY = ("leave", "fire")
RETRY = ("pickup_retry", "return_retry")
KINDS = DRIVE + BINARY + RETRY
GAMMA = .9985
LAMBDA = .985


class ScorePolicy(nn.Module):
    """Shared features with independent action and value predictions per decision."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(32, 64), nn.Tanh(),
                                     nn.Linear(64, 64), nn.Tanh())
        self.actor = nn.ModuleDict()
        self.critic = nn.ModuleDict()
        self.log_std = nn.ParameterDict()
        for kind in KINDS:
            width = 3 if kind in DRIVE else 1 if kind in BINARY else 5
            self.actor[kind] = nn.Linear(64, width)
            self.critic[kind] = nn.Linear(64, 1)
            for head in (self.actor[kind], self.critic[kind]):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
            if kind in DRIVE:
                self.log_std[kind] = nn.Parameter(torch.full((3,), math.log(.22)))
        nn.init.constant_(self.actor["leave"].bias, .5)
        nn.init.constant_(self.actor["fire"].bias, 2.2)

    def forward(self, state, kind):
        h = self.encoder(state)
        return self.actor[kind](h), self.critic[kind](h).squeeze(-1)

    def distribution(self, state, kind):
        logits, value = self(state, kind)
        if not torch.isfinite(logits).all() or not torch.isfinite(value).all():
            raise FloatingPointError("Invalid score policy output")
        if kind in DRIVE:
            scale = self.log_std[kind].clamp(-3., 0.).exp()
            dist = Independent(Normal(logits, scale), 1)
        elif kind in BINARY or kind == "turn_early":
            dist = Bernoulli(logits=logits.squeeze(-1))
        else:
            dist = Categorical(logits=logits)
        return dist, value



class NeuralScorePolicy(ScorePolicy):
    """Direct learned return and a choice of when to turn after the volley."""

    kinds = KINDS + ("turn_early",)

    def __init__(self):
        super().__init__()
        self.direct = nn.Sequential(nn.Linear(9, 64), nn.Tanh(), nn.Linear(64, 64),
                                    nn.Tanh(), nn.Linear(64, 3))
        self.leave_prior = nn.Linear(2, 1)
        nn.init.zeros_(self.leave_prior.weight)
        nn.init.zeros_(self.leave_prior.bias)
        self.options = nn.ModuleDict({"turn_early": nn.Linear(64, 1)})
        self.option_values = nn.ModuleDict({k: nn.Linear(64, 1) for k in self.options})
        for mod in (*self.options.values(), *self.option_values.values()):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)
        self.learned_return = True

    def forward(self, state, kind):
        if kind in self.options:
            h = self.encoder(state)
            return self.options[kind](h), self.option_values[kind](h).squeeze(-1)
        mean, value = super().forward(state, kind)
        if self.learned_return and kind == "return":
            # [proprioception, load, measured x at handoff]. The shared
            # stream adds camera and clock information, no waypoints.
            obs = torch.cat([state[..., 1:9], state[..., 12:13]], dim=-1)
            mean = self.direct(obs) + .15 * mean
        if self.learned_return and kind == "leave":
            mean = mean + self.leave_prior(state[..., [8, 12]])
        return mean, value

    def distribution(self, state, kind):
        dist, value = super().distribution(state, kind)
        if self.learned_return and kind == "return":
            # Full drive at 10 Hz needs less noise than the 2.5 Hz residual.
            dist = Independent(Normal(dist.mean, self.log_std[kind].clamp(-3., 0.).exp()*.19), 1)
        return dist, value


class FlexibleScorePolicy(NeuralScorePolicy):
    """Explore coherent collection choices over a whole pickup pass.

    Sample a single continuous latent action before the first leave decision.
    Conditioning the later Bernoulli decisions on it lets a trip explore
    multiple consecutive 'keep collecting' actions. No load threshold is set.
    """
    kinds = NeuralScorePolicy.kinds + ("intent",)

    def __init__(self):
        super().__init__()
        self.intent = nn.Linear(64, 2)
        nn.init.zeros_(self.intent.weight)
        nn.init.zeros_(self.intent.bias)

    def distribution(self, state, kind):
        if kind == "intent":
            mean, value = self.intent(self.encoder(state)).unbind(-1)
            return Normal(mean, torch.ones_like(mean)), value
        return super().distribution(state, kind)

    def forward(self, state, kind):
        mean, value = super().forward(state, kind)
        if kind == "leave" and self.learned_return:
            # Input zero (the trip-in-progress flag) was always zero while
            # collecting. The unmodified v1 and the control still supply zero.
            mean = mean + 8. * state[..., 0:1]
        return mean, value


class OpeningScorePolicy(FlexibleScorePolicy):
    """Use learned drive controls during the initial exit, before a wedge forms."""
    kinds = FlexibleScorePolicy.kinds + ("opening",)

    def __init__(self):
        super().__init__()
        self.opener = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32),
                                    nn.Tanh(), nn.Linear(32, 3))

    def distribution(self, state, kind):
        if kind == "opening":
            # Field position and linear velocity, then a small jointly learned
            # correction from vision, heading, controls and other observations.
            features = state[..., [1, 2, 5, 6]]
            correction, value = self(state, "outbound")
            mean = self.opener(features) + .1*correction
            sigma = .1*self.log_std["outbound"].clamp(-3., 0.).exp()
            return Independent(Normal(mean, sigma), 1), value
        return super().distribution(state, kind)


class RecoveryScorePolicy(OpeningScorePolicy):
    """Learn a sustained drive action from observed failed motion."""
    kinds = OpeningScorePolicy.kinds + ("escape",)

    def __init__(self):
        super().__init__()
        self.escape = nn.Linear(64,3)
        self.escape_value = nn.Linear(64,1)
        for head in (self.escape,self.escape_value):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.escape_log_std = nn.Parameter(torch.full((3,), math.log(.85)))
        # Explore less extreme collection choices while retaining both tails.
        self.intent_log_std = nn.Parameter(torch.tensor(math.log(.5)))
        self.pickup_value = nn.Linear(5,1)
        self.pickup_mix = nn.Parameter(torch.tensor([1.5,.15,2.]))
        self.use_pickup_value = True

    def forward(self, state, kind):
        if kind == "leave" and self.learned_return and self.use_pickup_value:
            # Keep the shared camera/clock residual. Replace the old driver's
            # demonstrated handoff preferences with a trainable estimate of
            # pickup productivity. Every combination has both actions available.
            residual, value = ScorePolicy.forward(self,state,kind)
            low_yield = self.pickup_value(state[...,8:13])
            terms = torch.cat((low_yield,residual,state[...,0:1]),dim=-1)
            return (terms*self.pickup_mix).sum(-1,keepdim=True), value
        return super().forward(state,kind)

    def distribution(self, state, kind):
        if kind == "escape":
            h = self.encoder(state)
            sigma = self.escape_log_std.clamp(-3., .2).exp()
            return Independent(Normal(self.escape(h),sigma),1), self.escape_value(h).squeeze(-1)
        if kind == "intent" and self.use_pickup_value:
            mean, value = self.intent(self.encoder(state)).unbind(-1)
            return Normal(mean,self.intent_log_std.clamp(-3., .2).exp()), value
        return super().distribution(state,kind)


class FullnessPreference(nn.Module):
    """A trainable contribution to the leave logit, with no action masking."""
    def __init__(self, capacity):
        super().__init__()
        if not math.isfinite(capacity) or capacity <= 0:
            raise ValueError("Need a measured positive chamber reference")
        self.register_buffer("capacity", torch.tensor(float(capacity)))
        self.weight = nn.Parameter(torch.tensor([-4.6, -1.25]))

    def forward(self, state):
        # The input uses 64 as a unit, independent of physical occupancy.
        fill = 64.*state[...,8] / self.capacity
        gap = torch.tanh(18.*(.925-fill))
        productive = torch.sigmoid(13.*(.58-state[...,10]))
        remaining = ((1.-state[...,24])*8.-1.).clamp(0.,1.)
        gain = state[...,12].clamp(0.,1.)
        delta = (self.weight[0]+self.weight[1]*gain)*gap*productive*remaining
        return delta.unsqueeze(-1)


class ShiftStrategy(nn.Module):
    """PPO decisions with separate critics, initialized from simple weak priors."""

    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleDict({k: nn.Linear(len(CHANNELS), 2) for k in STRATEGY})
        # Zero residual preserves the winning leave policy. New skills have no
        # demonstrations. Prefer banking with time to refill, and nearby patches
        # when empty. Every coefficient and intercept is trainable.
        with torch.no_grad():
            for layer in self.heads.values():
                layer.weight.zero_()
                layer.bias.zero_()
                # Rough discounted baseline at 1.2 legal goals/s, reward/100.
                layer.weight[1, CHANNELS.index("discounted_time")] = 8.
            for kind, bias, prior in (
                    ("ferry", -1.75, {"arrival_wait": 3.8, "load": .55, "gain": .25}),
                    ("refill", .4, {"patch": 1.5, "distance": -.5, "load": -1.5}),
                    ("seek", -.7, {"sent": 1.5, "patch": -1.5, "distance": -.5,
                                    "turn": -.3, "age": -.65, "sweep_slack": 1.4}),
                    ("home", -.45, {"open": .85, "patch": 1., "distance": -.9,
                                    "turn": -.45, "load": -4., "sweep_slack": 1.1})):
                self.heads[kind].bias[0] = bias
                for name, value in prior.items():
                    self.heads[kind].weight[0, CHANNELS.index(name)] = value

    @torch.no_grad()
    def enable_anticipation(self):
        """Version the rollout with its weights. Only seed previously unused inputs."""
        if hasattr(self, "anticipate"):
            return
        self.register_buffer("anticipate", torch.tensor(True))
        # No ferry action in v1 had a sweep target. Initialize this unused
        # coefficient to explore passes with time to replace the outgoing load.
        self.heads["ferry"].weight[0, CHANNELS.index("sweep_slack")] = 1.8
        # Previously the one-look command memory was consumed before home
        # pickup. Give fresh, camera-corroborated passes an initial preference.
        self.heads["home"].weight[0, CHANNELS.index("sent")] = 2.5

    def forward(self, features, kind):
        return self.heads[kind](features).unbind(-1)


class CollectionScorePolicy(RecoveryScorePolicy):
    """Learn to balance productive trip timing with continued pickup yield."""

    def __init__(self, *, piles=False):
        super().__init__()
        self.timing = nn.Linear(7,1)
        self.forecast = nn.Linear(5,1)
        self.collection_mix = nn.Parameter(torch.tensor([.75,.75,.15,1.]))
        self.use_collection = True
        self.pile = None
        self.fullness = None
        self.navigation = None
        self.strategy = None
        if piles:
            from .pile_attention import PileAttention
            self.pile = PileAttention()

    def enable_fullness(self, capacity):
        self.fullness = FullnessPreference(capacity)

    def enable_strategy(self):
        if self.pile is None or self.navigation is not None:
            raise ValueError("Shift strategy requires the 96-channel pile controller")
        if self.strategy is None:
            with torch.random.fork_rng(devices=[]):
                self.strategy = ShiftStrategy()
        self.kinds = type(self).kinds + STRATEGY[1:]
        self.requires_grad_(False)
        self.strategy.requires_grad_(True)

    def enable_navigation(self):
        if self.navigation is None:
            # Initializing or reconstituting a control must never advance the
            # exploration RNG. A retry starts from the same camera encoder.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(18607)
                self.navigation = MapNavigation()

    def distribution(self, state, kind, *, frame=None):
        if self.strategy is not None and kind in STRATEGY:
            if frame is not None:
                raise ValueError("Unexpected strategy frame")
            logits, value = self.strategy(state[..., 96:], kind)
            if kind == "leave":
                parent, _ = self(state[..., :96], kind)
                logits = logits + parent.squeeze(-1)
            if not torch.isfinite(logits).all() or not torch.isfinite(value).all():
                raise FloatingPointError("Invalid shift decision")
            return Bernoulli(logits=logits), value
        if self.pile is not None and kind not in ("collect","leave"):
            state = state[..., :32]
        if self.navigation is None or kind not in NAVIGATION_KINDS:
            if frame is not None:
                raise ValueError("Unexpected map for this policy or action")
            return super().distribution(state, kind)
        shift, baseline = self.navigation(frame, state, kind)
        if not torch.isfinite(shift).all() or not torch.isfinite(baseline).all():
            raise FloatingPointError("Invalid map navigation output")
        if kind in RETRY:
            logits, value = self(state, kind)
            return Categorical(logits=logits + shift), value + baseline
        # Apply exactly once after assembling the old action, including the
        # special opening and escape distributions. Keep the existing std.
        old, value = super().distribution(state, kind)
        return Independent(Normal(old.mean + shift, old.base_dist.scale), 1), value + baseline

    def forward(self, state, kind):
        if self.pile is not None and kind in ("collect","leave"):
            logits, value = self._base(state[..., :32], kind)
            return logits + self.pile(state, kind), value
        return self._base(state, kind)

    def _base(self, state, kind):
        if kind == "leave" and self.learned_return and self.use_collection:
            residual, value = ScorePolicy.forward(self, state, kind)
            # Five causal pickup measurements, elapsed collection and match
            # clock. The shared residual also sees the fused camera sectors.
            timing = self.timing(torch.cat((state[...,8:14],state[...,24:25]), dim=-1))
            forecast = self.forecast(state[...,8:13])
            terms = torch.cat((timing,forecast,residual,state[...,0:1]),dim=-1)
            logits = (terms*self.collection_mix).sum(-1,keepdim=True)
            if self.fullness is not None:
                logits = logits + self.fullness(state)
            return logits, value
        return super().forward(state,kind)


def collection_weights(directory):
    """Read the separate, optional behavior clone only for first migration."""
    import hashlib
    import json
    weights=torch.load(directory/"collection_v5.pt",map_location="cpu",weights_only=True)
    marker=directory/"collection_imitation.json"
    if not marker.exists():
        return weights
    meta=json.loads(marker.read_text(encoding="utf8"))
    if not meta["ready"] or meta["steps"]-meta["best_step"]<160:
        raise ValueError("Imitation has not stabilized")
    path=directory/"collection_imitation.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=meta["sha256"]:
        raise ValueError("Imitation checkpoint changed")
    weights["imitation"]=torch.load(path,map_location="cpu",weights_only=True)
    weights["imitation_sha256"]=meta["sha256"]
    return weights


def add_collection(ck, weights):
    """Append a separate trainable pickup gate. Keep the retained policy intact."""
    if ck["architecture"] == "neural_return_v5":
        return ck
    if ck["architecture"] != "neural_return_v4":
        raise ValueError("Expected a v4 checkpoint")
    with torch.random.fork_rng(devices=[]):
        model = CollectionScorePolicy()
        model.timing.load_state_dict(weights["timing"],strict=True)
        model.forecast.load_state_dict(weights["forecast"],strict=True)
        extra = {k:v for k,v in model.state_dict().items()
                 if k.startswith(("timing.","forecast.")) or k == "collection_mix"}
        if not all(torch.isfinite(v).all() for v in extra.values()):
            raise ValueError("Invalid collection weights")
        for name in ("policy","champion"):
            if set(ck[name]) != set(model.state_dict())-set(extra):
                raise ValueError("Unexpected v4 parameters")
        if "imitation" in weights:
            model.direct.load_state_dict(weights["imitation"],strict=True)
            if not all(torch.isfinite(p).all() for p in model.direct.parameters()):
                raise ValueError("Invalid imitation weights")
            # The first optional Adam group contains only the direct return
            # network. Do not apply moments from a different set of weights.
            direct_ids=ck["optimizer"]["param_groups"][1]["params"]
            if len(direct_ids)!=len(list(model.direct.parameters())):
                raise ValueError("Unexpected direct parameter group")
            for pid in direct_ids:
                ck["optimizer"]["state"].pop(pid,None)
            for k,v in model.direct.state_dict().items():
                ck["policy"]["direct."+k]=v.clone()
        for name in ("policy","champion"):
            ck[name].update({k:v.clone() for k,v in extra.items()})
        group = option_groups(model)[-1]
        for name in ("optimizer","champion_opt"):
            groups = ck[name]["param_groups"]
            start = sum(len(g["params"]) for g in groups)
            ids = list(range(start, start+len(group["params"])))
            groups.append(dict(groups[0], lr=group["lr"], params=ids))
    ck["architecture"] = "neural_return_v5"
    return ck


def add_recovery(ck, pickup_weights):
    """Add only the v4 parameters. Preserve both policies, RNG and Adam moments."""
    if ck["architecture"] == "neural_return_v4":
        return ck
    if ck["architecture"] != "neural_return_v3":
        raise ValueError("Expected a v3 checkpoint")
    with torch.random.fork_rng(devices=[]):
        model = RecoveryScorePolicy()
        model.pickup_value.load_state_dict(pickup_weights,strict=True)
        if not all(torch.isfinite(t).all() for t in model.pickup_value.parameters()):
            raise ValueError("Invalid pickup productivity weights")
        extra = {k:v for k,v in model.state_dict().items()
                 if k.startswith(("escape.", "escape_value.", "pickup_value.")) or
                 k in ("escape_log_std", "intent_log_std", "pickup_mix")}
        for name in ("policy", "champion"):
            if set(ck[name]) != set(model.state_dict())-set(extra):
                raise ValueError("Unexpected v3 parameters")
            ck[name].update({k:v.clone() for k,v in extra.items()})
        group = option_groups(model)[-1]
        for name in ("optimizer", "champion_opt"):
            groups = ck[name]["param_groups"]
            start = sum(len(g["params"]) for g in groups)
            ids = list(range(start, start+len(group["params"])))
            groups.append(dict(groups[0], lr=group["lr"], params=ids))
    ck["architecture"] = "neural_return_v4"
    return ck


def add_opener(ck, weights):
    """Append the opening actor after the existing optimizer groups."""
    if ck["architecture"] == "neural_return_v3":
        return ck
    if ck["architecture"] != "neural_return_v2":
        raise ValueError("Expected a v2 checkpoint")
    with torch.random.fork_rng(devices=[]):
        model = OpeningScorePolicy()
        model.opener.load_state_dict(weights, strict=True)
        if not all(torch.isfinite(t).all() for t in model.opener.parameters()):
            raise ValueError("Invalid opening actor")
        for name in ("policy", "champion"):
            for key, value in model.opener.state_dict().items():
                ck[name]["opener."+key] = value.clone()
        for name in ("optimizer", "champion_opt"):
            groups = ck[name]["param_groups"]
            count = sum(len(g["params"]) for g in groups)
            group = option_groups(model)[-1]
            ids = list(range(count, count+len(group["params"])))
            groups.append(dict(groups[0], lr=group["lr"], params=ids))
    ck["architecture"] = "neural_return_v3"
    return ck


def add_intent(ck):
    """Append a trainable trip action without changing earlier optimizer IDs."""
    import copy
    if ck["architecture"] == "neural_return_v2":
        return ck
    if ck["architecture"] != "neural_return_v1":
        raise ValueError("Expected neural return checkpoint")
    with torch.random.fork_rng(devices=[]):
        model = FlexibleScorePolicy()
        for name in ("policy", "champion"):
            for k, v in model.intent.state_dict().items():
                ck[name]["intent."+k] = v.clone()
        for name in ("optimizer", "champion_opt"):
            groups = ck[name]["param_groups"]
            count = sum(len(g["params"]) for g in groups)
            group = copy.deepcopy(groups[-1])
            group["params"] = [count, count+1]
            groups.append(group)
    ck["architecture"] = "neural_return_v2"
    return ck


def extend_checkpoint(ck, weights, leave_weights):
    """Add parameters after the original Adam group. No loss of optimizer moments."""
    import copy
    if ck.get("architecture") == "neural_return_v1":
        return ck
    if ck.get("architecture", "score_v1") != "score_v1":
        raise ValueError("Unknown checkpoint architecture")
    with torch.random.fork_rng(devices=[]):
        model = NeuralScorePolicy()
        model.direct.load_state_dict(weights, strict=True)
        model.leave_prior.load_state_dict(leave_weights, strict=True)
        initial = model.state_dict()
        extras = {k: v for k, v in initial.items()
                  if k.startswith(("direct.", "leave_prior.", "options.", "option_values."))}
        for name in ("policy", "champion"):
            if set(ck[name]) != set(initial) - set(extras):
                raise ValueError("Unexpected score policy layout")
            ck[name] = {**ck[name], **copy.deepcopy(extras)}
        for name in ("optimizer", "champion_opt"):
            groups = ck[name]["param_groups"]
            if len(groups) != 1 or groups[0]["params"] != list(range(len(initial)-len(extras))):
                raise ValueError("Unexpected score optimizer layout")
            for group in option_groups(model):
                start = sum(len(g["params"]) for g in groups)
                groups.append(dict(groups[0], lr=group["lr"],
                                   params=list(range(start, start+len(group["params"])))))
        ck["architecture"] = "neural_return_v1"
    return ck


def option_groups(model):
    groups = [dict(params=list(model.direct.parameters()), lr=.00003),
              dict(params=[*model.leave_prior.parameters(), *model.options.parameters(),
                           *model.option_values.parameters()], lr=.002)]
    if isinstance(model, FlexibleScorePolicy):
        groups.append(dict(params=list(model.intent.parameters()), lr=.002))
    if isinstance(model, OpeningScorePolicy):
        groups.append(dict(params=list(model.opener.parameters()), lr=.00005))
    if isinstance(model, RecoveryScorePolicy):
        groups.append(dict(params=[*model.escape.parameters(), *model.escape_value.parameters(),
                                   model.escape_log_std, model.intent_log_std,
                                   *model.pickup_value.parameters(), model.pickup_mix], lr=.002))
    if isinstance(model, CollectionScorePolicy):
        groups.append(dict(params=[*model.timing.parameters(), *model.forecast.parameters(),
                                   model.collection_mix], lr=.002))
        if model.pile is not None:
            groups.append(dict(params=list(model.pile.parameters()), lr=.008))
        if model.fullness is not None:
            groups.append(dict(params=list(model.fullness.parameters()), lr=.012))
        if model.navigation is not None:
            groups.append(dict(params=list(model.navigation.parameters()), lr=.0004))
        if model.strategy is not None:
            groups.append(dict(params=list(model.strategy.parameters()), lr=.018,
                               name="shift_v1", parameter_order=list(dict(model.strategy.named_parameters()))))
    return groups

@dataclass(frozen=True)
class Sample:
    state: torch.Tensor
    kind: str
    raw: torch.Tensor
    logp: torch.Tensor
    value: torch.Tensor
    frame: torch.Tensor | None = None


@torch.no_grad()
def decide(model, vector, kind, explore=True, *, surround=None):
    if kind not in getattr(model, "kinds", KINDS):
        raise ValueError(f"Unknown decision kind {kind!r}")
    state = torch.as_tensor(vector, dtype=torch.float32, device="cpu").detach().clone()
    width = 96 if getattr(model,"pile",None) is not None else 32
    if getattr(model, "strategy", None) is not None and kind in STRATEGY:
        width += len(CHANNELS)
    elif getattr(model, "strategy", None) is not None:
        explore = False  # hold all non-strategic controllers fixed, including exploration
    if state.shape != (width,) or not torch.isfinite(state).all():
        raise ValueError(f"Expected {width} finite score features")
    frame = None
    if getattr(model, "navigation", None) is not None and kind in NAVIGATION_KINDS:
        frame = snapshot(surround)
        dist, value = model.distribution(state, kind, frame=frame)
    else:
        if surround is not None:
            raise ValueError("Camera map supplied for a non-navigation decision")
        dist, value = model.distribution(state, kind)
    if explore:
        raw = dist.sample()
    elif kind in DRIVE or kind in ("intent", "opening", "escape"):
        raw = dist.mean
    elif kind in BINARY or kind == "turn_early" or kind in STRATEGY:
        raw = (dist.logits >= 0).float()
    elif dist.logits[1] == dist.logits.max():
        # Break a greedy tie toward a short retry without biasing exploration.
        raw = torch.tensor(1)
    else:
        raw = dist.logits.argmax()
    # Score the original latent action. The tanh Jacobian cancels from the
    # PPO ratio and a saturated actuator cannot be inverted reliably.
    logp = dist.log_prob(raw)
    if not torch.isfinite(logp):
        raise FloatingPointError("Invalid score action likelihood")
    if kind == "intent":
        action = float(raw.tanh().item())
    else:
        action = raw.tanh().numpy() if kind in DRIVE or kind in ("opening","escape") else int(raw.item())
    return action, Sample(state, kind, raw, logp, value, frame)


def _targets(reward, value, elapsed, terminal):
    """Discount both bootstrap and GAE traces on the 10 Hz simulation clock.

    Tape already discounts rewards within each interval. Lambda acts on
    subsequent residuals, including across held commands. Concurrent
    decisions consume no simulated time and must not shorten the trace.
    """
    advantage = torch.empty_like(value)
    tail = next_value = 0.
    for i in reversed(range(len(value))):
        ticks = int(elapsed[i])
        discount = 0. if terminal[i] else GAMMA ** ticks
        delta = reward[i] + discount * next_value - value[i]
        tail = delta + discount * LAMBDA**ticks * tail
        advantage[i] = tail
        next_value = value[i]
    return advantage, advantage + value


def _collection_targets(reward, value, elapsed, terminal, kinds):
    """Use full discounted outcomes for pickup decisions, GAE for other actions.

    A load choice can be followed by hundreds of drive actions before the
    next credited volley. Discount by simulated time and keep same-tick
    decisions together. Each field has a separate terminal boundary.
    """
    adv, targets = _targets(reward, value, elapsed, terminal)
    future = 0.
    for i in reversed(range(len(kinds))):
        if terminal[i]:
            future = 0.
        future = reward[i] + GAMMA**int(elapsed[i])*future
        if kinds[i] == "intent" or kinds[i] in STRATEGY:
            targets[i] = future
            adv[i] = future-value[i]
    return adv, targets


@torch.no_grad()
def _trip_recovery_credit(reward, value, elapsed, terminal, kinds, raw, scaled, targets):
    """Apply semi-Markov GAE at V5 recovery decisions only.

    Bootstrapping immediately from the return head can reward a stationary
    escape solely because the heads disagree. Accumulate actual rewards up
    to the next escape on this trip. At the last escape use the observed
    discounted remainder of this field, including subsequent cycles. That
    preserves the full-match objective without an inter-head bootstrap.

    Each trip contributes one decision's loss weight in total. Scale these
    advantages without shifting their zero. All other heads retain the old
    traces, normalization and loss weights.
    """
    idx = [i for i, kind in enumerate(kinds) if kind == "escape"]
    stats = dict(mode="trip_v1", samples=len(idx), trips=0)
    if not idx:
        return raw, scaled, targets, None, stats

    stats.update(legacy_positive=int((scaled[idx] > 0).sum()),
                 legacy_raw_positive=int((raw[idx] > 0).sum()))
    realized = torch.zeros_like(targets)
    updated = targets.clone()
    weights = torch.ones_like(raw)
    trips = []
    future = interval = 0.
    ticks = 0
    following = None
    for i in reversed(range(len(kinds))):
        if terminal[i]:
            following = None
            future = 0.
        dt = int(elapsed[i])
        discount = GAMMA**dt
        future = reward[i] + discount*future
        if kinds[i] in ("outbound", "opening", "collect", "intent", "leave"):
            following = None
        if following is not None:
            ticks += dt
            interval = reward[i] + discount*interval
        if kinds[i] != "escape":
            continue
        realized[i] = future
        if following is None:
            trips.append([])
            updated[i] = future
        else:
            # The next value and its trace belong to the same recovery
            # head. Both discounts count all intervening simulated ticks.
            bootstrap = value[following] + LAMBDA**ticks*(updated[following]-value[following])
            updated[i] = interval + GAMMA**ticks*bootstrap
        trips[-1].append(i)
        following = i
        interval = 0.
        ticks = 0

    for trip in trips:
        weights[trip] = 1./len(trip)
    raw, scaled = raw.clone(), scaled.clone()
    raw[idx] = updated[idx] - value[idx]
    rms = ((weights[idx]*raw[idx].square()).sum()/len(trips)).sqrt().clamp_min(1.)
    scaled[idx] = raw[idx]/rms
    stats.update(trips=len(trips), lengths=[len(t) for t in reversed(trips)],
                 scale=rms.item(), positive=int((scaled[idx] > 0).sum()),
                 legacy_target_mae=(targets[idx]-realized[idx]).abs().mean().item(),
                 target_mae=(updated[idx]-realized[idx]).abs().mean().item())
    return raw, scaled, updated, weights, stats


def _credit_stats(kinds, raw, normalized):
    """Report the scale and sign of long-horizon credit alongside GAE."""
    indices = {"intent": [], "leave": [], "other": []}
    for i, kind in enumerate(kinds):
        indices[kind if kind in indices else "other"].append(i)
    return {key: dict(raw_mean=raw[idx].mean().item(),
                      raw_std=raw[idx].std(unbiased=False).item(),
                      positive_fraction=(normalized[idx] > 0).float().mean().item())
            for key, idx in indices.items() if idx}


def _motion_credit(trajectories, raw, normalized):
    """Summarize the actual pre- and post-normalization signals in slot order."""
    result = []
    offset = 0
    for field in trajectories:
        report = {}
        for kind in ("return", "escape"):
            idx = [offset+i for i, (s, _, _) in enumerate(field) if s.kind == kind]
            if idx:
                signal = normalized[idx]
                report[kind] = dict(samples=len(idx),
                                    ticks=sum(int(field[i-offset][2]) for i in idx),
                                    raw_mean=raw[idx].mean().item(),
                                    ppo_mean=signal.mean().item(),
                                    positive_fraction=(signal > 0).float().mean().item())
        result.append(report)
        offset += len(field)
    return result


@torch.no_grad()
def _departure_stats(samples, rewards, elapsed, terminal, raw, normalized):
    """Compare pickup credit with a next-exit bootstrap for reporting only.

    Rows are in rollout order. The first outbound decision after each
    departure gives an estimate of later trips before their outcomes are
    known. Neither it nor this comparison changes the training targets.
    """
    result = []
    future = 0.
    amounts = rewards.tolist()
    for i in reversed(range(len(samples))):
        s = samples[i]
        if terminal[i]:
            future = 0.
        if s.kind == "outbound":
            future = s.value.item()
            continue
        future = amounts[i] + GAMMA**int(elapsed[i])*future
        if s.kind == "leave" and s.raw.item() == 1:
            result.append(dict(tick=round(1600*s.state[24].item()),
                               held=round(64*s.state[8].item()),
                               probability=s.logp.exp().item(),
                               raw_advantage=raw[i].item(),
                               ppo_advantage=normalized[i].item(),
                               exit_bootstrap_advantage=future-s.value.item()))
    return result[::-1]


@torch.no_grad()
def _head(model, kind):
    if getattr(model, "strategy", None) is not None and kind in STRATEGY:
        layer = model.strategy.heads[kind]
        return torch.cat([layer.weight[0], layer.bias[:1]])
    if kind == "escape":
        return torch.cat([model.escape.weight.flatten(), model.escape.bias, model.escape_log_std])
    if kind == "opening":
        return torch.cat([p.flatten() for p in model.opener.parameters()])
    if kind == "intent":
        params = [model.intent.weight[0], model.intent.bias[:1]]
        if isinstance(model, RecoveryScorePolicy):
            params.append(model.intent_log_std.reshape(1))
        return torch.cat(params)
    layer = model.actor[kind] if kind in KINDS else model.options[kind]
    params = list(layer.parameters())
    if kind in ("collect","leave") and getattr(model,"pile",None) is not None:
        params.extend([model.pile.rank, model.pile.motion if kind == "collect" else model.pile.timing])
    if kind == "return" and getattr(model, "learned_return", False):
        params.extend(model.direct.parameters())
    if kind == "leave" and getattr(model, "learned_return", False):
        if getattr(model,"use_collection",False):
            params.extend(model.timing.parameters())
            params.extend(model.forecast.parameters())
            params.append(model.collection_mix)
            if model.fullness is not None:
                params.extend(model.fullness.parameters())
        elif getattr(model,"use_pickup_value",False):
            params.extend(model.pickup_value.parameters())
            params.append(model.pickup_mix)
        else:
            params.extend(model.leave_prior.parameters())
    if kind in DRIVE:
        params.append(model.log_std[kind])
    return torch.cat([p.flatten() for p in params])


def _prediction_chunks(model, samples, state, groups):
    """Bound CNN activations while preserving the full-batch PPO objective."""
    navigation = getattr(model, "navigation", None) is not None
    if navigation:
        # Use the original observation for every likelihood recomputation.
        # No frames are regenerated from the current simulator or hidden state.
        for kind, (idx, raw) in groups.items():
            for start in range(0, len(idx), MAP_BATCH):
                pick = idx[start:start+MAP_BATCH]
                if kind in NAVIGATION_KINDS:
                    frame = torch.stack([samples[i].frame for i in pick.tolist()])
                    dist, estimate = model.distribution(state[pick], kind, frame=frame)
                else:
                    dist, estimate = model.distribution(state[pick], kind)
                yield dist.log_prob(raw[start:start+MAP_BATCH]), estimate, dist.entropy()
    else:
        # Preserve the original reduction order for existing checkpoints.
        likelihoods, estimates, entropies = [], [], []
        for kind, (idx, raw) in groups.items():
            dist, estimate = model.distribution(state[idx], kind)
            likelihoods.append(dist.log_prob(raw))
            estimates.append(estimate)
            entropies.append(dist.entropy())
        yield torch.cat(likelihoods), torch.cat(estimates), torch.cat(entropies)


def update(model, opt, trajectories, epochs=4, *, recovery_credit=None):
    """Optimize a batch of completed, variable-duration per-slot trajectories.

    Each row holds (Sample, discounted interval reward in points, elapsed
    ticks). Decisions at the same instant can have zero ticks between them.
    """
    if not isinstance(epochs, Integral) or epochs < 1:
        raise ValueError("Expected at least one epoch")
    if recovery_credit is not None and (
            recovery_credit != "trip_v1" or not isinstance(model, CollectionScorePolicy)
            or not model.use_pickup_value or not model.use_collection):
        raise ValueError("Trip recovery credit requires the V5 collection policy")
    trajectories = list(trajectories)
    rows = [(s, r, dt, i == len(trip)-1)
            for trip in trajectories for i, (s, r, dt) in enumerate(trip)]
    kinds = getattr(model, "kinds", KINDS)
    counts = dict.fromkeys(kinds, 0)
    if not rows:
        return dict(samples=0, counts=counts, actor_delta=dict.fromkeys(KINDS, 0.),
                    loss=0., policy=0., value=0., entropy=0., ratio=1.,
                    clipped=0., grad_norm=0., mean_return=0.)

    samples, rewards, ticks, ends = zip(*rows)
    if any(not isinstance(n, Integral) or n < 0 for n in ticks):
        raise ValueError("Expected nonnegative integer decision intervals")
    if any(s.kind not in kinds for s in samples):
        raise ValueError("Unknown action kind")
    if getattr(model, "strategy", None) is not None and any(s.kind not in STRATEGY for s in samples):
        raise ValueError("Frozen driver decisions must not enter the strategy tape")
    navigation = getattr(model, "navigation", None)
    if any((s.frame is not None) != (navigation is not None and s.kind in NAVIGATION_KINDS)
           for s in samples):
        raise ValueError("Navigation frames do not match this rollout policy")
    state = torch.stack([s.state for s in samples])
    values = torch.stack([s.value for s in samples])
    old = torch.stack([s.logp for s in samples])
    rewards = torch.tensor(rewards, dtype=torch.float32) / 100.
    if not all(torch.isfinite(v).all() for v in (state, values, old, rewards)):
        raise FloatingPointError("Nonfinite score trajectory")
    pickup_credit = getattr(model, "use_pickup_value", False)
    if pickup_credit:
        row_kinds = [s.kind for s in samples]
        adv, returns = _collection_targets(rewards, values, ticks, ends, row_kinds)
    else:
        adv, returns = _targets(rewards, values, ticks, ends)
    raw_adv = adv
    std = adv.std(unbiased=False)
    if std > 1.e-6:
        adv = (adv - adv.mean()) / std
    else:
        # A singleton or constant batch would lose its gradient if centered.
        adv = adv / adv.abs().mean().clamp_min(1.)

    diagnostics = dict(trace_unit="tick")
    loss_weights = None
    if recovery_credit is not None:
        raw_adv, adv, returns, loss_weights, diagnostics["recovery_credit"] = (
            _trip_recovery_credit(rewards, values, ticks, ends, row_kinds,
                                  raw_adv, adv, returns))
    if getattr(model,"pile",None) is not None:
        from .pile_attention import pile_stats
        diagnostics["piles"] = pile_stats(state[..., :96], [s.kind for s in samples])
    if pickup_credit:
        diagnostics["motion_credit"] = _motion_credit(trajectories, raw_adv, adv)
        diagnostics["credit"] = _credit_stats(row_kinds, raw_adv, adv)
        diagnostics["departures"] = _departure_stats(samples, rewards, ticks, ends, raw_adv, adv)
    if hasattr(getattr(model, "strategy", None), "anticipate"):
        # Row order is field order, then time. Keep initial offers distinct
        # from burst reviews for auditing rare on-policy decisions.
        diagnostics["ferry_choices"] = [
            dict(field=field, tick=round(float(s.state[24])*1600),
                 review=bool(s.state[96+CHANNELS.index("sent")] > 0),
                 action=int(s.raw), probability=float(s.logp.exp() if s.raw else 1-s.logp.exp()),
                 advantage=float(adv[i]), raw_advantage=float(raw_adv[i]))
            for i,(field, s) in enumerate((j, row[0]) for j, trip in enumerate(trajectories)
                                          for row in trip) if s.kind=="ferry"]

    # Compute credit in time order before grouping decisions by head. Each
    # decision sees exactly the distribution from which it was sampled.
    groups = {}
    for kind in kinds:
        indices = [i for i, s in enumerate(samples) if s.kind == kind]
        counts[kind] = len(indices)
        if indices:
            raw = torch.stack([samples[i].raw for i in indices])
            if not torch.isfinite(raw).all():
                raise FloatingPointError("Nonfinite score action")
            groups[kind] = (torch.tensor(indices), raw)
    order = torch.cat([idx for idx, _ in groups.values()])
    old, adv, returns = old[order], adv[order], returns[order]
    if loss_weights is not None:
        loss_weights = loss_weights[order]
    before = {k: _head(model, k) for k in kinds}
    if navigation is not None:
        initial = {k: p.detach().clone() for k,p in navigation.named_parameters()}
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        offset = 0
        ratios = []
        policy = critic = entropy = loss = 0.
        for logp, estimate, ent in _prediction_chunks(model, samples, state, groups):
            selected = slice(offset, offset + len(logp))
            offset += len(logp)
            ratio = (logp - old[selected]).exp()
            a = adv[selected]
            surrogate = torch.minimum(ratio * a, ratio.clamp(.8, 1.2) * a)
            if loss_weights is None:
                p = -surrogate.mean()
                v = F.smooth_l1_loss(estimate, returns[selected])
                e = ent.mean()
            else:
                w = loss_weights[selected]
                p = -(w*surrogate).mean()
                v = (w*F.smooth_l1_loss(estimate, returns[selected], reduction="none")).mean()
                e = (w*ent).mean()
            objective = p + .5 * v - .005 * e
            if not torch.isfinite(ratio).all() or not torch.isfinite(objective):
                raise FloatingPointError("Nonfinite score PPO objective")
            # One optimizer step and one global gradient clip per epoch,
            # including tiny retry heads and the final partial chunk.
            weight = len(logp) / len(rows)
            (objective * weight).backward()
            ratios.append(ratio.detach())
            policy = policy + p.detach()*weight
            critic = critic + v.detach()*weight
            entropy = entropy + e.detach()*weight
            loss = loss + objective.detach()*weight
        ratio = torch.cat(ratios)
        norm = nn.utils.clip_grad_norm_(model.parameters(), .8, error_if_nonfinite=True)
        opt.step()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite score PPO parameters")

    if navigation is not None:
        stats = map_stats(model, samples, groups)
        with torch.no_grad():
            stats["parameter_delta"] = {
                group: sum((p-initial[k]).square().sum().item()
                           for k,p in navigation.named_parameters() if k.startswith(group+"."))**.5
                for group in ("encoder", "fusion", "heads")}
        diagnostics["navigation"] = stats
    return dict(samples=len(rows), counts=counts, loss=loss.item(), policy=policy.item(),
                value=critic.item(), grad_norm=norm.item(), entropy=entropy.item(),
                mean_return=returns.mean().item(), ratio=ratio.mean().item(),
                clipped=((ratio - 1.).abs() > .2).float().mean().item(),
                actor_delta={k: (_head(model, k) - before[k]).norm().item() for k in kinds},
                **diagnostics)
