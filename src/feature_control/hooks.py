"""Reading and steering mean-pooled VLM-prefix representations of LeRobot pi0 / pi0.5 / SmolVLA policies.

Paper notation (Buurmeijer et al. 2026):
  X_l in R^{N x d}  hidden state after layer l over the N prefix tokens (images + language[+ state])
  x_l = (1/N) X_l^T 1_N                      mean-pooled representation (Eq. 2)
  g_l(X) = X + 1_N u^T                       broadcast additive intervention (Eq. 5): shifts x_l by exactly u

pi0 / pi0.5 (PI05Pytorch.sample_actions): the prefix goes through `paligemma.model.language_model` alone
(filling the KV cache); the action expert then attends to that cache during denoising. A forward hook on
`language_model.layers[l]` therefore sees exactly X_l of the VLM prefix.

SmolVLA (VLAFlowMatching.sample_actions): the prefix pass is `vlm_with_expert.forward(inputs_embeds=
[prefix, None])`, which runs the SmolVLM2 text layers in a MANUAL loop (it calls `layer.self_attn.*`,
`layer.post_attention_layernorm` and `layer.mlp` directly), so a forward hook on the decoder layer never
fires. Per layer the loop computes
    r   = X_{l-1} + o_proj(attn)          (input of post_attention_layernorm)
    X_l = r + mlp(post_attention_layernorm(r))
so we read X_l = (input of post_attention_layernorm) + (output of mlp), and steer by adding u to the mlp
output (X_l <- X_l + 1 u^T). Denoising runs with `inputs_embeds=[None, suffix]` and reads the cached prefix
K/V, so these hooks fire once per prediction, only in the prefix pass.

In both models layer l's K/V are computed from layer l's INPUT, so a shift of the LAST layer's output
reaches nothing (the final norm output of the prefix pass is discarded). The last layer can be read but
steering it cannot change the actions.

Mean pooling uses only valid (non-padding) prefix tokens: language tokens are padded and missing cameras
are masked. The paper says "mean over the N token rows" without mentioning padding; pooling over padding
would make x_l depend on prompt length.

Pooling variants (which valid tokens enter the mean):
  "all"       every valid prefix token (paper)
  "no_state"  all but the state token(s). SmolVLA appends ONE token = state_proj(state) at the end of the
              prefix, in its own attention block: image/language tokens cannot attend to it, so they carry
              no proprioception. Under "all" a linear probe can read x, y, z, ... straight off that one
              token; "no_state" asks whether the VISUAL/language tokens encode the feature.
              (pi0.5 has no state token in the prefix, so there "no_state" == "all".)
  "images"    image tokens only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

POOLINGS = ("all", "no_state", "images")

_LAYER_PATHS = (
    "model.paligemma_with_expert.paligemma.model.language_model.layers",  # lerobot pi0 / pi05
    "model.paligemma_with_expert.paligemma.language_model.model.layers",  # older transformers layout
    "model.vlm_with_expert.vlm.model.text_model.layers",  # lerobot smolvla
)


def _getattr_path(obj, path):
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def is_manual_loop(policy) -> bool:
    """True for SmolVLA, whose VLM layers are executed piecewise (decoder-layer hooks don't fire)."""
    return hasattr(policy.model, "vlm_with_expert")


def find_vlm_layers(policy) -> torch.nn.ModuleList:
    if is_manual_loop(policy):
        layers = policy.model.vlm_with_expert.get_vlm_model().text_model.layers
        if isinstance(layers, torch.nn.ModuleList) and len(layers) > 0:
            return layers
    for path in _LAYER_PATHS:
        try:
            layers = _getattr_path(policy, path)
        except AttributeError:
            continue
        if isinstance(layers, torch.nn.ModuleList) and len(layers) > 0:
            return layers
    raise RuntimeError(
        "Could not find the VLM decoder layers. Print the policy and add the path to _LAYER_PATHS."
    )


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


def _replace_hidden(out, new):
    if isinstance(out, tuple):
        return (new, *out[1:])
    return new


def attach_layer_hook(layer, manual: bool, fn) -> list:
    """Call fn(X_l) on the output hidden state of `layer`. fn returns None (read only) or a delta D with
    X_l's shape and dtype; the layer output then becomes X_l + D. Returns the hook handles."""
    if not manual:
        def hook(_mod, _inp, out):
            h = _hidden(out)
            d = fn(h)
            return None if d is None else _replace_hidden(out, h + d)
        return [layer.register_forward_hook(hook)]

    box = {}

    def pre(_mod, args):
        box["r"] = args[0]  # r = X_{l-1} + attention output (not modified in place later)

    def post(_mod, _inp, out):
        r = box.pop("r", None)
        if r is None:
            return None
        d = fn(r + out)
        # The loop then does out += r (in place), so X_l becomes r + out + D.
        return None if d is None else out + d

    return [layer.post_attention_layernorm.register_forward_pre_hook(pre), layer.mlp.register_forward_hook(post)]


class PrefixMask:
    """Captures the prefix padding mask (and token layout) by wrapping `policy.model.embed_prefix`.

    Layout in both LeRobot implementations: [image tokens per camera][language tokens][state token(s)]
    (state tokens only in SmolVLA), optionally followed by padding up to `prefix_length` (SmolVLA, 0 = off).
    """

    def __init__(self, policy):
        self.model = policy.model
        self.orig = self.model.embed_prefix
        self.mask: torch.Tensor | None = None  # (B, N) bool, valid tokens
        self.counts: dict = {}
        self._segments: dict[str, torch.Tensor] = {}

        def wrapped(*args, **kwargs):
            embs, pad_masks, att_masks = self.orig(*args, **kwargs)
            self._set(pad_masks, args, kwargs)
            return embs, pad_masks, att_masks

        self.model.embed_prefix = wrapped

    def _set(self, pad_masks, args, kwargs):
        self.mask = pad_masks
        self._segments = {"all": pad_masks}
        B, N = pad_masks.shape
        lang = args[2] if len(args) > 2 else kwargs.get("lang_tokens", kwargs.get("tokens"))
        state = args[4] if len(args) > 4 else kwargs.get("state")
        n_lang = int(lang.shape[1]) if lang is not None else 0
        n_state = 0 if state is None else (int(state.shape[1]) if state.ndim == 3 else 1)
        if getattr(self.model, "prefix_length", 0) and int(self.model.prefix_length) > 0:
            # Trailing padding of unknown length: segment positions can't be inferred from the end.
            self.counts = {"n_tokens": N, "n_lang": n_lang, "n_state": n_state, "segments": False}
            return
        img_end = N - n_lang - n_state
        pos = torch.arange(N, device=pad_masks.device)[None, :]
        self._segments["no_state"] = pad_masks & (pos < N - n_state)
        self._segments["images"] = pad_masks & (pos < img_end)
        self.counts = {
            "n_tokens": N, "n_image": img_end, "n_lang": n_lang, "n_state": n_state, "segments": True,
            "valid_tokens_mean": float(pad_masks.float().sum(1).mean()),
            "valid_image_tokens_mean": float(self._segments["images"].float().sum(1).mean()),
        }

    def remove(self):
        self.model.embed_prefix = self.orig

    def select(self, pooling: str = "all") -> torch.Tensor:
        if pooling not in self._segments:
            raise ValueError(f"pooling '{pooling}' unavailable (layout {self.counts})")
        return self._segments[pooling]

    def weights(self, dtype, pooling: str = "all") -> torch.Tensor:
        """(B, N, 1) averaging weights: 1/n_selected on the selected valid tokens, 0 elsewhere."""
        m = self.select(pooling).to(dtype)
        return (m / m.sum(dim=1, keepdim=True).clamp(min=1.0)).unsqueeze(-1)


def pooled(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Masked mean over tokens, in float32. h: (B, N, d), w: (B, N, 1) -> (B, d)."""
    return (h.float() * w.float()).sum(dim=1)


class PrefixTap:
    """Records x_l for the selected layers (and pooling variants) on every prefix pass."""

    def __init__(self, policy, layer_ids=None, poolings=("all",)):
        self.layers = find_vlm_layers(policy)
        self.manual = is_manual_loop(policy)
        self.layer_ids = list(range(len(self.layers))) if layer_ids is None else list(layer_ids)
        self.poolings = list(poolings)
        self.mask = PrefixMask(policy)
        self.store = self._empty()
        self.enabled = True
        self.handles = []
        for l in self.layer_ids:
            self.handles += attach_layer_hook(self.layers[l], self.manual, self._make(l))

    def _empty(self):
        return {p: {l: [] for l in self.layer_ids} for p in self.poolings}

    def _make(self, l):
        def fn(h):
            if self.enabled and self.mask.mask is not None:
                h = h.detach()
                for p in self.poolings:
                    x = pooled(h, self.mask.weights(torch.float32, p))
                    self.store[p][l].append(x.cpu().numpy().astype(np.float16))
            return None
        return fn

    def pop(self) -> dict[str, dict[int, np.ndarray]]:
        """{pooling: {layer: (K, d) float16}}"""
        out = {p: {l: np.concatenate(v, axis=0) if v else None for l, v in s.items()} for p, s in self.store.items()}
        self.store = self._empty()
        return out

    def remove(self):
        for h in self.handles:
            h.remove()
        self.mask.remove()


@dataclass
class Probe:
    """Linear observer xi = W.x + b in RAW (unstandardised) representation space."""

    layer: int
    feature: str
    W: np.ndarray  # (d,)
    b: float
    kind: str  # "regression" | "classification" (xi is the logit)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        W = torch.as_tensor(self.W, device=x.device, dtype=torch.float64)
        return x.double() @ W + self.b


@dataclass
class Steer:
    """One intervention at one layer.

    mode="fixed":      u = alpha * W / ||W||   (output-sensitivity sweep; alpha in units of ||x_l||, see below)
    mode="controller": u = argmin ||u||^2 s.t. xi_min <= W.(x+u)+b <= xi_max   (paper Eq. 6-7)
    """

    probe: Probe
    mode: str = "controller"
    alpha: float = 0.0
    xi_min: float = -np.inf
    xi_max: float = np.inf
    margin: float = 0.0  # aim this far inside the interval (the paper's u lands exactly on the boundary)
    stats: dict = field(default_factory=lambda: {"calls": 0, "active": 0, "xi_before": [], "xi_after": [],
                                                 "u_norm": [], "x_norm": []})

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, d) float32 pooled representation -> u: (B, d)."""
        W = torch.as_tensor(self.probe.W, device=x.device, dtype=torch.float64)
        x = x.double()
        if self.mode == "fixed":
            # Scale relative to the representation norm so alpha means the same thing at every layer.
            return ((self.alpha * x.norm(dim=1, keepdim=True)) * (W / W.norm())[None, :]).float()
        xi = x @ W + self.probe.b
        target = torch.clamp(xi, min=self.xi_min + self.margin, max=self.xi_max - self.margin)
        return (((target - xi) / (W @ W))[:, None] * W[None, :]).float()


class PrefixSteer:
    """Applies Steer interventions (one per layer) as X_l <- X_l + 1 u^T on the pooled prefix tokens.

    `pooling` must match the pooling the probes were fit on: u is added to exactly the tokens that enter
    that mean, so the pooled representation shifts by exactly u.
    """

    def __init__(self, policy, steers: list[Steer], pooling: str = "all"):
        self.layers = find_vlm_layers(policy)
        self.manual = is_manual_loop(policy)
        self.mask = PrefixMask(policy)
        self.steers = steers
        self.pooling = pooling
        self.enabled = True
        self.handles = []
        for s in steers:
            self.handles += attach_layer_hook(self.layers[s.probe.layer], self.manual, self._make(s))

    def _make(self, s: Steer):
        def fn(h):
            if not self.enabled or self.mask.mask is None:
                return None
            w = self.mask.weights(h.dtype, self.pooling)
            x = pooled(h, w)
            u = s.delta(x)
            valid = (w > 0).to(h.dtype)  # broadcast to the pooled tokens only -> pooled shift is exactly u
            d = valid * u[:, None, :].to(h.dtype)
            st = s.stats
            st["calls"] += 1
            un = u.norm(dim=1)
            st["active"] += int((un > 0).sum())
            st["u_norm"] += un.tolist()
            st["x_norm"] += x.norm(dim=1).tolist()
            st["xi_before"] += s.probe.value(x).tolist()
            st["xi_after"] += s.probe.value(pooled(h + d, w)).tolist()
            return d
        return fn

    def remove(self):
        for h in self.handles:
            h.remove()
        self.mask.remove()
