"""Self-supervised anomaly synthesis used to train RAID's filter (paper Sec. 3.5).

GPU port of the official generator (`method/RAID/RAID/dataset/dataset_multiclass.py`,
`generate_anomaly`): a Perlin-noise mask (scales 2^[0,6), rotated by
U(-90, 90) deg, threshold 0.3) restricted to the object foreground (Otsu,
per-category mode), filled with an anomaly source built from the image itself
(3 random photometric/geometric augmentations; half of the time additionally
shuffled as an 8x8 grid of transposed cells), blended with
beta ~ U(0, 0.8). Half of the samples are left normal. (In the official code
the DTD texture branch is overwritten by the self-augmented image, so no
external texture dataset is used.)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# official foreground modes: 1 = object darker than a bright background,
# 2 = object brighter than a dark background, 3 = whole image (textures etc.)
FOREGROUND_MODE = {
    "screw": 1, "bottle": 1, "capsule": 1, "zipper": 1,
    "hazelnut": 2, "pill": 2, "metal_nut": 2, "toothbrush": 2,
}


def _u(gen: torch.Generator, lo: float, hi: float) -> float:
    return lo + (hi - lo) * float(torch.rand((), generator=gen))


def _randint(gen: torch.Generator, lo: int, hi: int) -> int:
    return int(torch.randint(lo, hi, (), generator=gen))


def perlin_noise(h: int, w: int, ry: int, rx: int, gen: torch.Generator, device) -> torch.Tensor:
    fade = lambda t: 6 * t ** 5 - 15 * t ** 4 + 10 * t ** 3  # noqa: E731
    ys = torch.arange(h, device=device, dtype=torch.float32) * ry / h
    xs = torch.arange(w, device=device, dtype=torch.float32) * rx / w
    yi, xi = ys.floor().long(), xs.floor().long()
    yf, xf = ys - yi, xs - xi
    angles = (2 * math.pi * torch.rand(ry + 1, rx + 1, generator=gen)).to(device)
    grads = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
    Y, X = torch.meshgrid(yi, xi, indexing="ij")
    YF, XF = torch.meshgrid(yf, xf, indexing="ij")

    def dot(oy: int, ox: int) -> torch.Tensor:
        g = grads[Y + oy, X + ox]
        return g[..., 0] * (YF - oy) + g[..., 1] * (XF - ox)

    ty, tx = fade(YF), fade(XF)
    n0 = torch.lerp(dot(0, 0), dot(1, 0), ty)
    n1 = torch.lerp(dot(0, 1), dot(1, 1), ty)
    return math.sqrt(2) * torch.lerp(n0, n1, tx)


def rotate(img: torch.Tensor, degrees: float) -> torch.Tensor:
    """Rotate [C, H, W] about the centre, constant-0 fill."""
    a = math.radians(degrees)
    theta = torch.tensor([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0]],
                         device=img.device, dtype=img.dtype)[None]
    grid = F.affine_grid(theta, (1, *img.shape), align_corners=False)
    return F.grid_sample(img[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


def _gray(img: torch.Tensor) -> torch.Tensor:
    return 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]


def otsu_threshold(gray: torch.Tensor) -> float:
    hist = torch.histc(gray.clamp(0, 255), bins=256, min=0, max=255)
    p = hist / hist.sum()
    levels = torch.arange(256, device=gray.device, dtype=torch.float32)
    w0 = torch.cumsum(p, 0)
    mu = torch.cumsum(p * levels, 0)
    mu_t = mu[-1]
    w1 = 1 - w0
    between = (mu_t * w0 - mu) ** 2 / (w0 * w1).clamp_min(1e-12)
    between[(w0 <= 0) | (w1 <= 0)] = -1
    return float(between.argmax())


def foreground_mask(img: torch.Tensor, category: str) -> torch.Tensor:
    mode = FOREGROUND_MODE.get(category, 3)
    if mode == 3:
        return torch.ones(img.shape[1:], device=img.device)
    gray = _gray(img)
    t = otsu_threshold(gray)
    bright = (gray > t).float()
    return 1.0 - bright if mode == 1 else bright


# ---- the 10 augmenters of the official generator (imgaug equivalents) ----

def _gamma(x, g):
    gam = torch.tensor([_u(g, 0.5, 2.0) for _ in range(3)], device=x.device).view(3, 1, 1)
    return 255.0 * (x / 255.0).clamp(0, 1) ** gam


def _mul_add_brightness(x, g):
    mul, add = _u(g, 0.8, 1.2), _u(g, -30, 30)
    y = _gray(x)
    return (x + (y * mul + add - y)[None]).clamp(0, 255)


def _sharpness(x, g):
    k = torch.ones(3, 3, device=x.device)
    k[1, 1] = 5.0
    k = (k / k.sum()).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    smooth = F.conv2d(F.pad(x[None], (1, 1, 1, 1), mode="replicate"), k, groups=3)[0]
    return (smooth + _u(g, 0.0, 2.0) * (x - smooth)).clamp(0, 255)


def _rgb_to_hsv(x):
    r, gg, b = x[0], x[1], x[2]
    mx, _ = x.max(0)
    mn, _ = x.min(0)
    d = mx - mn
    h = torch.zeros_like(mx)
    m = d > 0
    rc = torch.where(m, (mx - r) / d.clamp_min(1e-6), h)
    gc = torch.where(m, (mx - gg) / d.clamp_min(1e-6), h)
    bc = torch.where(m, (mx - b) / d.clamp_min(1e-6), h)
    h = torch.where(mx == r, bc - gc, torch.where(mx == gg, 2.0 + rc - bc, 4.0 + gc - rc))
    h = torch.where(m, (h / 6.0) % 1.0, torch.zeros_like(h))
    s = torch.where(mx > 0, d / mx.clamp_min(1e-6), torch.zeros_like(mx))
    return h, s, mx


def _hsv_to_rgb(h, s, v):
    i = torch.floor(h * 6.0)
    f = h * 6.0 - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    i = i.long() % 6
    r = torch.stack([v, q, p, p, t, v])
    gg = torch.stack([t, v, v, q, p, p])
    b = torch.stack([p, p, t, v, v, q])
    idx = i[None]
    return torch.stack([r.gather(0, idx)[0], gg.gather(0, idx)[0], b.gather(0, idx)[0]])


def _hue_saturation(x, g):
    dh, ds = _randint(g, -50, 51), _randint(g, -50, 51)
    h, s, v = _rgb_to_hsv(x / 255.0)
    h = (h + dh / 255.0) % 1.0
    s = (s + ds / 255.0).clamp(0, 1)
    return 255.0 * _hsv_to_rgb(h, s, v)


def _solarize(x, g):
    if float(torch.rand((), generator=g)) >= 0.5:
        return x
    t = _u(g, 32, 128)
    return torch.where(x >= t, 255.0 - x, x)


def _posterize(x, g):
    bits = _randint(g, 1, 9)
    step = 2 ** (8 - bits)
    return torch.floor(x / step) * step


def _invert(x, g):
    return 255.0 - x


def _autocontrast(x, g):
    cut = _u(g, 0.0, 20.0) / 100.0
    flat = x.reshape(3, -1)
    lo = torch.quantile(flat, cut, dim=1).view(3, 1, 1)
    hi = torch.quantile(flat, 1 - cut, dim=1).view(3, 1, 1)
    scale = 255.0 / (hi - lo).clamp_min(1e-6)
    return torch.where(hi > lo, ((x - lo) * scale).clamp(0, 255), x)


def _equalize(x, g):
    out = []
    for c in range(3):
        ch = x[c].round().clamp(0, 255)
        hist = torch.histc(ch, bins=256, min=0, max=255)
        cdf = torch.cumsum(hist, 0)
        cdf_min = cdf[hist > 0][0]
        denom = (cdf[-1] - cdf_min).clamp_min(1)
        lut = ((cdf - cdf_min) / denom * 255.0).clamp(0, 255)
        out.append(lut[ch.long()])
    return torch.stack(out)


def _rotate45(x, g):
    return rotate(x, _u(g, -45, 45))


AUGMENTERS = [_gamma, _mul_add_brightness, _sharpness, _hue_saturation, _solarize,
              _posterize, _invert, _autocontrast, _equalize, _rotate45]


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    for i in torch.randperm(len(AUGMENTERS), generator=gen)[:3].tolist():
        x = AUGMENTERS[i](x, gen)
    return x


def structure_shuffle(x: torch.Tensor, gen: torch.Generator, grid: int = 8) -> torch.Tensor:
    c, h, w = x.shape
    gh, gw = h // grid, w // grid
    cells = x.reshape(c, grid, gh, grid, gw).permute(1, 3, 0, 4, 2).reshape(grid * grid, c, gw, gh)  # transposed cells
    cells = cells[torch.randperm(grid * grid, generator=gen).to(x.device)]
    return cells.reshape(grid, grid, c, gh, gw).permute(2, 0, 3, 1, 4).reshape(c, h, w)


def synthesize(images: torch.Tensor, categories: list[str], gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """images: [B, 3, H, W] float in [0, 255]. Returns (images, masks [B, 1, H, W])."""
    out, masks = [], []
    b, _, h, w = images.shape
    for i in range(b):
        img = images[i]
        if float(torch.rand((), generator=gen)) <= 0.5:   # official: anomaly only if rand > 0.5
            out.append(img)
            masks.append(torch.zeros(1, h, w, device=img.device))
            continue
        src = augment(img.clone(), gen)
        if float(torch.rand((), generator=gen)) >= 0.5:
            src = structure_shuffle(src, gen)
        sy, sx = 2 ** _randint(gen, 0, 6), 2 ** _randint(gen, 0, 6)
        noise = rotate(perlin_noise(h, w, sy, sx, gen, img.device)[None], _u(gen, -90, 90))[0]
        m = (noise > 0.3).float() * foreground_mask(img, categories[i])
        beta = _u(gen, 0.0, 1.0) * 0.8
        m3 = m[None]
        aug = img * (1 - m3) + (1 - beta) * src * m3 + beta * img * m3
        out.append(aug.clamp(0, 255).floor())
        masks.append(m3)
    return torch.stack(out), torch.stack(masks)
