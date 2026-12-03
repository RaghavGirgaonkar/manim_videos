from manim import *
import numpy as np

# ---------------------------------------------------------------------------
#  The two-element interferometer  (~2 min)
#  Render:  manim -pqh twoelementinterferometer.py TwoElementInterferometer
# ---------------------------------------------------------------------------

GROUND_Y = -0.5
A1 = np.array([-1.5, 0.5, 0.0])        # dish vertices
A2 = np.array([4.5, 0.5, 0.0])
B_LEN = A2[0] - A1[0]                  # baseline (scene units)
LAM = 1.5                              # wavelength (scene units) -> b = 4 lambda
B_LAM = B_LEN / LAM
THETA0 = 55 * DEGREES

SKY_C = np.array([2.1, -3.5, 0.0])     # centre of the sky dome
SKY_R = 4.3
SKY_A = 0.5                            # fringe amplitude drawn on the dome
PB_SIG = 0.2                           # primary-beam width [rad]
NPTS = 1600


def unit(th):
    return np.array([np.cos(th), np.sin(th), 0.0])


def polyline(points, color=WHITE, width=3, opacity=1.0):
    return VMobject(stroke_color=color, stroke_width=width,
                    stroke_opacity=opacity).set_points_as_corners(points)


def dish_at(v, th, scale=1.0, color=WHITE, width=4):
    """Parabolic dish with its vertex at v, pointing along angle th."""
    t = np.linspace(-0.6, 0.6, 30)
    pts = np.stack([t, 0.4 * t**2, 0 * t], 1) * scale
    rot = th - PI / 2
    c, s = np.cos(rot), np.sin(rot)
    pts = np.stack([c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1],
                    0 * t], 1) + v
    dish = VMobject(stroke_color=color, stroke_width=width).set_points_smoothly(pts)
    tip = v + unit(th) * 0.45 * scale
    feed = VGroup(Line(v, tip, stroke_width=2 * scale + 0.5, color=GREY_B),
                  Dot(tip, radius=0.04 * scale + 0.01, color=GREY_B))
    return VGroup(dish, feed)


def dome_curve(fn, th_lo=0.0, th_hi=PI, n=NPTS, **kw):
    th = np.linspace(th_lo, th_hi, n)
    r = SKY_R + SKY_A * fn(th)
    pts = SKY_C + np.stack([r * np.cos(th), r * np.sin(th), 0 * th], 1)
    return polyline(pts, **kw)


def fringe(b_lam):
    return lambda th: np.cos(TAU * b_lam * np.cos(th))


def envelope(pc):
    return lambda th: np.exp(-0.5 * ((th - pc) / PB_SIG) ** 2)


def array_icon(x, color=WHITE):
    """Small antenna (post + dish) on the sky-section ground, x relative to dome centre."""
    base = SKY_C + RIGHT * x
    v = base + UP * 0.5
    return VGroup(Line(base, v, color=GREY_A, stroke_width=3),
                  dish_at(v, PI / 2, 0.5, color=color, width=3))


def sky_arrow(th1, th2, r, color=WHITE):
    a = SKY_C + r * unit(th1)
    b = SKY_C + r * unit(th2)
    return DoubleArrow(a, b, buff=0, color=color, stroke_width=3,
                       tip_length=0.12, max_tip_length_to_length_ratio=0.5)


# ------------------------- 12-antenna array example ------------------------
ARR_LAM = 0.21                                     # 1.4 GHz
_ARM_ANG = np.deg2rad([95.0, 215.0, 335.0])
_ARM_D = np.array([90.0, 200.0, 340.0, 520.0])      # metres along each arm
ANT = np.array([[d * np.cos(a), d * np.sin(a)] for a in _ARM_ANG for d in _ARM_D])
PAIRS = [(i, j) for i in range(len(ANT)) for j in range(i + 1, len(ANT))]
BL = np.array([ANT[j] - ANT[i] for i, j in PAIRS])  # (66, 2) East, North [m]
LAT, DEC = np.deg2rad(34.0), np.deg2rad(60.0)
H_GRID = np.deg2rad(np.linspace(-4, 4, 161) * 15)  # hour angle


def uv_tracks():
    E, N = BL[:, 0:1], BL[:, 1:2]
    X, Y, Z = -N * np.sin(LAT), E, N * np.cos(LAT)
    H = H_GRID[None, :]
    u = np.sin(H) * X + np.cos(H) * Y
    v = -np.sin(DEC) * np.cos(H) * X + np.sin(DEC) * np.sin(H) * Y + np.cos(DEC) * Z
    return u / ARR_LAM, v / ARR_LAM                 # in wavelengths, (66, 161)


UU, VV = uv_tracks()
H0 = len(H_GRID) // 2
UVMAX = 1.08 * np.max(np.hypot(UU, VV))
NG, DU, CROP = 512, 40.0, 128                      # FFT grid


def sampling(hmax_idx):
    sl = slice(H0 - hmax_idx, H0 + hmax_idx + 1)
    u = np.concatenate([UU[:, sl].ravel(), -UU[:, sl].ravel()])
    v = np.concatenate([VV[:, sl].ravel(), -VV[:, sl].ravel()])
    S = np.zeros((NG, NG))
    np.add.at(S, (np.round(v / DU).astype(int) + NG // 2,
                  np.round(u / DU).astype(int) + NG // 2), 1.0)
    return S


def crop(img):
    c = NG // 2
    return img[c - CROP // 2:c + CROP // 2, c - CROP // 2:c + CROP // 2][::-1]


def psf_of(S):
    p = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.ifftshift(S))))
    return p / p.max()


def convolve_S(sky, S):
    d = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(sky))
                                              * np.fft.ifftshift(S))))
    return d / (S.sum() / NG**2)


def noisy_dirty(sky, S, rms=0.03, seed=3):
    """Dirty image of `sky` plus thermal (visibility) noise with the given image rms."""
    rng = np.random.default_rng(seed)
    n = convolve_S(rng.normal(0, 1, (NG, NG)), S)
    c, h = NG // 2, CROP // 2
    n *= rms / n[c - h:c + h, c - h:c + h].std()
    return convolve_S(sky, S) + n


def hogbom_clean(dirty, psf, gain=0.1, niter=4000, thresh=0.09):
    """Hogbom CLEAN inside the displayed window. Returns (model, residual)."""
    res, model = dirty.copy(), np.zeros_like(dirty)
    c, h = NG // 2, CROP // 2
    y0 = x0 = c - h
    for _ in range(niter):
        box = res[y0:y0 + CROP, x0:x0 + CROP]
        yy, xx = np.unravel_index(np.argmax(np.abs(box)), box.shape)
        p = box[yy, xx]
        if abs(p) < thresh:
            break
        y, x = yy + y0, xx + x0
        model[y, x] += gain * p
        res[y0:y0 + CROP, x0:x0 + CROP] -= gain * p * psf[c + y0 - y:c + y0 - y + CROP,
                                                         c + x0 - x:c + x0 - x + CROP]
    return model, res


def _gauss_img(x0, y0, sig, amp):
    y, x = np.mgrid[0:NG, 0:NG] - NG // 2
    return amp * np.exp(-0.5 * (((x - x0) ** 2 + (y - y0) ** 2) / sig**2))


SKY = np.zeros((NG, NG))
for (px, py, a) in [(-30, 22, 1.0), (28, 34, 0.6), (12, -32, 0.8), (40, -8, 0.4)]:
    SKY[NG // 2 + py, NG // 2 + px] += a
SKY_EXT = _gauss_img(-18, -14, 9.0, 0.035)
SKY_TOTAL = SKY + SKY_EXT

_CM = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99],
                [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]],
               dtype=float)


def cmap(x):
    x = np.clip(x, 0, 1) * (len(_CM) - 1)
    i = np.minimum(x.astype(int), len(_CM) - 2)
    f = (x - i)[..., None]
    return (_CM[i] * (1 - f) + _CM[i + 1] * f).astype(np.uint8)


def make_image(arr, vmin, vmax, size, center):
    img = ImageMobject(cmap((arr - vmin) / (vmax - vmin)))
    img.stretch_to_fit_width(size)
    img.stretch_to_fit_height(size)
    img.move_to(center)
    return img


class TwoElementInterferometer(Scene):
    def construct(self):
        self.clock = ValueTracker(0)
        self.clock.add_updater(lambda m, dt: m.increment_value(dt))
        self.add(self.clock)
        self.th = ValueTracker(THETA0)

        self.title()
        self.setup_antennas()
        self.geometric_delay()
        self.correlator()
        self.fringes_in_time()
        self.sky_pattern()
        self.primary_beam()
        self.more_antennas()
        self.summary()
        self.array_example()
        self.references()

    # ------------------------------------------------------------------
    def tag(self, text):
        new = Text(text, font_size=26, color=BLUE).to_corner(UR, buff=0.3)
        if getattr(self, "_tag", None) is None:
            self.play(FadeIn(new, shift=DOWN * 0.2), run_time=0.5)
        else:
            self.play(FadeOut(self._tag, shift=UP * 0.2), FadeIn(new, shift=DOWN * 0.2),
                      run_time=0.5)
        self._tag = new

    # ------------------------------------------------------------------ 0
    def title(self):
        t = Text("The two-element interferometer", color=BLUE, font_size=52)
        sub = Text("How two radio dishes act together as one telescope",
                   font_size=28, color=GREY_A).next_to(t, DOWN, buff=0.35)
        self.play(Write(t), run_time=1.5)
        self.play(FadeIn(sub, shift=UP * 0.2), run_time=0.8)
        self.wait(1.8)
        self.play(FadeOut(t), FadeOut(sub), run_time=0.6)

    # ------------------------------------------------------------------ 1
    def setup_antennas(self):
        th = self.th
        ground = Line([-7.2, GROUND_Y, 0], [7.2, GROUND_Y, 0], color=GREY_B)
        hatch = VGroup(*[Line([x, GROUND_Y, 0], [x - 0.2, GROUND_Y - 0.2, 0],
                              color=GREY_D, stroke_width=1.5)
                         for x in np.arange(-7.0, 7.3, 0.35)])
        posts = VGroup(Line([A1[0], GROUND_Y, 0], A1, color=GREY_A, stroke_width=4),
                       Line([A2[0], GROUND_Y, 0], A2, color=GREY_A, stroke_width=4))
        dishes = always_redraw(lambda: VGroup(dish_at(A1, th.get_value()),
                                              dish_at(A2, th.get_value())))
        lab1 = MathTex("1", font_size=30, color=GREY_A).next_to(posts[0], LEFT, buff=0.12)
        lab2 = MathTex("2", font_size=30, color=GREY_A).next_to(posts[1], RIGHT, buff=0.12)
        self.tag("Two antennas, one source")
        self.play(Create(ground), FadeIn(hatch), Create(posts), FadeIn(dishes),
                  FadeIn(lab1), FadeIn(lab2), run_time=1.5)

        def stream():
            thv = th.get_value()
            s, n = unit(thv), unit(thv + PI / 2)
            off = (1.3 * self.clock.get_value()) % LAM
            g = VGroup()
            for k in range(-4, 10):
                d = k * LAM - off
                C = A2 + d * s
                lo, hi = -9.0, 9.0
                if abs(n[1]) > 1e-6:                     # keep above ground
                    lim = (GROUND_Y + 0.02 - C[1]) / n[1]
                    if n[1] > 0:
                        lo = max(lo, lim)
                    else:
                        hi = min(hi, lim)
                if hi <= lo:
                    continue
                op = float(np.clip((10.5 - d) / 3.0, 0, 1))
                g.add(Line(C + lo * n, C + hi * n, color=YELLOW, stroke_width=2.5,
                           stroke_opacity=0.75 * op))
            return g

        waves = always_redraw(stream)
        wlab = Text("Plane wavefronts from a distant radio source", font_size=26,
                    color=YELLOW).move_to(DOWN * 2.1)
        self.add(waves)
        self.bring_to_front(dishes)
        self.play(FadeIn(waves), FadeIn(wlab), run_time=1.0)
        self.wait(3.0)

        b_arrow = Arrow(A1, A2, buff=0, color=BLUE, stroke_width=4,
                        max_tip_length_to_length_ratio=0.05)
        b_lab = MathTex(r"\vec b", color=BLUE).next_to(b_arrow, UP, buff=0.08).shift(LEFT * 0.6)
        s_arrow = always_redraw(lambda: Arrow(A1, A1 + 1.7 * unit(th.get_value()), buff=0,
                                              color=GREEN, stroke_width=5,
                                              max_tip_length_to_length_ratio=0.15))
        s_lab = MathTex(r"\hat s_0", color=GREEN)
        s_lab.add_updater(lambda m: m.move_to(A1 + 2.0 * unit(th.get_value())
                                              - unit(th.get_value() + PI / 2) * 0.35))
        bl_txt = Text("baseline", font_size=22, color=BLUE).next_to(b_arrow, DOWN, buff=0.1)
        s_txt = Text("direction to source", font_size=22, color=GREEN)\
            .next_to(wlab, DOWN, buff=0.2)
        self.play(GrowArrow(b_arrow), Write(b_lab), FadeIn(bl_txt), run_time=1.0)
        self.play(Create(s_arrow), Write(s_lab), FadeIn(s_txt), run_time=1.0)
        self.wait(2.0)
        self.play(FadeOut(bl_txt), FadeOut(s_txt), run_time=0.4)

        self.ground_grp = VGroup(ground, hatch, posts, lab1, lab2)
        self.dishes, self.waves, self.wlab = dishes, waves, wlab
        self.b_arrow, self.b_lab, self.s_arrow, self.s_lab = b_arrow, b_lab, s_arrow, s_lab

    # ------------------------------------------------------------------ 2
    def geometric_delay(self):
        th = self.th
        self.tag("The geometric delay")

        def geom():
            thv = th.get_value()
            s = unit(thv)
            c = np.cos(thv)
            lag, lead = (A1, A2) if c >= 0 else (A2, A1)
            F = lag + abs(B_LEN * c) * s
            n = unit(thv + PI / 2)
            d = F - lead
            d = d / (np.linalg.norm(d) + 1e-9) if np.linalg.norm(d) > 1e-3 else n
            wf = DashedLine(lead - d * 0.8, F + d * 0.8, color=YELLOW, stroke_width=3,
                            dash_length=0.12)
            seg = Line(lag, F, color=ORANGE, stroke_width=7)
            g = VGroup(wf, seg)
            if abs(c) > 0.12:
                sq = 0.18
                u1 = (lag - F) / np.linalg.norm(lag - F)
                u2 = (lead - F) / np.linalg.norm(lead - F)
                g.add(polyline([F + u1 * sq, F + (u1 + u2) * sq, F + u2 * sq], color=WHITE,
                               width=2))
            arc = Arc(radius=0.65, start_angle=0, angle=thv, arc_center=A1, color=YELLOW,
                      stroke_width=3)
            g.add(arc)
            return g

        geo = always_redraw(geom)
        th_lab = MathTex(r"\theta", color=YELLOW, font_size=34)
        th_lab.add_updater(lambda m: m.move_to(A1 + 0.95 * unit(th.get_value() / 2)))
        ct_lab = MathTex(r"c\,\tau_g = b\cos\theta", color=ORANGE, font_size=32)

        def place_ct(m):
            thv = th.get_value()
            c = np.cos(thv)
            lag = A1 if c >= 0 else A2
            mid = lag + 0.5 * abs(B_LEN * c) * unit(thv)
            side = 1 if c >= 0 else -1
            m.move_to(mid + unit(thv + PI / 2) * 0.95 * side)
            m.set_opacity(float(np.clip((abs(c) - 0.1) * 5, 0, 1)))
        ct_lab.add_updater(place_ct)

        expl = Text("The wavefront reaches dish 2 first; it must travel an extra",
                    font_size=24).move_to(DOWN * 2.0)
        expl2 = Text("b cos θ to reach dish 1.", font_size=24).next_to(expl, DOWN, buff=0.12)
        self.waves.clear_updaters()
        self.play(FadeOut(self.waves), FadeOut(self.wlab), run_time=0.6)
        self.add(geo)
        self.bring_to_front(self.dishes, self.s_arrow)
        self.play(FadeIn(geo), Write(th_lab), run_time=1.2)
        self.play(Write(ct_lab), FadeIn(expl), FadeIn(expl2), run_time=1.5)
        self.wait(1.5)

        tau_eq = MathTex(r"\tau_g = \frac{\vec b\cdot\hat s_0}{c} = \frac{b\cos\theta}{c}",
                         font_size=40).to_corner(UL, buff=0.35)
        self.play(Write(tau_eq), run_time=1.5)
        self.wait(2.5)
        self.play(FadeOut(expl), FadeOut(expl2), run_time=0.4)
        self.geo, self.th_lab, self.ct_lab, self.tau_eq = geo, th_lab, ct_lab, tau_eq

    # ------------------------------------------------------------------ 3
    def correlator(self):
        th, clk = self.th, self.clock
        self.tag("The correlator")
        box = RoundedRectangle(width=2.6, height=0.9, corner_radius=0.12, color=WHITE)\
            .move_to([1.5, -2.1, 0])
        box_txt = MathTex(r"\langle V_1 V_2\rangle", font_size=34).move_to(box)
        box_lab = Text("Correlator", font_size=22, color=GREY_A).next_to(box, UP, buff=0.12)\
            .shift(RIGHT * 2.0)
        y_turn = -1.15
        w1 = polyline([[A1[0], GROUND_Y, 0], [A1[0], y_turn, 0], [1.0, y_turn, 0],
                       box.get_top() + LEFT * 0.5], color=RED, width=3)
        w2 = polyline([[A2[0], GROUND_Y, 0], [A2[0], y_turn, 0], [2.0, y_turn, 0],
                       box.get_top() + RIGHT * 0.5], color=RED, width=3)

        F_V, TW = 0.55, 2.6 / 0.55   # signal frequency (Hz), window length (s)
        xs = np.linspace(0, 1, 200)

        def phase():
            return TAU * B_LAM * np.cos(th.get_value())

        def trace(cx, cy, w, h, kind, color):
            def f():
                a = TAU * F_V * (clk.get_value() + xs * TW)
                if kind == 1:
                    y = np.cos(a - phase())
                elif kind == 2:
                    y = np.cos(a)
                else:
                    y = np.cos(a) * np.cos(a - phase())
                pts = np.stack([cx - w / 2 + xs * w, cy + y * h / 2, 0 * xs], 1)
                return polyline(pts, color=color, width=2.5)
            return always_redraw(f)

        t1 = trace(-4.6, -2.85, 3.6, 0.8, 1, RED_B)
        t2 = trace(5.0, -2.85, 3.4, 0.8, 2, RED_B)
        tp = trace(1.5, -3.5, 4.4, 0.8, 3, ORANGE)
        l1 = MathTex("V_1", font_size=30).move_to([-4.6, -2.2, 0])
        l2 = MathTex("V_2", font_size=30).move_to([5.0, -2.2, 0])
        lp = MathTex(r"V_1 V_2", font_size=28, color=ORANGE).move_to([-1.4, -3.5, 0])
        mean = always_redraw(lambda: DashedLine(
            [1.5 - 2.2, -3.5 + 0.4 * 0.5 * np.cos(phase()), 0],
            [1.5 + 2.2, -3.5 + 0.4 * 0.5 * np.cos(phase()), 0],
            color=GREEN, stroke_width=3))
        mlab = Text("time average", font_size=20, color=GREEN).move_to([5.1, -3.4, 0])

        self.play(Create(w1), Create(w2), Create(box), Write(box_txt), FadeIn(box_lab),
                  run_time=1.2)
        self.add(t1, t2)
        self.play(FadeIn(t1), FadeIn(t2), FadeIn(l1), FadeIn(l2), run_time=0.8)

        sc = 0.64
        eqs = [
            MathTex(r"V_1 = V\cos\omega(t-\tau_g),\quad V_2 = V\cos\omega t"),
            MathTex(r"V_1V_2 = \frac{V^2}{2}\left[\cos\omega\tau_g"
                    r" + \cos(2\omega t-\omega\tau_g)\right]"),
            MathTex(r"\langle V_1V_2\rangle = \frac{V^2}{2}\cos\omega\tau_g"),
            MathTex(r"\langle V_1V_2\rangle = \frac{V^2}{2}"
                    r"\cos\!\left(2\pi\,\frac{b\cos\theta}{\lambda}\right)"),
        ]
        for e in eqs:
            e.scale(sc).next_to(self.tau_eq, DOWN, buff=0.25, aligned_edge=LEFT)
        self.play(Write(eqs[0]), run_time=1.5)
        self.wait(1.8)
        self.add(tp)
        self.play(ReplacementTransform(eqs[0], eqs[1]), FadeIn(tp), FadeIn(lp), run_time=1.5)
        self.wait(1.8)
        note = Text("(fast 2ωt term → 0)", font_size=18, color=GREEN)\
            .move_to([5.1, -3.72, 0])
        self.add(mean)
        self.play(ReplacementTransform(eqs[1], eqs[2]), Create(mean), FadeIn(mlab),
                  FadeIn(note), run_time=1.5)
        self.wait(2.2)
        self.play(ReplacementTransform(eqs[2], eqs[3]), FadeOut(note), run_time=1.5)
        self.wait(1.8)

        self.corr_static = VGroup(box, box_txt, box_lab, w1, w2)
        self.traces = [t1, t2, tp, mean]
        self.trace_labels = VGroup(l1, l2, lp, mlab)
        self.corr_eq = eqs[3]

    # ------------------------------------------------------------------ 4
    def fringes_in_time(self):
        th = self.th
        self.tag("Fringes")
        for t in self.traces:
            t.clear_updaters()
        self.play(*[FadeOut(t) for t in self.traces], FadeOut(self.trace_labels),
                  run_time=0.6)

        TH_A, TH_B = THETA0, PI - THETA0
        ax = Axes(x_range=[0, 1, 0.5], y_range=[-1.2, 1.2, 1], x_length=10.8, y_length=1.5,
                  tips=False, axis_config={"stroke_color": GREY_B, "include_ticks": False})
        ax.move_to([0.5, -2.95, 0])
        x0, x1 = ax.c2p(0, 0)[0], ax.c2p(1, 0)[0]
        y0 = ax.c2p(0, 0)[1]

        def xmap(thv):     # theta decreasing to the right, like the sky seen here
            return x0 + (TH_B - thv) / (TH_B - TH_A) * (x1 - x0)

        def trace():
            thv = th.get_value()
            ths = np.linspace(TH_A, max(thv, TH_A + 1e-4), 400)
            y = np.cos(TAU * B_LAM * np.cos(ths))
            pts = np.stack([xmap(ths), y0 + y * 0.6, 0 * ths], 1)
            return polyline(pts, color=YELLOW, width=3)

        tr = always_redraw(trace)
        dot = always_redraw(lambda: Dot([xmap(th.get_value()),
                                         y0 + 0.6 * np.cos(TAU * B_LAM * np.cos(th.get_value())),
                                         0], color=WHITE, radius=0.07))
        ylab = Text("Correlator\noutput", font_size=20).next_to(ax, LEFT, buff=0.15)
        msg = Text("As the Earth turns, θ changes → the output oscillates: fringes",
                   font_size=24, color=YELLOW).move_to([0, -1.45, 0])
        self.play(Create(ax), FadeIn(ylab), FadeOut(self.corr_static), run_time=0.8)
        self.add(tr, dot)
        self.play(FadeIn(msg), run_time=0.6)
        self.play(th.animate.set_value(TH_B), run_time=10.0, rate_func=linear)
        tr.clear_updaters()
        dot.clear_updaters()
        self.wait(0.8)

        # keep the fringe trace, clear the rest
        keep = tr
        for m in (self.dishes, self.s_arrow, self.geo):
            m.clear_updaters()
        self.s_lab.clear_updaters()
        self.th_lab.clear_updaters()
        self.ct_lab.clear_updaters()
        others = [self.ground_grp, self.dishes, self.b_arrow, self.b_lab, self.s_arrow,
                  self.s_lab, self.geo, self.th_lab, self.ct_lab, self.tau_eq, self.corr_eq,
                  ax, ylab, msg, dot]
        self.play(*[FadeOut(m) for m in others], run_time=0.8)
        self.fringe_trace = keep
        self.TH_A, self.TH_B = TH_A, TH_B

    # ------------------------------------------------------------------ 5
    def panel(self, *mobs, top=2.7, width=3.8):
        g = VGroup(*mobs).arrange(DOWN, aligned_edge=LEFT, buff=0.28)
        if g.width > width:
            g.scale_to_fit_width(width)
        g.to_edge(LEFT, buff=0.55)
        g.align_to(np.array([0, top, 0]), UP)
        return g

    def sky_pattern(self):
        self.tag("Fringes on the sky")
        ground = Line([-7.2, SKY_C[1], 0], [7.2, SKY_C[1], 0], color=GREY_B)
        dome = DashedVMobject(Arc(radius=SKY_R, start_angle=0, angle=PI, arc_center=SKY_C,
                                  color=GREY_C), num_dashes=60)
        sky = Text("Sky", font_size=24, color=GREY_B)\
            .move_to(SKY_C + unit(0.27 * PI) * (SKY_R + 1.0))
        icons = VGroup(array_icon(-0.6), array_icon(0.6))
        self.play(Create(ground), Create(dome), FadeIn(sky), FadeIn(icons), run_time=1.2)

        f4 = fringe(B_LAM)
        seg = dome_curve(f4, self.TH_A, self.TH_B, 400, color=YELLOW, width=3)
        seg.reverse_points()
        self.play(Transform(self.fringe_trace, seg), run_time=1.8)
        left = dome_curve(f4, self.TH_B, PI, 300, color=YELLOW, width=3)
        right = dome_curve(f4, 0, self.TH_A, 300, color=YELLOW, width=3).reverse_points()
        self.play(Create(left), Create(right), run_time=1.2)
        full4 = dome_curve(f4, color=YELLOW, width=3)
        self.remove(self.fringe_trace, left, right)
        self.add(full4)

        p_b = MathTex(r"b = 4\lambda", color=YELLOW, font_size=46)
        p_r1 = MathTex(r"\text{response} \propto", font_size=36)
        p_r2 = MathTex(r"\cos\!\left(2\pi\,\frac{b\cos\theta}{\lambda}\right)", font_size=36)
        pan = self.panel(p_b, p_r1, p_r2)
        self.play(FadeIn(pan, shift=RIGHT * 0.2), run_time=1.0)
        self.wait(2.2)

        full12 = dome_curve(fringe(12), color=RED, width=3)
        p_b2 = MathTex(r"b = 12\lambda", color=RED, font_size=46).move_to(p_b, aligned_edge=LEFT)
        icons2 = VGroup(array_icon(-1.8), array_icon(1.8))
        self.play(Transform(full4, full12), ReplacementTransform(p_b, p_b2),
                  Transform(icons, icons2), run_time=2.0)
        arr = sky_arrow(PI / 2, np.arccos(1 / 12), SKY_R + SKY_A + 0.25)
        arr_lab = MathTex(r"\Delta\theta", font_size=30).next_to(arr, UP, buff=0.08)
        res = VGroup(Text("Longer baseline", font_size=26),
                     Text("→ finer fringes", font_size=26),
                     Text("→ sharper resolution", font_size=26),
                     MathTex(r"\Delta\theta \approx \lambda / b", font_size=42))\
            .arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        res[3].shift(DOWN * 0.15)
        res.next_to(pan, DOWN, buff=0.6, aligned_edge=LEFT)
        self.play(GrowFromCenter(arr), FadeIn(arr_lab), FadeIn(res, shift=RIGHT * 0.2),
                  run_time=1.2)
        self.wait(3.0)
        self.play(FadeOut(arr), FadeOut(arr_lab), FadeOut(res), FadeOut(pan[1:]),
                  FadeOut(p_b2), FadeOut(sky), run_time=0.6)
        self.sky_static = VGroup(ground, dome)
        self.icons, self.fr12 = icons, full4

    # ------------------------------------------------------------------ 6
    def primary_beam(self):
        self.tag("The primary beam")
        pc = ValueTracker(PI / 2)
        env = always_redraw(lambda: dome_curve(
            envelope(pc.get_value()), max(0, pc.get_value() - 3 * PB_SIG),
            min(PI, pc.get_value() + 3 * PB_SIG), 300, color=WHITE, width=4))
        pan = self.panel(Text("Each dish only sees", font_size=26),
                         Text("a patch of sky:", font_size=26),
                         Text("its primary beam", font_size=26, weight=BOLD))
        self.play(Create(env), FadeIn(pan, shift=RIGHT * 0.2), run_time=1.5)

        def modulated():
            p = pc.get_value()
            e, f = envelope(p), fringe(12)
            return dome_curve(lambda t: e(t) * f(t), color=RED, width=3)

        target = modulated()
        self.play(Transform(self.fr12, target), run_time=1.8)
        mod = always_redraw(modulated)
        self.remove(self.fr12)
        self.add(mod)
        eq = VGroup(MathTex(r"\text{response} =", font_size=36),
                    MathTex(r"A(\hat s)\ \times", font_size=36),
                    MathTex(r"\cos\!\left(2\pi\,\vec b\cdot\hat s/\lambda\right)", font_size=36),
                    Text("primary beam × fringes", font_size=22, color=GREY_A))\
            .arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        eq.next_to(pan, DOWN, buff=0.55, aligned_edge=LEFT)
        self.play(Write(eq), run_time=1.5)
        self.play(pc.animate.set_value(PI / 2 + 0.55), run_time=1.8, rate_func=smooth)
        self.play(pc.animate.set_value(PI / 2), run_time=1.8, rate_func=smooth)
        mod.clear_updaters()
        env.clear_updaters()
        hw = 1.1774 * PB_SIG
        arr = sky_arrow(PI / 2 + hw, PI / 2 - hw, SKY_R - 0.45)
        arr_lab = MathTex(r"\theta_\mathrm{PB}", font_size=30).next_to(arr, DOWN, buff=0.1)
        pb = MathTex(r"\theta_\mathrm{PB} \approx \lambda / D", font_size=42)\
            .next_to(eq, DOWN, buff=0.55, aligned_edge=LEFT)
        self.play(GrowFromCenter(arr), FadeIn(arr_lab), Write(pb), run_time=1.0)
        self.wait(2.5)
        self.play(FadeOut(pan), FadeOut(eq), FadeOut(pb), FadeOut(arr), FadeOut(arr_lab),
                  run_time=0.5)
        self.env, self.mod = env, mod

    # ------------------------------------------------------------------ 7
    def more_antennas(self):
        self.tag("More antennas")
        pos_all = [0, 12, 8, 2]                  # in wavelengths (a Golomb ruler)
        cols = {2: PURPLE, 4: BLUE, 6: TEAL, 8: GREEN, 10: GOLD, 12: RED}
        env = envelope(PI / 2)

        def icon_x(p):
            return -1.8 + 3.6 * p / 12

        icons = VGroup(*[array_icon(icon_x(p)) for p in pos_all[:2]])
        self.play(Transform(self.icons, icons), run_time=0.6)
        self.remove(self.icons)
        self.add(icons)
        pan = self.panel(MathTex(r"N \text{ antennas}", font_size=38),
                         MathTex(r"\Rightarrow\ \tfrac{N(N-1)}{2}\text{ baselines}",
                                 font_size=38))
        self.play(FadeIn(pan, shift=RIGHT * 0.2), run_time=1.0)

        synth = self.mod
        info = None
        for N in (3, 4):
            p = pos_all[N - 1]
            new_icon = array_icon(icon_x(p), color=YELLOW)
            pos = pos_all[:N]
            bls = sorted(abs(a - b) for i, a in enumerate(pos) for b in pos[i + 1:])
            vals = [rf"{b}\lambda" for b in bls]
            rows = [r",\ ".join(vals[i:i + 3]) for i in range(0, len(vals), 3)]
            txt = VGroup(MathTex(rf"N = {N}:", color=YELLOW, font_size=36),
                         *[MathTex(row, font_size=36) for row in rows])\
                .arrange(DOWN, aligned_edge=LEFT, buff=0.15)\
                .next_to(pan, DOWN, buff=0.55, aligned_edge=LEFT)
            self.play(FadeIn(new_icon, scale=1.5),
                      FadeIn(txt) if info is None else ReplacementTransform(info, txt),
                      run_time=0.8)
            icons.add(new_icon)
            info = txt
            faint = VGroup(*[dome_curve(lambda t, b=b: env(t) * fringe(b)(t), color=cols[b],
                                        width=2, opacity=0.45) for b in bls])
            self.play(FadeOut(synth), LaggedStart(*[Create(f) for f in faint], lag_ratio=0.15),
                      run_time=2.0)

            def sfn(t, bls=bls):
                return env(t) * np.mean([np.cos(TAU * b * np.cos(t)) for b in bls], axis=0)

            new_synth = dome_curve(sfn, color=WHITE, width=4.5)
            self.play(ReplacementTransform(faint, new_synth), run_time=1.8)
            synth = new_synth
            self.wait(2.0)
            new_icon[1].set_color(WHITE)

        w = 0.5 / 12
        arr = sky_arrow(PI / 2 + w, PI / 2 - w, SKY_R + SKY_A + 0.25)
        arr_lab = MathTex(r"\lambda / b_\mathrm{max}", font_size=28).next_to(arr, UP, buff=0.08)
        fin = VGroup(Text("Synthesized beam", font_size=26, weight=BOLD),
                     MathTex(r"\approx \lambda / b_\mathrm{max}", font_size=40),
                     Text("More baselines →", font_size=24, color=GREY_A),
                     Text("lower sidelobes", font_size=24, color=GREY_A))\
            .arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        self.play(FadeOut(pan), info.animate.align_to(pan, UP), run_time=0.6)
        fin.next_to(info, DOWN, buff=0.55, aligned_edge=LEFT)
        self.play(GrowFromCenter(arr), FadeIn(arr_lab), FadeIn(fin, shift=RIGHT * 0.2),
                  run_time=1.2)
        self.wait(3.5)
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.clock], run_time=0.8)
        self._tag = None

    # ------------------------------------------------------------------ 8
    def summary(self):
        head = Text("Key ideas", font_size=40, color=BLUE).to_edge(UP, buff=0.5)
        items = VGroup(
            MathTex(r"\text{Geometric delay:}\quad \tau_g = \vec b\cdot\hat s_0 / c"),
            MathTex(r"\text{Correlator output:}\quad \langle V_1V_2\rangle\propto"
                    r"\cos\!\left(2\pi\,\vec b\cdot\hat s_0/\lambda\right)"),
            MathTex(r"\text{Resolution:}\quad \Delta\theta\approx\lambda/b"),
            MathTex(r"\text{Field of view:}\quad \theta_\mathrm{PB}\approx\lambda/D"),
            MathTex(r"N\text{ antennas}\Rightarrow N(N-1)/2\text{ baselines}"
                    r"\Rightarrow\text{synthesized beam}"),
        ).scale(0.8).arrange(DOWN, aligned_edge=LEFT, buff=0.32).next_to(head, DOWN, buff=0.5)
        self.play(FadeIn(head), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(i, shift=RIGHT * 0.3) for i in items], lag_ratio=0.3),
                  run_time=3.0)
        self.wait(4.0)
        self.play(FadeOut(head), FadeOut(items), run_time=0.6)

    # ------------------------------------------------------------------ 9
    def caption(self, *lines, color=WHITE):
        g = VGroup(*[l if isinstance(l, Mobject) else Text(l, font_size=26, color=color)
                     for l in lines]).arrange(DOWN, buff=0.14)
        g.move_to([0, -3.15, 0])
        old = getattr(self, "_cap", None)
        self._cap = g
        if old is None:
            return [FadeIn(g, shift=UP * 0.15)]
        return [Succession(FadeOut(old, shift=UP * 0.15), FadeIn(g, shift=UP * 0.15))]

    def array_example(self):
        self._cap = None
        PS = 3.7
        CL, CM, CR = np.array([-4.65, 0.0, 0]), np.array([0.0, 0.0, 0]), np.array([4.65, 0.0, 0])
        self.tag("Example: a 12-antenna array")

        def frame(c, title):
            f = Square(PS, color=GREY_B, stroke_width=2).move_to(c)
            t = Text(title, font_size=26, color=BLUE_B, line_spacing=0.8)\
                .next_to(f, UP, buff=0.15)
            return VGroup(f, t)

        # ---- array layout
        ASC = 600.0
        def apt(e, n):
            return CL + np.array([e / ASC * PS / 2, n / ASC * PS / 2, 0])

        f_arr = frame(CL, "Array layout")
        P0 = CL + LEFT * 1.65 + UP * 1.1
        ne = VGroup(Arrow(P0, P0 + RIGHT * 0.45, buff=0, stroke_width=3,
                          max_tip_length_to_length_ratio=0.3, color=GREY_B),
                    Arrow(P0, P0 + UP * 0.45, buff=0, stroke_width=3,
                          max_tip_length_to_length_ratio=0.3, color=GREY_B))
        ne.add(Text("E", font_size=18, color=GREY_B).next_to(ne[0], RIGHT, buff=0.05),
               Text("N", font_size=18, color=GREY_B).next_to(ne[1], UP, buff=0.05))
        bar = VGroup(Line(apt(250, -540), apt(450, -540), color=GREY_B, stroke_width=3),
                     Text("200 m", font_size=16, color=GREY_B))
        bar[1].next_to(bar[0], UP, buff=0.05)
        ants = VGroup(*[VGroup(Dot(apt(*a), radius=0.075, color=WHITE),
                               Circle(radius=0.12, color=WHITE, stroke_width=1.5).move_to(apt(*a)))
                        for a in ANT])
        bls = VGroup(*[Line(apt(*ANT[i]), apt(*ANT[j]), stroke_width=1.2, color=BLUE_C,
                            stroke_opacity=0.45) for i, j in PAIRS])
        self.play(Create(f_arr[0]), FadeIn(f_arr[1]), FadeIn(ne), FadeIn(bar), run_time=0.8)
        self.play(LaggedStart(*[GrowFromCenter(a) for a in ants], lag_ratio=0.08),
                  *self.caption("12 antennas in a “Y” — like a mini VLA"), run_time=1.6)
        self.wait(3.0)
        self.add(bls)
        self.bring_to_front(ants)
        self.play(LaggedStart(*[Create(b) for b in bls], lag_ratio=0.03),
                  *self.caption(MathTex(r"\text{every pair is a baseline:}\quad "
                                        r"\frac{12\times 11}{2} = 66\ \text{baselines}",
                                        font_size=34)), run_time=2.6)
        self.wait(3.5)

        # ---- uv plane, snapshot
        def uvp(u, v):
            return CM + np.array([u / UVMAX * PS / 2, v / UVMAX * PS / 2, 0])

        f_uv = frame(CM, "uv-plane (snapshot)")
        uv_ax = VGroup(Line(CM + LEFT * PS / 2, CM + RIGHT * PS / 2, color=GREY_D, stroke_width=1.5),
                       Line(CM + DOWN * PS / 2, CM + UP * PS / 2, color=GREY_D, stroke_width=1.5))
        uv_lab = VGroup(MathTex("u", font_size=26, color=GREY_B)
                        .move_to(CM + RIGHT * (PS / 2 - 0.2) + UP * 0.2),
                        MathTex("v", font_size=26, color=GREY_B)
                        .move_to(CM + UP * (PS / 2 - 0.2) + RIGHT * 0.2))
        self.play(Create(f_uv[0]), FadeIn(f_uv[1]), FadeIn(uv_ax), FadeIn(uv_lab),
                  *self.caption(MathTex(r"\text{each baseline } \vec b \text{ samples one point: }"
                                        r"(u,v) = \vec b/\lambda \ \text{ and its mirror } (-u,-v)",
                                        font_size=32)), run_time=1.0)
        k_ex = int(np.argmax(np.hypot(BL[:, 0], BL[:, 1]) * (BL[:, 0] > 0)))
        i, j = PAIRS[k_ex]
        hl = Line(apt(*ANT[i]), apt(*ANT[j]), color=YELLOW, stroke_width=4)
        ex = Arrow(uvp(0, 0), uvp(UU[k_ex, H0], VV[k_ex, H0]), buff=0, color=YELLOW,
                   stroke_width=4, max_tip_length_to_length_ratio=0.08)
        exm = Arrow(uvp(0, 0), uvp(-UU[k_ex, H0], -VV[k_ex, H0]), buff=0, color=ORANGE,
                    stroke_width=4, max_tip_length_to_length_ratio=0.08)
        self.play(Create(hl), run_time=0.5)
        self.play(TransformFromCopy(hl, ex), run_time=1.2)
        self.play(TransformFromCopy(ex, exm), run_time=0.7)
        dots = VGroup(*[VGroup(Dot(uvp(UU[k, H0], VV[k, H0]), radius=0.035, color=YELLOW),
                               Dot(uvp(-UU[k, H0], -VV[k, H0]), radius=0.035, color=ORANGE))
                        for k in range(len(BL))])
        self.play(FadeOut(ex), FadeOut(exm), FadeOut(hl),
                  LaggedStart(*[FadeIn(d, scale=2) for d in dots], lag_ratio=0.03), run_time=2.2)
        self.wait(1.5)
        vis = MathTex(r"V(u,v)=\iint I(l,m)\,e^{-2\pi i(ul+vm)}\,dl\,dm", font_size=36)
        self.play(*self.caption(Text("each point measures one Fourier component of the sky",
                                     font_size=26), vis), run_time=1.0)
        self.wait(5.5)

        # ---- PSF of the snapshot
        f_psf = frame(CR, "Point Spread Function\n(PSF, “dirty beam”)")
        PV0, PV1 = -0.15, 0.75
        psf0 = make_image(crop(psf_of(sampling(0))), PV0, PV1, PS, CR)
        self.play(Create(f_psf[0]), FadeIn(f_psf[1]), FadeIn(psf0),
                  *self.caption(MathTex(r"\text{Point Spread Function (PSF)} = \mathcal{F}^{-1}\{\text{uv sampling}\}",
                                        font_size=38),
                                Text("sparse sampling → strong sidelobes", font_size=24,
                                     color=GREY_A)), run_time=1.5)
        self.bring_to_front(f_psf[0])
        self.wait(6.5)

        # ---- Earth-rotation synthesis
        hi = ValueTracker(0)

        def tracks():
            n = int(hi.get_value())
            if n < 1:
                return VGroup()
            sl = slice(H0 - n, H0 + n + 1)
            g = VGroup()
            for k in range(len(BL)):
                p = np.stack([CM[0] + UU[k, sl] / UVMAX * PS / 2,
                              CM[1] + VV[k, sl] / UVMAX * PS / 2, 0 * UU[k, sl]], 1)
                g.add(polyline(p, color=YELLOW, width=1.6),
                      polyline(2 * CM - p, color=ORANGE, width=1.6))
            return g

        trk = always_redraw(tracks)
        psf_m = always_redraw(lambda: make_image(crop(psf_of(sampling(int(hi.get_value())))),
                                                 PV0, PV1, PS, CR))
        hlab = MathTex(r"\text{hour angle} = \pm", font_size=30)
        hnum = DecimalNumber(0, num_decimal_places=1, font_size=30)
        hu = MathTex(r"\,\mathrm{h}", font_size=30)
        hgrp = VGroup(hlab, hnum, hu).arrange(RIGHT, buff=0.08).next_to(f_uv[0], DOWN, buff=0.15)
        nstep = (len(H_GRID) - 1) // 8                      # samples per hour
        hnum.add_updater(lambda d: d.set_value(hi.get_value() / nstep))
        hu.add_updater(lambda m: m.next_to(hnum, RIGHT, buff=0.08))
        new_t = Text("uv-plane (Earth rotation)", font_size=26, color=BLUE_B).move_to(f_uv[1])
        self.remove(psf0)
        self.add(trk, psf_m)
        self.bring_to_front(f_psf[0], f_uv[0])
        self.play(FadeOut(dots), Transform(f_uv[1], new_t), FadeIn(hgrp),
                  *self.caption("As the Earth rotates, each baseline sweeps an arc in the uv-plane",
                                Text("(Earth-rotation synthesis)", font_size=24, color=GREY_A)),
                  run_time=1.0)
        self.play(hi.animate.set_value(H0), run_time=12.0, rate_func=linear)
        for m in (trk, psf_m, hnum, hu):
            m.clear_updaters()
        self.play(*self.caption("Fuller uv coverage → weaker sidelobes, cleaner PSF",
                                color=GREEN), run_time=0.8)
        self.wait(5.0)

        # ---- the two scales
        r_all = np.hypot(UU, VV)
        rmax, rmin = r_all.max(), r_all[:, H0].min()
        c_out = DashedVMobject(Circle(radius=rmax / UVMAX * PS / 2, color=GREEN, stroke_width=3)
                               .move_to(CM), num_dashes=40)
        c_in = Circle(radius=rmin / UVMAX * PS / 2, color=PURPLE_A, stroke_width=3).move_to(CM)
        l1 = MathTex(r"\text{outer edge } b_\mathrm{max}/\lambda\ \Rightarrow\ "
                     r"\text{resolution }\theta\approx\lambda/b_\mathrm{max}",
                     font_size=32, color=GREEN)
        l2 = MathTex(r"\text{central hole } b_\mathrm{min}/\lambda\ \Rightarrow\ "
                     r"\text{largest scale}\approx\lambda/b_\mathrm{min}",
                     font_size=32, color=PURPLE_A)
        self.play(Create(c_out), Create(c_in), *self.caption(l1, l2), run_time=1.5)
        self.wait(7.0)

        # ---- imaging: sky * PSF = dirty image
        S_full = sampling(H0)
        psf_full = crop(psf_of(S_full))
        clean_beam = _gauss_img(0, 0, 2.1, 1.0)
        sky_beam = crop(np.real(np.fft.fftshift(np.fft.ifft2(
            np.fft.fft2(np.fft.ifftshift(SKY_TOTAL)) * np.fft.fft2(np.fft.ifftshift(clean_beam))))))
        dirty_full = noisy_dirty(SKY_TOTAL, S_full)
        dirty = crop(dirty_full)
        model, resid = hogbom_clean(dirty_full, psf_of(S_full))
        restored = crop(np.real(np.fft.fftshift(np.fft.ifft2(
            np.fft.fft2(np.fft.ifftshift(model)) * np.fft.fft2(np.fft.ifftshift(clean_beam)))))
            + resid)
        IV0, IV1 = -0.25, 1.0

        self.play(*[FadeOut(m) for m in [f_arr, ne, bar, ants, bls, trk, c_out, c_in, uv_ax,
                                         uv_lab, f_uv, hgrp]], run_time=0.8)
        psf_grp = Group(psf_m, f_psf)
        self.play(psf_grp.animate.move_to(CM + UP * 0.15), run_time=1.0)
        f_sky = frame(CL, "True sky")
        f_dirty = frame(CR, "Dirty image")
        sky_img = make_image(sky_beam, IV0, IV1, PS, CL)
        dirty_img = make_image(dirty, IV0, IV1, PS, CR)
        conv = MathTex(r"\circledast", font_size=56).move_to((CL + CM) / 2)
        eqs = MathTex("=", font_size=56).move_to((CM + CR) / 2)
        self.play(FadeIn(sky_img), Create(f_sky[0]), FadeIn(f_sky[1]), run_time=1.0)
        self.play(FadeIn(conv), FadeIn(eqs), FadeIn(dirty_img), Create(f_dirty[0]),
                  FadeIn(f_dirty[1]),
                  *self.caption("The array measures the sky convolved with its PSF",
                                MathTex(r"I_\mathrm{dirty} = I_\mathrm{sky}\circledast\mathrm{PSF}",
                                        font_size=36)), run_time=1.5)
        self.bring_to_front(f_sky[0], f_dirty[0])
        self.wait(5.0)
        self.play(*self.caption("Sidelobes spread flux around, and the missing short spacings",
                                Text("leave a negative “bowl” around extended emission",
                                     font_size=26)), run_time=0.8)
        self.wait(5.5)
        rest_img = make_image(restored, IV0, IV1, PS, CR)
        rest_t = Text("Deconvolved (CLEAN)", font_size=26, color=GREEN).move_to(f_dirty[1])
        self.play(FadeTransform(dirty_img, rest_img), FadeTransform(f_dirty[1], rest_t),
                  *self.caption("Deconvolution (e.g. CLEAN) removes the PSF sidelobes",
                                Text("restored image = CLEAN model ⊛ clean beam + residual noise",
                                     font_size=24, color=GREY_A)), run_time=1.5)
        self.bring_to_front(f_dirty[0])
        self.wait(7.5)
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.clock], run_time=0.8)
        self._tag, self._cap = None, None

    # ------------------------------------------------------------------ 10
    def references(self):
        ref_t = Text("References", font_size=36, color=BLUE)
        r1 = Text("1. Thompson, Moran & Swenson 2017, Interferometry and Synthesis "
                  "in Radio Astronomy", font_size=24)
        r2 = Text("2. Condon & Ransom 2016, Essential Radio Astronomy", font_size=24)
        refs = VGroup(ref_t, r1, r2).arrange(DOWN, buff=0.35)
        if refs.width > 13:
            refs.scale_to_fit_width(13)
        self.play(Write(ref_t), FadeIn(r1), FadeIn(r2), run_time=1.5)
        self.wait(3.5)
