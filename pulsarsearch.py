from manim import *
import numpy as np

# ---------------------------------------------------------------------------
#  How a pulsar search works  (~60 s)
#  Render:  manim -pqh pulsarsearch.py PulsarSearch
# ---------------------------------------------------------------------------

# ------------------------- Synthetic observation ---------------------------
RNG = np.random.default_rng(7)
NCH = 48                    # frequency channels
NSAMP = 600                 # time samples shown
NPULSE = 21                 # pulses in the observation
P_SAMP = NSAMP / NPULSE     # period in samples (28.57)
TSAMP = 0.2 / P_SAMP        # sample time [s] -> P = 0.200 s
DMAX = 55                   # dispersion delay across the band [samples]
DM_TRUE = 150.0             # pc cm^-3 (for labels)
F_TOP, F_BOT = 1500.0, 1100.0
FREQS = np.linspace(F_TOP, F_BOT, NCH)
DELAYS = DMAX * (FREQS**-2 - F_TOP**-2) / (F_BOT**-2 - F_TOP**-2)
EXTRA = int(1.6 * DMAX) + 4
L = NSAMP + EXTRA
T0 = 0.3 * P_SAMP           # pulse phase offset
SIG = 1.0                   # pulse width [samples]
AMP = 1.25                  # per-channel pulse amplitude (noise sigma = 1)

_j = np.arange(L)
RAW = RNG.normal(0, 1, (NCH, L))
_gain = RNG.uniform(0.6, 1.4, NCH)          # a bit of scintillation
for k in range(-6, int(L / P_SAMP) + 6):
    tk = T0 + k * P_SAMP
    for c in range(NCH):
        RAW[c] += _gain[c] * AMP * np.exp(-0.5 * ((_j - tk - DELAYS[c]) / SIG) ** 2)


def dedisperse(s):
    """Data shifted for a trial DM = s * DM_TRUE."""
    out = np.empty((NCH, NSAMP))
    for c in range(NCH):
        d = int(round(s * DELAYS[c]))
        out[c] = RAW[c, d:d + NSAMP]
    return out


def timeseries(s):
    """Frequency-summed series in S/N units."""
    return dedisperse(s).mean(axis=0) * np.sqrt(NCH)


TS_BEST = timeseries(1.0)

# ---------------------- Binary pulsar (acceleration) -----------------------
BN = 4096                   # samples
BT = 4.096                  # observation length [s]
B_T = np.arange(BN) * BT / BN
B_FBIN = 205                # centre Fourier bin of the fundamental
B_Z = 16                    # bins drifted during the observation
B_FDOT = B_Z / BT**2        # Hz/s
B_PHASE = B_FBIN / BT * B_T + 0.5 * B_FDOT * (B_T - BT / 2) ** 2
_bsig = np.exp(-0.5 * (((B_PHASE % 1) - 0.5) / 0.03) ** 2)
_bnoise = RNG.normal(0, 1, BN)
B_LO, B_HI = B_FBIN - 20, B_FBIN + 20
B_BINS = np.arange(B_LO, B_HI + 1)


def _accel_power(x, z):
    """Power in the zoomed bins after removing a trial drift of z bins."""
    chirp = np.exp(-1j * np.pi * (z / BT**2) * (B_T - BT / 2) ** 2)
    return np.abs(np.fft.fft(x * chirp)[B_BINS]) ** 2


_ps = _accel_power(_bsig - _bsig.mean(), B_Z).max()
_pn = np.mean(np.abs(np.fft.fft(_bnoise)) ** 2)
B_AMP = np.sqrt(55 * _pn / _ps)          # corrected peak ~55x the noise level
B_X = B_AMP * (_bsig - _bsig.mean()) + _bnoise


def accel_power(z):
    return _accel_power(B_X, z) / _pn


B_PMAX = accel_power(B_Z).max()
B_NR = 20                                  # time rows in the drift diagram
B_GRID_NOISE = RNG.normal(0, 0.22, (B_NR, len(B_BINS)))


# ------------------------------- Helpers -----------------------------------
_CM = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99],
                [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]],
               dtype=float)


def cmap(x):
    x = np.clip(x, 0, 1) * (len(_CM) - 1)
    i = np.minimum(x.astype(int), len(_CM) - 2)
    f = (x - i)[..., None]
    return (_CM[i] * (1 - f) + _CM[i + 1] * f).astype(np.uint8)


def make_image(arr, vmin, vmax, width, height, center, mask=None):
    rgb = cmap((arr - vmin) / (vmax - vmin))
    alpha = np.full(arr.shape + (1,), 255, dtype=np.uint8)
    if mask is not None:
        alpha[~mask] = 0
    img = ImageMobject(np.concatenate([rgb, alpha], axis=2))
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    img.stretch_to_fit_width(width)
    img.stretch_to_fit_height(height)
    img.move_to(center)
    return img


def mapper(ax):
    """Fast vectorised coords -> point for an Axes."""
    xr, yr = ax.x_range, ax.y_range
    p0 = ax.c2p(xr[0], yr[0])
    p1 = ax.c2p(xr[1], yr[1])

    def f(x, y):
        x = np.asarray(x, float)
        y = np.clip(np.asarray(y, float), yr[0], yr[1])
        px = p0[0] + (x - xr[0]) / (xr[1] - xr[0]) * (p1[0] - p0[0])
        py = p0[1] + (y - yr[0]) / (yr[1] - yr[0]) * (p1[1] - p0[1])
        return np.stack([px, py, np.zeros_like(px)], axis=1)
    return f


def polyline(points, color=WHITE, width=2):
    return VMobject(stroke_color=color, stroke_width=width).set_points_as_corners(points)


def fold_profile(ts, P, nbins=24, nrows=None):
    j = np.arange(len(ts))
    rows = (j / P).astype(int)
    if nrows is not None:
        keep = rows < nrows
        j, rows = j[keep], rows[keep]
    b = ((j / P) % 1 * nbins).astype(int)
    s = np.bincount(b, weights=ts[j], minlength=nbins)
    n = np.bincount(b, minlength=nbins)
    return s / np.sqrt(np.maximum(n, 1))      # S/N per phase bin


def header(txt):
    return Text(txt, font_size=34, color=BLUE).to_edge(UP, buff=0.3)


# --------------------------------- Scene -----------------------------------
class PulsarSearch(Scene):
    def construct(self):
        self.intro_pulsar()
        self.data_stream()
        self.dedispersion()
        self.folding()
        self.fourier_search()
        self.final_fold()
        self.binary_orbit()
        self.binary_drift()
        self.outro()

    # ---------------------------------------------------------------- 1
    def intro_pulsar(self):
        title = Text("How a pulsar search works", color=BLUE).scale(1.0)
        self.play(Write(title), run_time=1.5)
        self.play(title.animate.scale(0.6).to_edge(UP, buff=0.3), run_time=0.8)

        star_c = LEFT * 4.6
        dish_x = 4.7
        T_ROT = 1.25          # rotation period (animation seconds)
        V = 4.5               # wave speed
        tilt = 0.0

        glow = VGroup(*[Circle(radius=0.3 + 0.12 * i, stroke_width=0,
                               fill_color=BLUE_B, fill_opacity=0.18 - 0.04 * i)
                        .move_to(star_c) for i in range(4)])
        star = Circle(radius=0.3, stroke_width=0, fill_color=WHITE,
                      fill_opacity=1).move_to(star_c)
        spin_axis = DashedLine(star_c + DOWN * 1.8, star_c + UP * 1.8,
                               stroke_width=2, color=GREY_B)

        t = ValueTracker(0)

        def beams():
            th = TAU * t.get_value() / T_ROT + tilt
            g = VGroup()
            for sgn in (1, -1):
                d = sgn * np.array([np.cos(th), np.sin(th), 0])
                n = np.array([-d[1], d[0], 0])
                tip = star_c + d * 3.0
                g.add(Polygon(star_c, tip + n * 0.55, tip - n * 0.55,
                              stroke_width=0, fill_color=YELLOW,
                              fill_opacity=0.35))
            # dipole field lines around the magnetic axis
            ph = np.linspace(0.05, PI - 0.05, 40)
            for Lr in (0.9, 1.4):
                r = Lr * np.sin(ph) ** 2
                for side in (1, -1):
                    xa = r * np.cos(ph)          # along magnetic axis
                    xp = side * r * np.sin(ph)   # perpendicular
                    pts = (star_c[:, None] + np.outer([np.cos(th), np.sin(th), 0], xa)
                           + np.outer([-np.sin(th), np.cos(th), 0], xp)).T
                    g.add(polyline(pts, color=BLUE_C, width=1.5))
            return g

        beam_group = always_redraw(beams)

        # radio telescope
        dish = ParametricFunction(lambda y: np.array([-0.35 * y**2, y, 0]),
                                  t_range=[-1.0, 1.0], color=GREY_A, stroke_width=5)
        dish.shift(RIGHT * dish_x)
        feed = Line(dish.get_center() + RIGHT * 0.17, [dish_x - 0.7, 0, 0],
                    color=GREY_B, stroke_width=2)
        stand = Line([dish_x, 0, 0], [dish_x + 0.3, -1.7, 0], color=GREY_B, stroke_width=4)
        base = Line([dish_x - 0.4, -1.7, 0], [dish_x + 1.0, -1.7, 0], color=GREY_B, stroke_width=4)
        telescope = VGroup(dish, feed, stand, base)

        # interstellar medium
        ism_x0, ism_x1 = -1.6, 1.6
        ism = VGroup(*[Dot([RNG.uniform(ism_x0, ism_x1), RNG.uniform(-1.6, 1.6), 0],
                           radius=RNG.uniform(0.02, 0.05), color=TEAL_B,
                           fill_opacity=RNG.uniform(0.2, 0.6)) for _ in range(90)])
        ism_lab = Text("Interstellar medium", font_size=20, color=TEAL_B).next_to(ism, DOWN, buff=0.15)
        psr_lab = Text("Pulsar", font_size=22).next_to(star, DOWN, buff=1.6)
        tel_lab = Text("Radio telescope", font_size=22).next_to(base, DOWN, buff=0.15)

        colors = [BLUE, GREEN, YELLOW, ORANGE, RED]     # high -> low frequency
        lagk = [0.0, 0.12, 0.26, 0.42, 0.6]

        def pulses():
            tv = t.get_value()
            g = VGroup()
            k = 0
            while k * T_ROT <= tv:
                r = V * (tv - k * T_ROT)
                for col, lk in zip(colors, lagk):
                    passed = np.clip(star_c[0] + r - ism_x0, 0, ism_x1 - ism_x0)
                    ri = r - lk * passed
                    if 0.35 < ri < dish_x - star_c[0] - 0.25:
                        g.add(Arc(radius=ri, start_angle=-0.16, angle=0.32,
                                  arc_center=star_c, color=col, stroke_width=4))
                k += 1
            return g

        pulse_group = always_redraw(pulses)

        self.play(FadeIn(glow), GrowFromCenter(star), Create(spin_axis),
                  FadeIn(telescope), FadeIn(ism), run_time=1.0)
        self.add(beam_group, pulse_group)
        self.add_foreground_mobjects(star)
        self.play(FadeIn(psr_lab), FadeIn(tel_lab), FadeIn(ism_lab),
                  t.animate.set_value(1.0), run_time=1.0, rate_func=linear)
        disp_txt = Text("Lower frequencies arrive later  →  dispersion",
                        font_size=24, color=YELLOW).to_edge(DOWN, buff=0.4)
        self.play(t.animate.set_value(3.5), FadeIn(disp_txt, run_time=1),
                  run_time=2.5, rate_func=linear)
        self.play(t.animate.set_value(9.5), run_time=6.0, rate_func=linear)

        self.remove_foreground_mobjects(star)
        self.play(*[FadeOut(m) for m in [glow, star, spin_axis, beam_group, pulse_group,
                                         telescope, ism, ism_lab, psr_lab, tel_lab,
                                         disp_txt, title]], run_time=0.8)

    # ---------------------------------------------------------------- 2
    def data_stream(self):
        hdr = header("The data: a stream of intensity vs frequency & time")
        self.W, self.H = 11.0, 3.2
        self.img_c = UP * 0.9 + RIGHT * 0.3
        W, H, C = self.W, self.H, self.img_c
        raw = RAW[:, :NSAMP]

        n = ValueTracker(2)

        def partial():
            mask = np.zeros(raw.shape, bool)
            mask[:, :max(2, int(n.get_value()))] = True
            return make_image(raw, -1.2, 2.6, W, H, C, mask)

        img = always_redraw(partial)
        frame = Rectangle(width=W, height=H, stroke_color=GREY_B, stroke_width=2).move_to(C)
        f_ax = Arrow(C + LEFT * (W / 2 + 0.3) + DOWN * H / 2,
                     C + LEFT * (W / 2 + 0.3) + UP * H / 2, buff=0, stroke_width=3,
                     max_tip_length_to_length_ratio=0.08, color=GREY_A)
        f_lab = Text("Frequency", font_size=22).rotate(PI / 2).next_to(f_ax, LEFT, buff=0.1)
        t_ax = Arrow(C + DOWN * (H / 2 + 0.25) + LEFT * W / 2,
                     C + DOWN * (H / 2 + 0.25) + RIGHT * W / 2, buff=0, stroke_width=3,
                     max_tip_length_to_length_ratio=0.03, color=GREY_A)
        t_lab = Text("Time", font_size=22).next_to(t_ax, DOWN, buff=0.1)

        self.play(Write(hdr), Create(frame), GrowArrow(f_ax), GrowArrow(t_ax),
                  FadeIn(f_lab), FadeIn(t_lab), run_time=1.0)
        self.add(img)
        self.play(n.animate.set_value(NSAMP), run_time=3.0, rate_func=linear)
        img.clear_updaters()

        # highlight one dispersed sweep
        k = 6
        tk = T0 + k * P_SAMP
        xs = C[0] - W / 2 + (tk + DELAYS + 0.5) / NSAMP * W
        ys = C[1] + H / 2 - (np.arange(NCH) + 0.5) / NCH * H
        sweep = DashedVMobject(polyline(np.stack([xs + 0.12, ys, 0 * xs], 1),
                                        color=GREEN, width=4), num_dashes=20)
        eq = MathTex(r"\Delta t \propto \mathrm{DM}\,\nu^{-2}", color=GREEN).scale(0.9)
        eq.next_to(frame, DOWN, buff=0.9).shift(LEFT * 3.5)
        note = Text("Each pulse is a faint, dispersed sweep buried in noise",
                    font_size=22).next_to(eq, RIGHT, buff=0.6)
        self.play(Create(sweep), Write(eq), FadeIn(note), run_time=1.3)
        self.wait(2.5)
        self.play(FadeOut(sweep), FadeOut(eq), FadeOut(note), FadeOut(hdr), run_time=0.5)

        self.raw_img = img
        self.frame_grp = VGroup(frame, f_ax, f_lab, t_ax, t_lab)

    # ---------------------------------------------------------------- 3
    def dedispersion(self):
        hdr = header("Step 1 · De-dispersion")
        W, H, C = self.W, self.H, self.img_c
        s = ValueTracker(0.0)

        def dd_img():
            return make_image(dedisperse(s.get_value()), -1.2, 2.6, W, H, C)

        img = always_redraw(dd_img)
        self.remove(self.raw_img)
        self.add(img)
        self.bring_to_front(self.frame_grp)

        ax = Axes(x_range=[0, NSAMP, 100], y_range=[-4, 14, 4], x_length=W,
                  y_length=1.7, tips=False,
                  axis_config={"stroke_color": GREY_B, "include_ticks": False})
        ax.move_to(C + DOWN * (H / 2 + 1.75))
        m = mapper(ax)
        xs = np.arange(NSAMP)
        ts_line = always_redraw(lambda: polyline(m(xs, timeseries(s.get_value())),
                                                 color=YELLOW, width=1.8))
        ts_lab = Text("Sum over frequency", font_size=20, color=YELLOW)\
            .next_to(ax, LEFT, buff=0.1).shift(UP * 0.2).scale(0.9)
        ts_lab.rotate(PI / 2).next_to(ax, LEFT, buff=0.15)

        dm_lab = MathTex(r"\text{Trial DM} =").scale(0.8)
        dm_num = DecimalNumber(0, num_decimal_places=0).scale(0.8)
        dm_unit = MathTex(r"\,\mathrm{pc\,cm^{-3}}").scale(0.8)
        dm_grp = VGroup(dm_lab, dm_num, dm_unit).arrange(RIGHT, buff=0.12)
        dm_grp.next_to(hdr, DOWN, buff=0.12).to_edge(RIGHT, buff=0.5)
        dm_num.add_updater(lambda d: d.set_value(s.get_value() * DM_TRUE))
        dm_unit.add_updater(lambda u: u.next_to(dm_num, RIGHT, buff=0.12))

        self.play(FadeOut(self.frame_grp[3:]), Write(hdr), Create(ax), FadeIn(ts_lab),
                  run_time=0.8)
        self.add(ts_line)
        self.play(FadeIn(dm_grp), run_time=0.4)
        self.play(s.animate.set_value(1.45), run_time=3.8, rate_func=linear)
        self.play(s.animate.set_value(1.0), run_time=2.2, rate_func=smooth)
        dm_num.clear_updaters()
        dm_unit.clear_updaters()
        best = Text("Pulses align → peaks pop out of the noise", font_size=22,
                    color=GREEN).next_to(dm_grp, LEFT, buff=0.6)
        box = SurroundingRectangle(dm_grp, color=GREEN, buff=0.08)
        self.play(Create(box), FadeIn(best), run_time=0.7)
        self.wait(1.8)

        img.clear_updaters()
        ts_line.clear_updaters()
        self.play(*[FadeOut(x) for x in [img, self.frame_grp[:3], hdr, dm_grp, box,
                                          best, ts_lab]],
                  run_time=0.6)
        self.ts_ax, self.ts_line = ax, ts_line

    # ---------------------------------------------------------------- 4
    def folding(self):
        hdr = header("Step 2 · Folding")
        ax, line = self.ts_ax, self.ts_line
        self.play(VGroup(ax, line).animate.scale_to_fit_width(12.4)
                  .stretch_to_fit_height(1.2).to_edge(UP, buff=1.05),
                  Write(hdr), run_time=0.8)
        m = mapper(ax)
        P0 = P_SAMP * 1.045

        nrow = int(NSAMP // P0)
        cuts = VGroup(*[DashedLine(m([i * P0], [-4])[0], m([i * P0], [14])[0],
                                   stroke_width=1.5, color=BLUE_B)
                        for i in range(1, nrow + 1)])
        cut_txt = Text("Cut the series every trial period P …", font_size=22)\
            .next_to(ax, DOWN, buff=0.2)
        self.play(Create(cuts, lag_ratio=0.05), FadeIn(cut_txt), run_time=1.0)

        # stack geometry
        SX0, SW, SY0, DY, AMPS = -6.3, 5.0, 0.65, 0.17, 0.028

        def row_pts(P, i):
            j = np.arange(int(np.ceil(i * P)), int(min((i + 1) * P, NSAMP)))
            ph = (j - i * P) / P
            return np.stack([SX0 + ph * SW, SY0 - i * DY + TS_BEST[j] * AMPS,
                             0 * ph], 1)

        segs = VGroup()
        for i in range(nrow):
            j = np.arange(int(np.ceil(i * P0)), int(min((i + 1) * P0, NSAMP)))
            segs.add(polyline(m(j, TS_BEST[j]), color=YELLOW, width=1.5))
        targets = VGroup(*[polyline(row_pts(P0, i), color=YELLOW, width=1.5)
                           for i in range(nrow)])
        self.add(segs)
        self.play(FadeOut(cut_txt), run_time=0.2)
        self.play(LaggedStart(*[Transform(a, b) for a, b in zip(segs, targets)],
                              lag_ratio=0.06), run_time=2.6)

        Pt = ValueTracker(P0)

        def stack():
            P = Pt.get_value()
            n = int(NSAMP // P)
            return VGroup(*[polyline(row_pts(P, i), color=YELLOW, width=1.5)
                            for i in range(n)])

        stack_m = always_redraw(stack)
        self.remove(segs, *segs)
        self.add(stack_m)

        pax = Axes(x_range=[0, 1, 0.25], y_range=[-4, 40, 10], x_length=4.6,
                   y_length=3.0, tips=False,
                   axis_config={"stroke_color": GREY_B, "include_ticks": False})
        pax.move_to(RIGHT * 3.5 + DOWN * 1.0)
        pm = mapper(pax)
        NB = 24
        phx = (np.arange(NB) + 0.5) / NB

        def prof():
            p = fold_profile(TS_BEST, Pt.get_value(), NB)
            return polyline(pm(phx, p), color=GREEN, width=3)

        prof_m = always_redraw(prof)
        plab = Text("Summed profile", font_size=22, color=GREEN).next_to(pax, UP, buff=0.15)
        phlab = Text("Pulse phase", font_size=20).next_to(pax, DOWN, buff=0.12)
        arrow = Arrow(LEFT * 0.9 + DOWN * 1.0, RIGHT * 0.9 + DOWN * 1.0, color=GREY_A)
        self.play(GrowArrow(arrow), Create(pax), FadeIn(plab), FadeIn(phlab), run_time=0.7)
        self.add(prof_m)

        p_lab = MathTex(r"P_\text{trial} =").scale(0.75)
        p_num = DecimalNumber(P0 * TSAMP * 1000, num_decimal_places=1).scale(0.75)
        p_unit = MathTex(r"\,\mathrm{ms}").scale(0.75)
        p_grp = VGroup(p_lab, p_num, p_unit).arrange(RIGHT, buff=0.1)\
            .next_to(pax, UP, buff=0.65)
        p_num.add_updater(lambda d: d.set_value(Pt.get_value() * TSAMP * 1000))
        p_unit.add_updater(lambda u: u.next_to(p_num, RIGHT, buff=0.1))
        self.play(FadeIn(p_grp), FadeOut(cuts), run_time=0.4)
        self.play(Pt.animate.set_value(P_SAMP * 0.955), run_time=3.6, rate_func=there_and_back_with_pause)
        warn = Text("Wrong P smears the pulse — and P is unknown!", font_size=24,
                    color=RED).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(warn), run_time=0.5)
        self.wait(1.8)
        stack_m.clear_updaters()
        prof_m.clear_updaters()
        p_num.clear_updaters()
        p_unit.clear_updaters()
        self.play(*[FadeOut(x) for x in [stack_m, prof_m, pax, plab, phlab, arrow,
                                          p_grp, warn, hdr]], run_time=0.6)

    # ---------------------------------------------------------------- 5
    def fourier_search(self):
        hdr = header("Step 3 · Fourier-domain search")
        ax, line = self.ts_ax, self.ts_line
        x = TS_BEST - TS_BEST.mean()
        pw = np.abs(np.fft.rfft(x)) ** 2
        pw /= np.median(pw[1:])
        freqs = np.fft.rfftfreq(NSAMP, TSAMP)
        sel = (freqs > 0) & (freqs <= 42)
        f, p = freqs[sel], pw[sel]
        pmax = p.max()

        sax = Axes(x_range=[0, 42, 5], y_range=[0, pmax * 1.15, pmax], x_length=12.0,
                   y_length=3.6, tips=False,
                   axis_config={"stroke_color": GREY_B},
                   x_axis_config={"include_numbers": True, "font_size": 20,
                                  "numbers_to_include": range(0, 41, 5)},
                   y_axis_config={"include_ticks": False})
        sax.move_to(DOWN * 1.35)
        sm = mapper(sax)
        spec = polyline(sm(np.concatenate([[0], f]), np.concatenate([[0], p])),
                        color=ORANGE, width=2.2)
        flab = Text("Frequency (Hz)", font_size=20).next_to(sax, DOWN, buff=0.35)
        plab = Text("Power", font_size=20).rotate(PI / 2).next_to(sax, LEFT, buff=0.15)

        fft_arrow = Arrow(ax.get_bottom() + DOWN * 0.05, sax.get_top() + UP * 0.05,
                          color=ORANGE, buff=0.05)
        fft_txt = Text("FFT", font_size=26, color=ORANGE).next_to(fft_arrow, RIGHT, buff=0.15)

        self.play(Write(hdr), GrowArrow(fft_arrow), FadeIn(fft_txt), Create(sax),
                  FadeIn(flab), FadeIn(plab), run_time=1.0)
        self.play(Create(spec), run_time=2.4, rate_func=linear)

        f0 = 1 / (P_SAMP * TSAMP)
        harm = []
        for h in range(1, 7):
            i = np.argmin(np.abs(f - h * f0))
            harm.append((f[i], p[i]))
        labels = VGroup()
        for h, (fh, ph) in enumerate(harm, 1):
            tx = MathTex(r"f_0" if h == 1 else rf"{h}f_0", font_size=28, color=YELLOW)
            tx.next_to(sm([fh], [ph])[0], UP, buff=0.08)
            labels.add(tx)
        self.play(LaggedStart(*[FadeIn(lb, shift=DOWN * 0.2) for lb in labels],
                              lag_ratio=0.15), run_time=1.2)
        note = Text("Periodic pulses → a comb of harmonics", font_size=22,
                    color=YELLOW).move_to(sax.get_center() + UP * 1.1 + RIGHT * 2.8)
        self.play(FadeIn(note), run_time=0.5)
        self.wait(1.5)

        # harmonic summing: stack harmonic powers on top of f0
        bars = VGroup(*[Line(sm([fh], [0])[0], sm([fh], [ph])[0], color=YELLOW,
                             stroke_width=8) for fh, ph in harm[:4]])
        hs_note = Text("Harmonic summing adds them up", font_size=22, color=GREEN)\
            .move_to(note)
        self.play(FadeIn(bars), FadeOut(note), FadeIn(hs_note), run_time=0.5)
        scale_y = 0.42      # summed bar drawn at reduced scale to stay on screen
        top = sm([harm[0][0]], [0])[0]
        anims = []
        for b, (fh, ph) in zip(bars, harm[:4]):
            hgt = (sm([0], [ph])[0][1] - sm([0], [0])[0][1]) * scale_y
            tgt = Line(top, top + UP * hgt, color=GREEN, stroke_width=10)
            anims.append(Transform(b, tgt))
            top = top + UP * hgt
        self.play(LaggedStart(*anims, lag_ratio=0.25), FadeOut(labels[1:]), run_time=1.6)

        res = MathTex(r"f_0 = %.2f\,\mathrm{Hz}\ \Rightarrow\ P = 1/f_0 = %.0f\,\mathrm{ms}"
                      % (f0, 1000 / f0), color=GREEN).scale(0.85)
        res.move_to(hs_note.get_center() + DOWN * 0.7)
        self.play(Write(res), Indicate(labels[0], color=GREEN), run_time=1.2)
        self.wait(2.0)
        self.play(*[FadeOut(mo) for mo in [hdr, fft_arrow, fft_txt, sax, flab, plab, spec,
                                           labels[0], bars, hs_note, ax, line]],
                  res.animate.scale(0.8).to_edge(UP, buff=1.0), run_time=0.8)
        self.res = res

    # ---------------------------------------------------------------- 6
    def final_fold(self):
        hdr = header("Step 4 · Fold at the candidate period")
        P = P_SAMP
        NB = 24
        nrows = int(round(NSAMP / P))
        j = np.arange(NSAMP)
        rows = np.minimum((j / P).astype(int), nrows - 1)
        b = ((j / P) % 1 * NB).astype(int)
        S = np.zeros((nrows, NB))
        N = np.zeros((nrows, NB))
        np.add.at(S, (rows, b), TS_BEST)
        np.add.at(N, (rows, b), 1)
        wf = S / np.maximum(N, 1)
        wf2 = np.hstack([wf, wf])           # show two rotations

        W, H = 4.8, 4.0
        C = LEFT * 3.3 + DOWN * 0.35
        n = ValueTracker(1)

        def wf_img():
            mask = np.zeros(wf2.shape, bool)
            mask[:max(1, int(n.get_value()))] = True
            return make_image(wf2, -2.5, 7, W, H, C, mask)

        img = always_redraw(wf_img)
        frame = Rectangle(width=W, height=H, stroke_color=GREY_B, stroke_width=2).move_to(C)
        xl = Text("Phase (2 rotations)", font_size=20).next_to(frame, DOWN, buff=0.12)
        yl = Text("Time", font_size=20).rotate(PI / 2).next_to(frame, LEFT, buff=0.12)

        prof_full = fold_profile(TS_BEST, P, NB)
        ymax = prof_full.max() * 1.15
        pax = Axes(x_range=[0, 2, 0.5], y_range=[-5, ymax, 10], x_length=5.6,
                   y_length=3.6, tips=False,
                   axis_config={"stroke_color": GREY_B, "include_ticks": False})
        pax.move_to(RIGHT * 3.4 + DOWN * 0.45)
        pm = mapper(pax)
        phx = (np.arange(2 * NB) + 0.5) / NB

        def prof():
            k = max(1, int(n.get_value()))
            pr = fold_profile(TS_BEST, P, NB, nrows=k)
            return polyline(pm(phx, np.concatenate([pr, pr])), color=GREEN, width=3.5)

        prof_m = always_redraw(prof)
        plab = Text("Integrated pulse profile", font_size=22, color=GREEN)\
            .next_to(pax, UP, buff=0.15)

        self.play(Write(hdr), Create(frame), FadeIn(xl), FadeIn(yl), Create(pax),
                  FadeIn(plab), run_time=0.8)
        self.add(img, prof_m)
        self.bring_to_front(frame)
        self.play(n.animate.set_value(nrows), run_time=4.0, rate_func=linear)
        img.clear_updaters()
        prof_m.clear_updaters()

        pk = np.argmax(prof_full)
        off = np.abs(((np.arange(NB) - pk + NB // 2) % NB) - NB // 2) > 3
        snr = (prof_full.max() - prof_full[off].mean()) / prof_full[off].std()
        det = Text("PULSAR DETECTED!", font_size=34, color=GREEN, weight=BOLD)
        det_sub = MathTex(r"P = 200\,\mathrm{ms},\ \ \mathrm{DM} = %d\,\mathrm{pc\,cm^{-3}},"
                          r"\ \ \mathrm{S/N} \approx %d" % (DM_TRUE, snr)).scale(0.7)
        det_grp = VGroup(det, det_sub).arrange(DOWN, buff=0.15).to_edge(DOWN, buff=0.2)
        self.play(FadeOut(self.res), Write(det), FadeIn(det_sub),
                  Circumscribe(prof_m, color=GREEN), run_time=1.5)
        self.wait(2.0)
        self.play(*[FadeOut(mo) for mo in [hdr, frame, xl, yl, img, pax, prof_m, plab,
                                           det_grp]], run_time=0.7)

    # ---------------------------------------------------------------- 7
    def binary_orbit(self):
        q = Text("But what if the pulsar is in a binary orbit?", font_size=36,
                 color=YELLOW)
        self.play(Write(q), run_time=1.2)
        self.wait(0.8)
        hdr = header("Binary pulsars · the Doppler effect")
        self.play(ReplacementTransform(q, hdr), run_time=0.8)

        com = LEFT * 3.7 + DOWN * 0.4
        rp, rc = 1.7, 0.55
        TORB = 3.2                       # animation seconds per orbit
        BETA = 0.07                      # exaggerated v/c
        t = ValueTracker(0)

        def th():
            return TAU * t.get_value() / TORB

        orb_p = DashedVMobject(Circle(radius=rp, color=GREY_B, stroke_width=1.5)
                               .move_to(com), num_dashes=40)
        orb_c = DashedVMobject(Circle(radius=rc, color=GREY_B, stroke_width=1.5)
                               .move_to(com), num_dashes=16)
        cm_dot = Cross(stroke_width=2, color=GREY_B).scale(0.08).move_to(com)

        def psr():
            a = th()
            pos = com + rp * np.array([np.cos(a), np.sin(a), 0])
            spin = TAU * t.get_value() / 0.35
            d = np.array([np.cos(spin), np.sin(spin), 0]) * 0.45
            beam = Line(pos - d, pos + d, color=YELLOW, stroke_width=3)
            vx = -np.sin(a)
            arr = Arrow(pos, pos + RIGHT * 1.1 * vx, buff=0, stroke_width=5,
                        max_tip_length_to_length_ratio=0.35,
                        color=BLUE if vx > 0 else RED)
            lab = Text("Pulsar", font_size=20).move_to(pos + UP * 0.45)
            return VGroup(beam, Dot(pos, radius=0.13, color=WHITE), arr, lab)

        def comp():
            a = th()
            pos = com - rc * np.array([np.cos(a), np.sin(a), 0])
            return VGroup(Dot(pos, radius=0.34, color=ORANGE, fill_opacity=0.25),
                          Dot(pos, radius=0.26, color=ORANGE),
                          Text("Companion", font_size=18, color=ORANGE)
                          .move_to(pos - 0.75 * np.array([np.cos(a), np.sin(a), 0])))

        psr_m, comp_m = always_redraw(psr), always_redraw(comp)
        earth = VGroup(Arrow(com + RIGHT * 2.3 + DOWN * 2.3, com + RIGHT * 3.4 + DOWN * 2.3,
                             buff=0, color=GREY_A, stroke_width=3),)
        earth.add(Text("to Earth", font_size=20).next_to(earth[0], UP, buff=0.08))
        lab_p = Text("Pulsar", font_size=20).move_to(com + UP * 2.2 + LEFT * 1.2)
        lab_c = Text("Companion", font_size=20, color=ORANGE).move_to(com + DOWN * 2.3 + LEFT * 0.8)
        key = VGroup(Text("approaching → shorter P", font_size=18, color=BLUE),
                     Text("receding → longer P", font_size=18, color=RED))\
            .arrange(DOWN, aligned_edge=LEFT, buff=0.08).to_corner(DL, buff=0.3)

        pax = Axes(x_range=[0, 2 * TORB, TORB], y_range=[1 - 1.5 * BETA, 1 + 1.5 * BETA, BETA],
                   x_length=5.8, y_length=3.0, tips=False,
                   axis_config={"stroke_color": GREY_B, "include_ticks": False})
        pax.move_to(RIGHT * 3.4 + DOWN * 0.5)
        pm = mapper(pax)
        p0line = DashedLine(pm([0], [1])[0], pm([2 * TORB], [1])[0], color=GREY_B,
                            stroke_width=1.5)
        p0lab = MathTex("P_0", font_size=28, color=GREY_B).next_to(p0line, RIGHT, buff=0.1)
        ylab = MathTex(r"P_\text{obs}", font_size=32).next_to(pax, LEFT, buff=0.15)
        xlab = Text("Time", font_size=20).next_to(pax, DOWN, buff=0.12)
        eq = MathTex(r"P_\text{obs} = P_0\left(1 + \frac{v_r}{c}\right)", font_size=36)\
            .next_to(pax, UP, buff=0.35)

        def curve():
            tt = np.linspace(0, max(t.get_value(), 1e-3), 300)
            return polyline(pm(tt, 1 + BETA * np.sin(TAU * tt / TORB)), color=YELLOW,
                            width=3)

        curve_m = always_redraw(curve)

        self.play(Create(orb_p), Create(orb_c), FadeIn(cm_dot), FadeIn(earth),
                  Create(pax), FadeIn(p0line), FadeIn(p0lab), FadeIn(ylab), FadeIn(xlab),
                  Write(eq), run_time=1.0)
        self.add(psr_m, comp_m, curve_m)
        self.play(FadeIn(key), run_time=0.5)
        self.play(t.animate.set_value(2 * TORB), run_time=5.6, rate_func=linear)
        for mo in (psr_m, comp_m, curve_m):
            mo.clear_updaters()

        # short observation window -> nearly linear drift
        t1, t2 = 1.38 * TORB, 1.62 * TORB
        win = Rectangle(width=pm([t2], [1])[0][0] - pm([t1], [1])[0][0],
                        height=pax.height, stroke_color=GREEN, stroke_width=2,
                        fill_color=GREEN, fill_opacity=0.15)\
            .move_to(pm([(t1 + t2) / 2], [1])[0])
        wlab = Text("Observation T", font_size=20, color=GREEN).next_to(win, UP, buff=0.08)
        msg = MathTex(r"T \ll P_\text{orb}:\ \ f(t) \approx f_0 + \dot f\,t,"
                      r"\qquad \dot f = -\frac{a\,f_0}{c}", font_size=34, color=GREEN)\
            .to_edge(DOWN, buff=0.12).shift(RIGHT * 1.6)
        self.play(FadeIn(win), FadeIn(wlab), eq.animate.shift(LEFT * 1.2), run_time=0.8)
        self.play(Write(msg), run_time=1.2)
        self.wait(2.0)
        self.play(*[FadeOut(mo) for mo in self.mobjects], run_time=0.7)

    def binary_drift(self):
        hdr = header("Fourier bin drift  →  acceleration search")
        nb = len(B_BINS)
        W, H = 11.0, 2.7
        C = UP * 0.95 + RIGHT * 0.3
        zt = ValueTracker(0.0)
        nrow = ValueTracker(0)
        rows_t = (np.arange(B_NR) + 0.5) / B_NR - 0.5      # t/T - 1/2

        def grid():
            centre = B_FBIN + (B_Z - zt.get_value()) * rows_t
            g = np.exp(-0.5 * ((B_BINS[None, :] - centre[:, None]) / 0.7) ** 2)
            mask = np.zeros(g.shape, bool)
            mask[:int(nrow.get_value())] = True
            return make_image(g + B_GRID_NOISE, -0.3, 1.1, W, H, C, mask)

        grid_m = always_redraw(grid)
        frame = Rectangle(width=W, height=H, stroke_color=GREY_B, stroke_width=2).move_to(C)
        tarr = Arrow(frame.get_corner(UL) + LEFT * 0.3, frame.get_corner(DL) + LEFT * 0.3,
                     buff=0, color=GREY_A, stroke_width=3,
                     max_tip_length_to_length_ratio=0.08)
        tlab = Text("Time", font_size=20).rotate(PI / 2).next_to(tarr, LEFT, buff=0.1)

        bax = Axes(x_range=[B_LO - 0.5, B_HI + 0.5, 5], y_range=[0, B_PMAX * 1.1, 10],
                   x_length=W, y_length=2.1, tips=False,
                   axis_config={"stroke_color": GREY_B, "include_ticks": False})
        bax.next_to(frame, DOWN, buff=0.25)
        bm = mapper(bax)
        bw = W / nb * 0.8
        grow = ValueTracker(0)

        def bars():
            p = accel_power(zt.get_value()) * grow.get_value()
            base = bm(B_BINS, np.zeros(nb))
            top = bm(B_BINS, p)
            g = VGroup()
            for b0, b1, pv in zip(base, top, p):
                h = max(b1[1] - b0[1], 0.01)
                col = interpolate_color(ORANGE, GREEN, min(1, pv / B_PMAX * 1.6))
                g.add(Rectangle(width=bw, height=h, stroke_width=0, fill_color=col,
                                fill_opacity=0.9).move_to(b0 + UP * h / 2))
            return g

        bars_m = always_redraw(bars)
        blab = Text("Power", font_size=20).rotate(PI / 2).next_to(bax, LEFT, buff=0.15)
        flab = Text("Fourier bin", font_size=18).next_to(bax, RIGHT, buff=0.1)\
            .align_to(bax, DOWN).shift(LEFT * 0.9 + UP * 0.25)

        self.play(Write(hdr), Create(frame), GrowArrow(tarr), FadeIn(tlab), Create(bax),
                  FadeIn(blab), FadeIn(flab), run_time=1.0)
        self.add(grid_m, bars_m)
        self.bring_to_front(frame)
        self.play(nrow.animate.set_value(B_NR), run_time=3.0, rate_func=linear)

        brace = BraceBetweenPoints(frame.get_corner(UL) + RIGHT * W * (B_FBIN - B_Z / 2 - B_LO) / nb,
                                   frame.get_corner(UL) + RIGHT * W * (B_FBIN + B_Z / 2 - B_LO + 1) / nb,
                                   direction=UP, color=YELLOW, buff=0.05)
        zlab = MathTex(r"z = \dot f\,T^2 \approx 16 \text{ bins}", font_size=30,
                       color=YELLOW).next_to(brace, UP, buff=0.05)
        self.play(GrowFromCenter(brace), FadeIn(zlab), run_time=0.8)
        self.play(grow.animate.set_value(1), run_time=1.2)
        smear = Text("Power smeared over many bins → weak peak, easily missed",
                     font_size=24, color=RED).to_edge(DOWN, buff=0.2)
        self.play(FadeIn(smear), run_time=0.5)
        self.wait(2.0)

        # acceleration search: try drift templates
        zl = MathTex(r"\text{Trial } z =", font_size=30)
        zn = DecimalNumber(0, num_decimal_places=1, font_size=30)
        zg = VGroup(zl, zn).arrange(RIGHT, buff=0.12).to_corner(UR, buff=0.3).shift(DOWN * 0.55)
        zn.add_updater(lambda d: d.set_value(zt.get_value()))
        how = Text("Acceleration search: undo the drift for trial z, then re-sum",
                   font_size=24, color=BLUE).move_to(smear)
        self.play(FadeOut(smear), FadeOut(brace), FadeOut(zlab), run_time=0.35)
        self.play(FadeIn(how), FadeIn(zg), run_time=0.35)
        self.play(zt.animate.set_value(B_Z), run_time=4.5, rate_func=smooth)
        zn.clear_updaters()
        grid_m.clear_updaters()
        bars_m.clear_updaters()
        ok = Text("Drift removed → full power back in one bin!", font_size=24,
                  color=GREEN).move_to(how)
        box = SurroundingRectangle(zg, color=GREEN, buff=0.08)
        self.play(FadeOut(how), Create(box), run_time=0.35)
        self.play(FadeIn(ok), run_time=0.35)
        self.wait(1.2)
        plane = MathTex(r"\text{Search grid: } (f,\ z)\ \Rightarrow\ "
                        r"P,\ \dot P \text{ and the orbital acceleration } a = -\frac{c\,z}{f_0 T^2}",
                        font_size=30).to_edge(DOWN, buff=0.15)
        self.play(FadeOut(ok), run_time=0.3)
        self.play(Write(plane), run_time=1.0)
        self.wait(1.8)
        self.play(*[FadeOut(mo) for mo in self.mobjects], run_time=0.7)

    # ---------------------------------------------------------------- 8
    def outro(self):
        steps = ["Raw data", "De-disperse", "Fold", "FFT + accel.\nsearch", "Final fold",
                 "Pulsar!"]
        cols = [GREY_A, BLUE, YELLOW, ORANGE, GREEN, GREEN]
        boxes = VGroup()
        for s, c in zip(steps, cols):
            t = Text(s, font_size=22, color=c)
            boxes.add(VGroup(SurroundingRectangle(t, color=c, buff=0.18,
                                                  corner_radius=0.1), t))
        boxes.arrange(RIGHT, buff=0.55)
        arrows = VGroup(*[Arrow(boxes[i].get_right(), boxes[i + 1].get_left(), buff=0.06,
                                stroke_width=3, max_tip_length_to_length_ratio=0.35)
                          for i in range(len(boxes) - 1)])
        title = Text("The pulsar search pipeline", color=BLUE, font_size=36)\
            .next_to(boxes, UP, buff=0.8)
        self.play(FadeIn(title),
                  LaggedStart(*[FadeIn(b, shift=RIGHT * 0.2) for b in boxes],
                              lag_ratio=0.2), Create(arrows), run_time=2.0)
        self.wait(1.9)
        self.play(FadeOut(VGroup(title, boxes, arrows)), run_time=0.6)
