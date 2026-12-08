# MANIM.md: notes for building manim / manim-slides presentations

These lessons come from every manim project in `~/Documents/GitHub/manim`:
- `ManifoldDemo` (a 3D `ThreeDSlide`).
- `Recitation_2`: bases and matrices, the four subspaces, the regression manifold.
- `WRTG316`: a scrolling validation reel, crisp text.
- `OpInf`: operator inference, from a heat bar to black-hole mergers.

Part I is the OpInf project's style and methods, in detail. Part II covers general technique and the manim bugs we hit along the way. Part III covers how this user likes to work. Read all three before touching a scene file. Most of this is non-obvious and costs real time to rediscover.

---

# Part I: the OpInf presentation (`OpInf/opinf_heat.py`)

## What it is

The deck teaches Operator Inference visually in three sections, each about 90 s of talk. Sections 1 and 2 together take about 90 s; section 3 takes about 90 s.

| Section | Classes | Story |
|---|---|---|
| 1. Snapshot matrix and SVD | `Part1HeatBar` to `Part4Basis` | Heat bar → 25 cells → snapshot matrix X → X₁ = F X₀ → SVD of X₀ → keep r = 5 → plot the basis vectors |
| 2. The fitting step | `Part5Reduce` to `Part8Quadratic` | Project with U_rᵀ to get X̃₁ = F̂ X̃₀ → F̂ becomes "?" → transpose → split columns into r least-squares solves → FOM vs ROM extrapolation → quadratic fit with a Kronecker product |
| 3. Einstein | `Part9Einstein`, `Part10Questions` | G_μν = 0 → SXS merger video → same recipe → inspiral fails or blows up → ringdown QNM matches Kerr → "Questions?" |

- **Spec and narration:** `opinf.md` holds the user's narration, one numbered beat per visual beat. It is the source of truth for wording; the code comments above `Part1HeatBar` and `Part9Einstein` are earlier drafts.
- **Assets:** `assets/einstein/` holds the PNGs and JPG frames extracted from the OpInfBurger einstein mp4s.

### Running it

```bash
cd OpInf                                    # manim writes media/ and slides/ relative to cwd
../venv/bin/manim -ql --disable_caching opinf_heat.py Part4Basis        # dev
../venv/bin/manim -qh --fps 30 --disable_caching opinf_heat.py Part4Basis  # deliverable
../venv/bin/manim-slides convert Part1HeatBar Part2Snapshots Part3SVD Part4Basis Part5Reduce \
    Part6Solve Part7Compare Part8Quadratic Part9Einstein Part10Questions \
    opinf_checkpoints.html --to html --one-file --offline
```

- **Copies of this folder:** a copy that lives outside `manim/` (e.g. `OpInfBurger/presentation/OpInf`) has no `../venv`. Point at any venv with manim CE 0.19 and manim-slides 5.6 instead: `pip install manim manim-slides`, plus a TeX install.
- **Part 2 must be dev-rendered at `-qm`, not `-ql`.** Its rapid 0.1 s column clips crash the manim-slides mux step at 15 fps (see Part II).

## Visual language

### Heat-map matrices, everywhere
Every matrix is a heat map in one shared colormap (`cmap_rgb`):
- **Inferno for v ≥ 0, a cool blue ramp for v < 0, black at 0.** All-positive heat data looks like plain inferno, and signed SVD factors stay readable. Never introduce a second colormap.
- **Values are normalized to [-1, 1]** before coloring (`norm_signed`). Each matrix has its own scale; this is about shape, not magnitude.
- **Σ is shown on a log scale.** σ/σ₁ from 1e-5 to 1 maps to [0, 1] (`sigma_display`). Otherwise everything past σ₁ is black.
- **Signed-sqrt display** (`sign(v)·sqrt|v|`) is for matrices whose entries span decades, like the Kronecker block X̃₀ ⊗ X̃₀. Without it they read as a black rectangle.
- **The operator F** (symmetric tridiagonal) is drawn literally: gray diagonal, white off-diagonals, black elsewhere (`f_image_at`). It reads as "a stencil", not data.
- **Outlines:**
  - Thin `GRAY_B` boxes (`outline()`) around every matrix.
  - A **white** outline around Σ.
  - **Yellow** for temporary emphasis (the r = 5 truncation highlight).
- **Names** sit above the matrices (`label_above`) in the equation rows. The transposed, tall layouts in Part 6 and Part 8 put names below instead.
- **Fixed palette for the basis vectors** (`MODE_COLORS = [BLUE_C, GREEN_C, PINK, TEAL_C, PURPLE_B]`). Reuse the same color for u_i everywhere it appears: column label, highlight box, curve, the arc in the least-squares split.
- **ROM comparisons:** FOM is white, ROM r = 2 ORANGE, r = 3 GREEN_C, r = 5 BLUE_C. On remade figures, linear is BLUE_C and quadratic is ORANGE.

### ImageMobject vs. cell grids
- **Static heat maps** use `heat_image()`: an `ImageMobject` with **nearest** resampling. It's cheap, and crisp at any size.
- **Anything whose entries fly, split, or transpose** uses `cell_grid()`: a VGroup of columns, each a VGroup of `Rectangle`s. Access entries as `grid[col][row]`.
  - Columns fly out of the bar into the snapshot matrix.
  - Entries of U_r fly to the plot as points.
  - Columns of X̃₁ᵀ and F̂ᵀ spread apart.
- **Swap an image for an identical-looking cell grid** (same corner, same cell size) right before an animation needs individual entries: `self.remove(img); self.add(cells)`. Nobody can see the swap.
- **Cells are drawn 1.01× oversized** with stroke 0, so no hairline seams show between them.

### Equations made of matrices
- **Equation rows** (X₁ = F X₀, U_rᵀ X₁ = U_rᵀ F U_r U_rᵀ X₀, and so on) are laid out by helpers: `hrow`, `cells_at`, `image_at`, `scaled_to`. They compute slot positions from cell sizes, so every matrix in a row shares one cell size and dimensions line up visibly. The 25 rows of X₁ match the 25 rows of F.
- **The "=" sign** goes at the midpoint of the gap between its neighbours, computed from their edges, not by `arrange`.
- **Transpose** is `Rotate(mob, PI, axis=[1, -1, 0])` on a **cell grid**, i.e. a 3D flip about the anti-diagonal. It is a real visual transpose: entries end up where they belong. Helpers: `flip()` and `transposed_cells()`. It does **not** work on ImageMobjects, which land in the wrong orientation; convert to cells first.
- **"Becomes" between matrix groups** uses `squash_into(src, tgt)`: animate the source stretching and moving into the target's box while fading to 0, and `FadeIn` the target. `FadeTransform` on a Group containing ImageMobjects raises `NotImplementedError` in `interpolate_color`.
- **Unknowns** are drawn as a blank (black) square in the right shape with a "?" in it. In Part 6 that's one "?" per column after the split.

### z-order
- **Outlines must be above animated cells.** Cells that fly in otherwise paint over the matrix outline and the bar's block lines. Use `set_z_index(3)` on outlines and lines.
- **Highlights above boxes:** yellow highlights z = 5, boxes z = 4. A highlight's edge must never vanish while the pieces under it fade.

## The math must be real

The animation is driven by actual computation, so every picture is honest.

- **Continuous bar.**
  - u_t = κ u_xx on [-5, 5] with u(±5) = 0, u(x, 0) = max(1 - x², 0), κ = 0.1, T = 10.
  - The bar is rendered from the **exact sine-series solution**, so any t is cheap and exact.
  - 300 fine strips are recolored by an updater on `t_tracker`.
- **Snapshots** come from an **explicit FD step** F = I + λ·tridiag(1, -2, 1) (λ ≈ 0.128, dt = 10/49) applied to the cell averages.
  - That makes **X₁ = F X₀ hold exactly**, which is the point of the slide.
  - It stays within 0.003 of the exact cell averages, so nothing visibly disagrees with the bar.
  - `snap_at(t)` interpolates between snapshots so the discretized bar can animate in time.
- **SVD of X₀** (25 × 49) with a fixed sign convention: the largest-magnitude entry of each U column is positive. Without it, curves flip sign arbitrarily between runs.
- **Reduced quantities** are all computed once at import: UR, X̃₀, X̃₁, F̂ = U_rᵀ F U_r, the column-wise Kronecker product.
- **ROMs** for r = 2, 3, 5 come from lstsq on the training window, then run to t = 50 (5×). The end errors (59 / 39 / 16 %) are real, so the narration can quote them.
- **Remade figures from other projects:** transcribe numbers from that project's logs (e.g. `einstein/output/sxs_log.txt`) into named constants with a comment saying where they came from. If the data needed for a figure isn't available, say so; don't fake a curve. If the visual you can build honestly differs from the original (e.g. "closest learned eigenvalue for each r" instead of the full r = 16 spectrum, whose values aren't logged), tell the user what changed.
- **Watch for claims the visuals contradict.** One example: the Einstein comparison video's overlay shows a 39 % ringdown error, so the narration must not say the ringdown waveform is "well predicted". Only its frequency is.

## Pacing and choreography (user preferences, learned through feedback)

- **Short presentation: speed beats completeness.**
  - The 10 s simulation plays in 5 s.
  - Repetitive builds are **one click**, starting slow and accelerating. Snapshot matrix: two columns one at a time (~1 s each), three at ~0.45 s, then the remaining 45 at 0.1 s each, with the bar stepping and the column flying in the same `play`.
- **Repeated "this becomes that" sequences overlap.** The five basis vectors are one click: `LaggedStart(*per_vector_successions, lag_ratio=0.45)`. Each `Succession` runs: highlight the column and enlarge its label (0.3 s), entries fly to points (0.8 s), draw the line, fade the highlight and shrink the label (0.4 s). Keep the "entries become points" visual; just make it fast.
- **English prose fades in all at once** (`FadeIn`): titles, captions, axis labels, legends, "Questions?". **Equations use `Write`.**
- **Captions are one line,** at `font_size=30`, `to_edge(DOWN, buff=0.4)`. If one wraps, shorten the wording; don't shrink the font.
- **Highlight then act, never both at once.** The r = 5 truncation runs: yellow boxes appear → cut-off parts fade (boxes stay intact above them) → yellow fades fast (0.3 s) → only then do the kept factors resize. Overlapping a fading outline with a resize looked glitchy and was flagged twice.
- **Avoid fan-shaped flights.** To fly a matrix into a slot where it will appear transposed, fly it **untransposed** to the slot's center, then `flip()` in place. Flying and rotating at once makes a fan.
- **Each click is one beat** that matches one sentence of narration. Narration lives in `opinf.md` and is keyed to click boundaries.

## Embedding videos and figures

- **manim can't play video.** Extract frames (`ffmpeg -i in.mp4 -vf fps=30 dir/%04d.jpg`) and play them with `FramePlayer`: an `ImageMobject` whose updater swaps `pixel_array` from the frame list, driven by a `ValueTracker` animated linearly over the clip's duration.
- **Asset paths are relative to the script** (`Path(__file__).resolve().parent / "assets"`), so the scene renders from any cwd and the folder can be copied.
- **Prefer manim remakes of plots over PNGs.** They match the deck's black background and typography, and they can be revealed in steps.
  - Log axes: `Axes(y_axis_config={"scaling": LogBase(custom_labels=True)})`, where y_range is in **exponents**.
  - Data lines: `set_points_as_corners`, never `set_points_smoothly`. Smoothing overshoots, e.g. dips below zero, or invents bumps.
  - Blow-ups (inf/NaN results) show as arrows off the top of the plot, with a label.
  - Choose ranges so the point of the plot is visible. Zooming the eigenvalue plot to ±0.01 made the "within 2 %" scatter look far from the star; a wider range showing the origin makes the cluster-on-target obvious.
  - If an axis would cut through the data, flip the variable's sign or the axis side instead (decay rate -Re λ > 0 keeps the y-axis on the left edge).

---

# Part II: general manim and manim-slides technique

## Environment and layout
- The shared venv is at the repo root, `manim/venv/`. From a project subfolder, call `../venv/bin/manim`.
- **manim writes `media/` and `slides/` relative to the cwd.** Always `cd` into the project folder first.
- Versions: manim CE 0.19.0, manim-slides 5.6.0.
- Scene scripts should avoid cwd-relative file paths; use `Path(__file__)` for assets.
- `config.frame_width` does not follow `frame_height`; set both explicitly.

## Rendering
- **Always `--disable_caching`.** Cache hashing gets progressively slower in long scenes.
- **Dev at `-ql`/`-qm`; deliverables at `-qh --fps 30` (1080p30).** Small text at 720p looks bad when a browser upscales it full screen.
- **Render scenes sequentially.** Parallel renders share the TeX cache and hit `FileNotFoundError` on `media/Tex/*.svg`.
- **A crashed render can hang forever** (sleeping, 0 % CPU). Use a wrapper that polls the log for `Traceback` and kills the process:
  ```bash
  ../venv/bin/manim $Q --disable_caching file.py $sc < /dev/null > $log 2>&1 &
  P=$!; while ps -p $P >/dev/null; do grep -q Traceback $log && { kill $P; echo CRASH; break; }; sleep 2; done
  ```
- macOS has no `timeout`. For long renders, poll in the foreground: `while ps -p $PID; do sleep 5; done`.
- **Babysit long renders.** A `nohup`'d render that nothing is polling gets CPU-throttled. Keep re-issuing a foreground poll until it exits, and `tail -c 300 log` to confirm frames are advancing.
- **Gate expensive counts behind an env var** (e.g. `MANIM_GRID_N`) and iterate small. Lower per-object cost for anything repeated hundreds of times (`Dot3D(resolution=(3,3))`).

## manim-slides
- Subclass `Slide` / `ThreeDSlide` and set `skip_reversing = True`; reversed segments can crash ffmpeg on complex content.
- `self.next_slide()` marks a click. It adds **no pause** to the exported video. If two beats must read as separate in a linear playback, add `self.wait(...)` at the end of the first.
- A plain `manim` render of a Slide class writes both the mp4 and `slides/<Scene>.json`; `manim-slides convert` reads the json.
- **The deliverable for a live talk is** `manim-slides convert S1 S2 ... out.html --to html --one-file --offline`: one self-contained file, arrow keys to advance. The flat mp4 is for review only. Listing several scenes concatenates them into one deck.
- **pyav mux crash** (`ValueError: [Errno 22]`) when concatenating many tiny clips at 15 fps, because 0.1 s clips round to 1–2 frames. It doesn't happen at 30/60 fps. Dev-render such scenes at `-qm`; don't restructure the animation to dodge it. The raw mp4 under `media/videos/...` survives even when the concat fails.

## Checkpoint workflow and stitching
- **Build long videos as independent checkpoint classes** (`Part1…PartN`). Each has a `setup_partN()` that rebuilds the previous part's final frame so it renders alone. A later part may subclass the earlier one to reuse helpers (`Part5Reduce(Part4Basis)`), but only overrides `construct`.
- **Get each checkpoint approved. Don't stitch until told.**
- **When stitching:** don't call the setups. Reuse the live `self.*` state. Write small `transition_X_to_Y` deltas, keep a `next_slide()` at each seam, tune each part's last animation to land exactly on the next part's starting state, and check frames on both sides of every seam.

## Animation mechanics and bugs
- **Targets of not-yet-started animations are visible.** `Scene.play` adds every animation's mobject at the start. Inside a `LaggedStart`/`Succession`, a `TransformFromCopy(src, target)` that hasn't begun shows `target` **at its final position** from frame 1.
  - Fix: animate in-place copies of the source (`fl = src.copy(); Transform(fl, target.copy())`). A copy sitting on its source is invisible. Swap in the real targets after the play.
- **`.animate` computes its target when it's built,** not when it runs. Two `.animate.scale` steps on one mobject inside a `Succession` compound wrongly. Use `ScaleInPlace` / `ApplyMethod`, which compute their target in `begin()`.
- **Don't animate a child and its ancestor in the same `play`.** `group.animate.move_to(...)` snapshots the child too and overrides its `FadeOut`. Sequence them.
- **`FadeOut` doesn't detach nested children** from their parent group. They stay invisible but keep costing render time. Remove them explicitly.
- **`TransformFromCopy` + adding the target to a group already in the scene** leaves dual membership; a later `FadeOut(group)` leaves a full-opacity ghost. After `group.add(child)` on an on-screen group, call `self.add(group)` to consolidate.
- **`self.add()` makes a mobject visible immediately.** Don't build or add something early if another `play` renders before its `FadeIn`: it flashes, then flickers. Construct it right before its own reveal. Don't pre-set opacity 0 either: `FadeIn` would then animate from 0 to 0.
- **Don't dim composites with `set_opacity`.** It fills stroke-only arcs and circles. Set stroke and fill opacity separately (`set_stroke(opacity=)`, `set_fill(opacity=)`).
- **Multi-part live labels:** use one updater on the outermost group that updates everything, not separate updaters on parent and children (their order isn't guaranteed, so pieces detach).
- **Animating content moving under an updater:** `Create`/`FadeIn`/`Transform` freeze a copy at `begin()`. Reveal moving content with a ValueTracker-driven updater (`pointwise_become_partial`). Never put a pointless `VMobject()` in an animated group if it gains points later; give placeholders degenerate points up front.
- **`DashedVMobject` has no start or end,** so `put_start_and_end_on` throws. Keep a solid `Arrow` as the source of truth and swap the display.
- **Axis tip size** is set with `tip_height`/`tip_width` in `axis_config`; `tip_length` is silently ignored.
- **Align grids to axes with `axes.c2p(mid)`,** never `axes.get_center()`. Tick labels skew the bounding box.
- **`MathTex` pieces compile separately,** so splitting `\begin{bmatrix}` across arguments fails. Use `Matrix([...])`, which gives `get_columns()` / `get_entries()` too.
- **Don't trust `get_fill_opacity()` on fresh Tex;** render a frame and check pixels.
- **Small `Text` kerning is bad** (Pango rounds glyph positions). Render at 8× and scale down; `WRTG316/crisp_text.py` is a drop-in replacement. Tex/MathTex are unaffected.
- **Smooth curves overshoot** (`set_points_smoothly`). Use corners for data.
- **Docstrings containing `\tilde`/`\hat`** trigger invalid-escape warnings. Write plain text there, or use raw strings.

## 3D (`ThreeDScene`)
- `z_index` does nothing in 3D. Paint order follows `shade_in_3d`: `False` paints on top, `True` is depth-sorted. To make a surface and points occlude each other, call `set_shade_in_3d(True)` on the surface.
- **Rotating a group whose membership changes:** capture the pivot once (`self._pivot = group.get_center().copy()`) and pass `about_point=` every time. Add `self.wait(0.15)` after a linear spin so the clip doesn't end on its fastest frame.
- **The camera rotation matrix isn't updated until the next `play`/`wait`** after `set_camera_orientation`. Call `self.wait(0.1)` before using `get_rotation_matrix()` or `project_point()`.
- **Fixed-in-frame mobjects lose that status** when glyphs regenerate (`DecimalNumber.set_value`). Re-`fix` after every such call.
- **Build children at a neutral orientation,** group them, then apply the accumulated rotation to the whole assembly.
- **Calibrating size under a tilted camera:** render at 2× frame size (with 2× pixels) and measure overflow numerically.

## 3Blue1Brown-style linear algebra (`Recitation_2`)
- Read `manim/scene/vector_space_scene.py` (`LinearTransformationScene`) before hand-rolling anything.
- **Never `ApplyMatrix` an arrow;** it skews the tip. Compute the new endpoint and use `arrow.animate.put_start_and_end_on(origin, new_end)`. The grid itself *should* distort under `ApplyMatrix`.
- **Classic grid:** `NumberPlane` with BLUE_D background lines, GRAY faded lines, `faded_line_ratio=2` (giving 4 sub-boxes), and isotropic lengths.
- **Static gray copy plus moving blue grid:** recolor and show **both** line tiers on the backdrop.
- **Subspace lines reach the panel edge:** reach = h / max|d_i|. **Plane patches** are built from the true plane-cube intersection polygon (`plane_box_polygon`), not a scaled parallelogram.
- **Check demo points numerically.** Make sure `A @ p` lands inside the destination window.
- **Vocabulary:**
  - "map over" = TransformFromCopy into the other panel.
  - "pulse" = Indicate.
  - "morph" = animate in place, never fade and recreate.
  - "mathy cap" = `\mathcal{U}`.
  - "look at Aᵀ" = swap the domain and codomain panels.
  - "suggest orthogonality" = two colored subspaces in one panel.
- **Layout-stable equation building:** pick the position once, chain `next_to` off fixed anchors, and replace parts in place. Never re-center the whole equation every click.

## Verification workflow
1. Change the code, then dev-render with `--disable_caching` at low quality.
2. Build an ffmpeg contact sheet (`-vf "fps=2,scale=427:-1,tile=4x3"`) to see a whole clip at once. Then pull exact frames (`-ss T` / `-sseof -T`) for specific claims. Check the **last frame** of every slide for text overflow and wrapping.
3. For "is it clipped / is it the right color", measure pixels with numpy/PIL rather than eyeballing. Isolate the region first.
4. When the cause is ambiguous, print the actual numbers in the scene, grep the log, then remove the prints.
5. Rebuild the review HTML of **all** checkpoints and `open` it, so the user can click through in context.
6. Re-check the production render too; low fps can behave differently.

---

# Part III: working with this user

- **Feedback is a terse numbered list** of precise visual bugs. Act on it directly; no clarifying questions. Find the root cause in the code (a formula, a hidden tier, an ordering problem). Don't nudge numbers until it looks right.
- **They watch the exported video,** not just click through. Distinct beats need perceptible gaps, and glitches lasting a few frames (an outline edge vanishing during a fade) get noticed.
- **Consistency across checkpoints is a real requirement.** Same axes, sizes, colors, and cell sizes for "the same" object across parts.
- **They favor speed and economy for short talks.** One click per idea, overlapping repetitive animation, accelerating builds. Prose fades in; math writes.
- **Narration:** they ask for scripts keyed to clicks (about 90 s per section) and then edit them in their spec file (`opinf.md`). Use their version as the source of truth.
- **Deliverables:** the one-file offline HTML deck, at 1080p30 for anything they'll present. Low-res checkpoint HTMLs are for review.
- **Be honest about data.** State what's real, what's transcribed, what was substituted, and what couldn't be done (e.g. a blocked data download), and why.
- **When asked, fold the session's lessons back into the notes files** (this file and `CLAUDE.md`).
