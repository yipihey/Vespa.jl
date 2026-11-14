# BlockAMR zoom movies

Seamless zoom-and-play movies of a BlockAMR run: every AMR level keeps its own
projection layers and its own clock, and the browser player composites them at
whatever zoom and time you ask for. (The fixed-level PNG movies of the 2-D/MHD
line, `src/movie.jl`, are a separate product.)

## Writing

```julia
mv = ZoomMovie(; temp_fac = (γ - 1) * (length_units / time_units)^2 * 1.21148e-8, fh = 0.76)
w  = ZoomMovieWriter("/scratch/run/movie", mv, hier; eps_gas = 0.01, eps_dm = 0.05)
BlockAMR.ZOOMMOVIE[] = mv
zoommovie_keyframe!(w, hier)                    # first frame
for step in 1:nsteps
    mv.root = step
    zoommovie_mark!(w; a)                       # optional: expansion factor for the time readout
    advance_hierarchy!(hier; ...)               # every level substep is examined
    # after a root regrid!:  zoommovie_regrid!(w, hier)
    zoommovie_dm!(w, hier, parts; mass_code)    # after the particles moved
    step % 10 == 0 && flush(w)                  # makes the movie readable mid-run
end
zoommovie_sync!(w, hier); close(w)
```

`blockamr_cicass.jl` does this with `BAM_ZOOMMOVIE=<dir>` (and `BAM_ZOOMMOVIE_EPS`,
`BAM_ZOOMMOVIE_EPS_DM`, `BAM_ZOOMMOVIE_MSTEP`).
`examples/zoommovie_demo.jl <dir>` writes a small self-contained demo.

What is written is decided by an error budget on what a viewer can see: the
composited column at any zoom stays within `eps_gas` (1 %) for the gas moments
and temperatures and `eps_dm` (5 %) for the dark matter. A footprint (one
B×B-pixel block column on one level) is examined at every substep of its level
and a plane is rewritten only when a pixel leaves its tolerance. An exclusive
layer buried under finer material gets a tolerance scaled to the smallest
column above it, so it costs almost nothing. `mstep` spaces the writes of one
footprint, but structural changes and anything more than `burst` tolerances
off are written at once. `zoommovie_stream_error(dir, mv)` measures the
composite error of the stream against the live layers.

Channels: gas `∫ρⁿ dl` and `∫ρⁿ T dl` (n = 1, 2, 3; the player divides to get
the ρⁿ-weighted temperature in Kelvin) and dark matter `∫ρ_dmⁿ dl` (NGP on the
finest level covering each particle). Values are code density × box length.

## Watching

No installation: the player is the single file `index.html` in the movie folder.

* On the machine that has the files: open `index.html` in a browser, press
  "Open a movie folder…" and pick the folder. Nothing is uploaded.
* Remotely: `python3 -m http.server 8000 -d <dir>` (plus an ssh port forward)
  and open `http://localhost:8000/`. Any static web server works; one that
  honours HTTP range requests avoids downloading whole segments.

Mouse wheel zooms about the cursor, drag pans, double-click zooms in, space
plays, `f` centres on the deepest refinement, `r` shows the whole box. "levels ≥"
drops the projection layers of the coarse levels, i.e. the far-field column in
front of and behind the zoom region. "reload" re-reads a movie that a running
simulation is still appending to.

URL parameters for scripted views: `t` (0–1), `q` (quantity index), `axis`
(1–3), `x`, `y` (box fractions), `zoom`, `lmin`, `cmap`, `lo`, `hi`, `find`.

## Format (v1)

`manifest.json`, `index.bin` (48-byte records), `chunks.bin` and `seg_NNNNN.bin`
(zlib-deflated chunks of records, inflated by the browser's own
`DecompressionStream`); the layout and the record codec are documented at the
top of `src/zoommovie_writer.jl`. Codes are log₂ values at 1/1024 octave;
planes are delta-coded against the footprint's previous record with a keyframe
every 32 records; gas temperatures are stored as T = W/D.
