# Character pipeline

How a `<name>.void.toml` becomes a `.vchar`: a Blender extension (`tools/blender/void_engine/`)
that preps, bakes and exports a rigged character, and a Rust pipeline (`src/character/build/`)
that packs, masks and finishes it. Runtime format and in-engine behaviour are in
docs/character-spec.md; this is the offline build. Every path in a config is relative to the
config file itself (`config.path`/`Config::path`).

## 1. Overview

```
Blender (void_engine extension, per `void char build`'s "export" stage)
  prep -> hooks -> bake -> prep -> export   ->  [blend] work/manifest.json + data.bin (+ baked/)

Rust (src/character/build)
  pack    (pack_cached)   -> [blend] pack (or straight to [blend] out) + tex/*.vtex, tex/.cache/
  masks   (Masks::apply)  -> [blend] masks (or straight to [blend] out)
  rough   (Blender `rough` + add_roughness) -> [blend] out
```

- **export** (Blender): `prep.run` (scene fixes: wardrobe/hair visibility and tagging, carry
  keys, alpha links), the config's `hooks` scripts, `bake.run` (colour/AO/overlay, each
  cached), `prep.run` again (baking can leave meshes hidden), then `character.run` (rest-face,
  skeleton, geometry, morphs) writing `manifest.json` + `data.bin` under `[blend] work`.
- **pack** (`pack_cached`): the manifest/data pair becomes a `VChar` — quantised vertices,
  BC7/BC5/BC4 textures — saved as a v3 `.vchar` (its own file plus content-addressed
  `tex/<fnv64 of the .vtex bytes>.vtex` files) to `[blend] pack`, or directly to `[blend] out`
  when there's neither a `[masks]` section nor a rough stage. Per-texture encodes are skipped
  and reloaded from `tex/.cache/<hash of source+settings>` when their source file, UV-island
  padding and encode flags haven't changed.
- **masks** (`Masks::apply`, Rust, no Blender): split / stray / cover on the packed file's
  triangles (docs below). Skipped entirely when `[masks]` is absent (`Masks::is_empty`), and
  also skipped at build time when the packed file's hash and the `[masks]` section (plus
  `MASKS_REV`) match the key stored beside `[blend] masks` (or `out`) from the last run.
  Writes to `[blend] masks` when a rough stage follows, else straight to `[blend] out`.
- **rough**: Blender's `rough` command is spawned in the background *before* export or pack
  even start (it only reads the blend, so nothing blocks it) and writes `rough.json` +
  `img/` to `[blend] rough`. Once the masks (or pack) stage finishes, `add_roughness` reads
  that JSON, builds a shared BC4 roughness texture per distinct source (cached the same way
  as pack's own textures), and writes the final `[blend] out`. Skipped entirely — the
  previous stage's output *is* `out` — when `[blend] rough` is absent.

### `Config::paths` (which file each stage writes)

| `[masks]` present | `[blend] rough` present | `packed` (pack writes) | `masked` (masks writes) | `rough` reads/writes |
|---|---|---|---|---|
| no  | no  | `out`             | = `packed` (`out`)      | — |
| no  | yes | `[blend] pack`    | = `packed`              | reads `masked`, writes `out` |
| yes | no  | `[blend] pack`    | `out`                   | — |
| yes | yes | `[blend] pack`    | `[blend] masks` (required; error if unset) | reads `masked`, writes `out` |

`[blend] pack` must still be set in the config even in the first row, where it's never used.

### Caching, in order

| stage | cache key | what's skipped |
|---|---|---|
| bake (colour/AO) | `Fingerprint`: bake module source, the `[bake.*]` section, material node graphs (incl. image files' size/mtime), mesh verts/UVs/normals, Blender version | reloads the PNG instead of re-baking; a bake that wrote nothing is remembered too (`<png>.empty`) |
| pack textures | `PACK_TEX_VERSION` + job key (paths, budget, cutout/eye flags) + source file size/mtime + padded UV islands | reloads the `.vtex` from `tex/.cache/<key>` instead of re-encoding |
| masks | packed file's FNV-64 + `MASKS_REV` + the `[masks]` section (`{:?}`) | skips `Masks::apply` and reuses the masked file whole |
| rough textures | same mechanism as pack textures, keyed on the roughness spec | reloads instead of re-rendering/re-encoding |

The Blender `export` stage itself and `pack_cached`'s manifest/geometry read are **not**
cached — only bakes and texture encodes are. `--from <stage>` (`export`/`pack`/`masks`/`rough`)
resumes the pipeline from there, trusting everything before it (e.g. `--from masks` after
hand-editing `[masks]`, without re-exporting or re-packing).

## 2. Running it

```
void char build <char.void.toml> [--from export|pack|masks|rough] [--clips]
void char masks <char.void.toml> [<in.vchar> <out.vchar>]
```

`char build` runs the pipeline above; with `--clips`, the config's `[clips]` script is also
run in Blender in the background (alongside export/rough) and waited on at the end. `char
masks` runs just the masks stage, by default between the config's own `packed`/`masked`
(`Config::paths`), or between the two files given.

Build the binary first:

```
cargo build --release --features character-pack --bin void
```

Blender itself is found as: the `BLENDER` env var, else `[blend] blender` in the config, else
`blender` on PATH (`Config::blender`). The CLI script Blender runs is
`tools/blender/void_engine/cli.py`, found beside the crate unless `VOID_BLENDER_CLI`
overrides it.

### The Blender CLI

Without installing the extension:

```
blender -b <char>.blend -P tools/blender/void_engine/cli.py -- <command> <char.void.toml> [...]
```

Once installed (`blender -c void --help` lists these too):

```
blender -c void <command> <char.void.toml> [...]
```

Each command opens the config's `[blend] file` first unless it's already loaded. Commands:

- `export <cfg>` — prep, hooks, bakes, prep, export -> `[blend] work`.
- `rough <cfg>` — prep, then roughness sources -> `[blend] rough` (errors if the config has no
  `[blend] rough`).
- `clips <cfg> [out]` — prep, then runs the `[clips] script` with `-- <out>` (the config's
  `[clips] out` by default).
- `prep <cfg>` — just the scene fixes, nothing written (for checking prep's log).
- `retarget <cfg> <in.fbx> <out.vclip> <name> [preview_dir]` — retargets a Mixamo-style FBX
  clip onto `[export] rig` using the `[retarget] preset`, writes a `.vclip`. The input can also be
  a `.motion.npz` (a captured motion under the same names, e.g. from video; `retarget.Motion`
  has the layout). Env vars:
  `VCX_INPLACE=1` strips hip travel and records a loop `speed`; `VCX_PSTEP=n` renders a preview
  frame every *n* frames into `preview_dir`; `VCX_DEBUG=n` prints *n* frames' joint positions.

## 3. Extension install and the "Void" panel

```
blender -b -P tools/blender/install.py
```

Writes `blender_manifest.toml` plus a generated thin-loader `__init__.py` into Blender's
`user_default` extensions repo; the loader only inserts this checkout's `tools/blender` onto
`sys.path` and imports `void_engine` from there, so edits in the repo take effect the next time
Blender starts — no reinstall. It then refreshes the repo, enables
`bl_ext.user_default.void_engine`, and saves user prefs.

Once enabled, the 3D view's sidebar gets a "Void" tab (`VOID_PT_character`). It shows a config
file picker (falls back to a `*.void.toml` beside the open blend whose own `[blend] file`
points back at it), a **Build** button with a "From" dropdown (Changed/Export/Pack/Masks/
Rough, i.e. `--from`), and a grid of **Export** / **Rough** / **Clips** / **Check Prep**
buttons. Build runs the `void` binary (`VOID_BIN` env, else `target/release/void[.exe]` in
this checkout, else `void` on PATH — error if none found); the others run
`blender -b <blend> -P cli.py -- <command> <cfg>` directly. Either way the dirty file is
saved first and the job runs in a **separate background Blender process**, so the running
pipeline never touches the open scene. Output streams to a temp log file
(`%TEMP%/void_<job>.log`), the panel redraws every 0.5 s while it runs and shows the last 14
lines; a Stop button kills the job, Open Log opens the full file.

## 4. Config reference

### `[blend]` (required)

| key | default | meaning |
|---|---|---|
| `file` | — | the `.blend` |
| `work` | `"export"` | export folder (manifest.json + data.bin + baked/) |
| `rough` | none | roughness sources folder; absent = no rough stage |
| `pack` | — | packed `.vchar` path (always required; see the paths table) |
| `masks` | none | masked `.vchar` path; required only when `[masks]` and `rough` are both present |
| `out` | — | final `.vchar` |
| `blender` | PATH's `blender` | the Blender to run (`BLENDER` env overrides) |

### `[pack]` (optional)

| key | default | meaning |
|---|---|---|
| `scale` | `1.0` | multiplies every material's texture budget (0.5 = quarter VRAM) |

### `[prep]`

| key | meaning |
|---|---|
| `exclude` | view-layer collection names excluded (rig widgets) |

- `[[prep.wardrobe]]`: `collection`, `tag` (template with `{item}`/`{piece}`/`{outer}`),
  `outer_suffix`, `outer_tag`. Every child collection of `collection` is a wardrobe item; its
  meshes show (or, if any texture they use is missing on disk, all hide instead) and their
  materials get named `"<tag> | <material>"`. `{piece}` is the deepest collection/object name
  under the item, cleaned by `[prep.names]`; `{outer}` is `outer_tag` when the piece sits under
  a collection ending in `outer_suffix`.
- `[prep.names]`: `strip_prefix` (list), `split` (string, keep the part after its last
  occurrence), `strip_suffix` (list) — cleans a raw Blender name into a piece name.
- `[[prep.carry_keys]]`: `key`, `from` (body mesh), `collections`, `near` (default `0.018`),
  `far` (default `0.06`) — gives a body shape key to every visible mesh in `collections`,
  each vertex following its nearest skin point and fading out between `near` and `far`
  (fractions of the body's height).
- `[[prep.hair]]`: `collection`, `tag` (optional, `{style}`/`{material}`), `style_prefix`,
  `default_style` (default `"Default"`), `keep` (list of material-name prefixes left alone).
  With `tag`, each child collection is a style (one with missing textures stays hidden);
  without it every mesh in `collection` just shows.
- `[[prep.alpha_link]]`: `material`, `image` (substring), `not` (optional excluding substring)
  — relinks a material's Alpha input to the Color output of the one `TEX_IMAGE` node whose
  image name matches.

### `hooks` (top level)

A list of script paths, run (via `runpy`) after the first prep pass and before the bakes,
during the `export` command only.

### `[bake]`

- `[bake.colour]`: `materials` (name-prefix list), `active` (object made active for the bake),
  `size` (default `2048`, used only when there's no source image), `samples` (default `1`),
  `margin` (default `16`), `device` (default `"GPU"`). Bakes each matching material's final
  base colour (after its whole node graph) to one image and wires it in as the material's only
  colour image.
- `[[bake.ao]]`: `mesh`, `name` (default `"baked_AO"`), `pose` (dict of rig prop -> value while
  baking), `distance` (default `0.025`), `samples` (default `64`), `floor` (dict material ->
  darkest value), `tint` (dict material -> `[r, g, b]`), `device` (default `"GPU"`). Bakes
  ambient occlusion over one posed mesh and multiplies it into the `floor` materials' colour.
- `[[bake.overlay]]`: `image` (an already-baked image's name), `overlay` (path), `mask` (path),
  `suffix` (default `"_overlay"`), `env` (an env var; skipped when it's `"0"`). Paints `overlay`
  over `image` inside `mask`'s red channel, writing `<bake><suffix>.png`.

### `[export]` (required: `rig`)

| key | default | meaning |
|---|---|---|
| `rig` | — | the armature whose deform bones export |
| `skip_materials` | `[]` | materials containing any of these are left out |
| `skip_objects` | `[]` | objects containing any of these stay out |
| `zero_props` | `[]` | rig-prop prefixes zeroed for the rest geometry |
| `morphs` | `[]` | rig props, each baked at 1.0 as a morph |
| `strip` | `[]` | substrings removed from a prop name for its morph's name |
| `mixes` | none | a JSON file `{ "<morph>": { "<rig prop>": weight, ... } }`; each entry baked as one morph with all its props set at once (a missing prop is reported and skipped) |
| `shape_keys` | none | `{ mesh, prefixes }` — matching shape keys (on `mesh`, and same-named ones on other exported meshes) baked as morphs too |
| `remove_modifiers` | `[]` | modifier types removed before export (the blend isn't saved) |
| `unweighted` | `{bone: first bone}` | `{ bone, objects }` — where unweighted vertices ride, by object-name substring, else `bone` |
| `drop_unused` | `false` | drop vertices no triangle uses |
| `cutout` | DAZ default (Hair/Eyelash/Eyebrow/Lashes/Brow) | name substrings -> alpha-tested cards |
| `budgets` | `[]` | `[{ size, match }]`, first match (by name substring) wins |
| `budget` | `1024` | texture budget (long side, texels) with no `budgets` match |
| `colors` | `{}` | dict of name-prefix -> flat `[r,g,b,a]`, overriding the BSDF's own colour |

- `[export.rest_face]`: `mesh`, `props` (dict rig-prop -> fallback value), `blink` (a morph
  name closed from the *resting* eyes instead of the neutral face). Each value is read from
  the blend as currently saved when there is one, the config's number otherwise.
  `[[export.rest_face.keys]]`: `keys`, `value`, `blink` (bool). `[[export.rest_face.bones]]`:
  `bones`, `value`, `unlimit` (constraints muted while the rest value is forced).
- `[export.skeleton]`: `drop` (bone names, with everything under them), `fold` (bone names,
  folding everything under them onto themselves), `drop_prefix` (name-prefix list), `parent`
  (dict bone -> re-parent target, for bones the rig drives by constraint rather than hierarchy).
- `[export.cull]`: `mesh`, `skin` (material substrings to cut), `keep` (exceptions), `cover`
  (object-name substrings that hide it), `unless` (cover that doesn't count — clothes that come
  off), `reach` (default `0.08`), `facing` (default `0.3`). Cuts skin triangles always hidden
  under clothes so bending can't poke them through.

### `[rough]`

| key | default | meaning |
|---|---|---|
| `keep_unused` | the config's own wardrobe/hair tag prefixes | material-name prefixes kept even with 0 users |

### `[retarget]`

| key | default | meaning |
|---|---|---|
| `preset` | `"mhx"` | a name in `tools/blender/void_engine/presets/` or a `.json` path relative to the config |

### `[clips]`

| key | meaning |
|---|---|
| `script` | the procedural-clips Python script (relative to the config) |
| `out` | the `.vclip` output folder (relative to the config) |

### `[[masks.split]]`

`material`, `bones`, `min_weight`, `suffix` — triangles of `material` with **any** corner
weighted `>= min_weight` on `bones` move to a new material `"<material><suffix>"`.

### `[[masks.stray]]`

`material`, `bones`, `min_weight` — triangles of `material` with **every** corner weighted
`>= min_weight` on `bones` are dropped.

### `[masks.cover]`

| key | default | meaning |
|---|---|---|
| `skin` | — | skin materials checked |
| `garments` | `[]` | garment material names covering it |
| `garment_tags` | none | `{ prefix, words }` — finds garments by tag instead: `"<prefix><item> \| <piece> \| ..."` where `piece` (case-insensitively) contains one of `words`, or with no `words` every piece |
| `except` | `[]` | garment materials containing one of these never cover (flowing cloth, sheer or open pieces, a skirt she's seen up); a garment left with none is dropped |
| `reach` | — | how close (m) the garment must be, all round |
| `open_min` | — | fewest corners an open-edge loop needs to count as an opening (not a sliver) |
| `opening` | `0.08` | kept clear (m) of those openings |

A skin triangle moves to `"<skin> under <garment>[,<garment>...]"` when all three corners are
covered: level rays out from the corner, in `DIRS` (16) directions, all hit a garment within
`reach`, facing outward, and the corner is at least `opening` from any opening. A garment
with a cut-out material (`MAT_CUTOUT`: lace, mesh) never covers: the skin would show through
its holes as holes. At most 64 garments.

## 5. Notes

- **Bake caching keys on inputs, not outputs.** GPU (Cycles) bakes are not bit-exact run to
  run, especially at UV-island seams, so comparing a fresh bake's pixels to the old PNG would
  almost always say "changed". `Fingerprint` instead hashes everything the bake *reads* (its
  own module source, the config section, the full material node graph including every linked
  image's file stat, and the mesh's verts/UVs/normals) and reuses the PNG whenever that hash
  repeats — correctness without ever comparing pixels.
- **Dependency cycles jitter.** A blend with a cyclic dependency in its rig (e.g. spline IK
  feeding back into itself) can export with sub-millimetre differences between otherwise
  identical runs: Blender's depsgraph resolves such cycles iteratively, and the small
  per-run float drift in that solve shows up in the exported rest pose and vertex positions.
  It's below anything visible, but it does mean a byte-identical re-export isn't guaranteed
  for these rigs even with nothing changed.
