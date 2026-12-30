# FIRST REBUILT welded field

The local scene uses FIRST's **welded perimeter**. FIRST publishes two
perimeter variants. The AndyMark field has different dimensions and tag
locations. See the [official field assets](https://www.firstinspires.org/resources/library/frc/playing-field)
and [FE-2026 revision B drawings](https://firstfrc.blob.core.windows.net/frc2026/FieldAssets/2026-field-dimension-dwgs.pdf)
sheets 2–6 and 11.

## Running locally

Set `FRC_FIELD=official` before starting Python to require the CAD cache.
The default `auto` selects it when present and warns before falling back to
the older field. `FRC_FIELD=legacy` explicitly selects that older geometry.
This selects geometry for newly built scenes. Existing USD training templates
retain the field and mechanisms they were exported with.

```powershell
$env:FRC_FIELD = 'official'
python run_sim.py --max-fuel 504
```

[Stage E](STAGE_E.md#run-a-new-match) requires the full CAD cache described
below. After converting it, switch back to the Isaac environment. On a fresh
checkout, build the shared template with the filename below. Preserve any
existing templates and checkpoints before building.

```powershell
python scripts/rl/export_env_template.py --max-fuel 504 --out assets/rl/env_template_contact_v8.usd
Get-FileHash assets/rl/env_template_contact_v8.usd -Algorithm SHA256
```

The Stage E launcher checks the template SHA-256 against
`1d9673dfbc1b7e0198a5417c2fd352405c3a350bdfb4fa854556e92807794879`.
The v15 contact settings apply at runtime to this v8 base scene.

## Rebuilding the local cache

The original [STEP file](https://firstfrc.blob.core.windows.net/frc2026/FieldAssets/FE-2026-rev-rebuilt-playing-field.step)
and its derived mesh are local build inputs and products. The cache lives at
`assets/rl/first_2026_welded.npz`, outside version control. The importer
checks the STEP digest before it opens the assembly. Its expected SHA-256 is
`2ad90e42f2c2db0fab5b22bb65aa0851089e414d568d4ebd127624fa230c7671`.

Use a separate Python 3.11 environment for the one-time conversion. Isaac
only needs NumPy to read the result.

```powershell
python -m pip install numpy cadquery-ocp-novtk==7.9.3.1.1 opencv-python-headless==4.11.0.86
python tools/import_first_field.py --download
```

For an offline build replace `--download` with `--step path/to/field.step`.
The default `--full-hardware` renders small hardware and the buried BUMP and
counter parts. Use `--no-full-hardware` for a smaller mesh. Rebuilding replaces
the cache only after the importer validates the new output.

## What matches, and what remains approximate

- The importer expands the nested STEP assembly transforms in millimetres.
  It maps `(X,Y,Z)` to Isaac `(Y,-X,Z)/1000`. The origin is the carpet
  center. Positive Isaac Y faces red and positive X faces the scoring table.
  The field, collision mesh, planner obstacles and FUEL positions share this
  transform. The path planner projects part bounding boxes to a grid for a
  compact robot. Each cell is blocked if the circular footprint would
  touch an obstacle anywhere in the cell. BUMPS are traversable. TRENCH
  supports and leveling mounts remain obstacles.
- The full local cache contains 4,232,236 visual triangles and 3,346,792
  static collision triangles. Both builds use a 0.7 mm linear tessellation
  setting. Wheel contacts use the two exposed GE-26101 plastic panels
  per BUMP. Ribs, rivets and other BUMP hardware remain visible. Treating
  all the overlapping internal surfaces as colliders stalled the PhysX
  step at the crest. The revised field completed the eight-preload drive
  and loaded crossing tests with discrete 240 Hz chassis contacts. Tape and vinyl are
  visual layers. Field hardware, including the
  net and OUTPOST doors, stays rigid. Material reflectance and transparency
  lack camera calibration.
- The optional smaller build contains 980,492 visual and 941,832 collision
  triangles. It omits parts under 75 mm in their longest local dimension,
  the buried BUMP structure and internal motor and gear models.
- FE-2026 sheet 3 gives 651.22 by 317.69 in to the welded borders. The HUB
  centers are at Y = ±3.6449 m. Sheet 4 gives a 41.73 in inside opening
  across flats at 72 in above carpet. The simulated scoring event uses
  downward entry and passage through the funnel throat, ahead of the CAD
  counter rollers. Internal transport and the four returns remain modeled.
- The importer uses the CAD diffuser panels for both HUBs and places 32
  AprilTags on the CAD vinyl faces. The 6.5 in black squares follow
  [FIRST's AprilTag guide](https://firstfrc.blob.core.windows.net/frc2026/FieldAssets/2026-apriltag-images-user-guide.pdf).
  The 36h11 patterns use OpenCV IDs 1–32 rotated 180 degrees to match
  the printed guide. All 32 patterns were compared against the guide
  during local validation. The ink has a 0.15 mm rendering offset.
  A correct tag pattern alone cannot guarantee detection at a policy's
  resolution or exposure.
- The STEP supplies 456 FUEL centers. Indices 0–359 are neutral, 360–407
  are in the DEPOTS and 456–503 are in the OUTPOST chutes. The remaining
  48 potential preloads at indices 408–455 extend the neutral grid at
  six-inch spacing. A single robot taking eight leaves 400 neutral balls.
  [The game manual](https://firstfrc.blob.core.windows.net/frc2026/Manual/HTML/2026GameManual.htm)
  specifies the distribution. The extra rows are a simulator choice.

The four overhead TRENCH assemblies use a separate 3 mm PhysX contact
offset. The field-wide automatic offset produced impacts across a visible
gap. The partition preserves all triangles and vertices. In the v4 driving
test the full folded envelope reached 550.1 mm, including the transfer
roller. The 510 mm storage setting alone understates this height. Measured
minimum clearance was about 14 mm with eight preloads.

Run `python -m pytest tests/test_official_field.py` after conversion. The
tests cast rays through the collision mesh to check both HUB openings, the
perimeter, all four TRENCH clearances and all four BUMP slopes. They also
check planner passage, tag coordinates, light grouping and ball separation.
Without the optional cache only the source-selection and revision tests run.
