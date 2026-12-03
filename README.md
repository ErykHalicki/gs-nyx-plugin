# gs-nyx-plugin (fork)

The Genesis World camera-sensor plugin for the [Nyx](https://github.com/Genesis-Embodied-AI/genesis-nyx)
path tracer, patched to run on Genesis World 1.5.0.

Upstream publishes the plugin only as a wheel on PyPI, so this repository starts from the source of
`gs-nyx-plugin` 0.1.10 exactly as shipped in `gs_nyx_plugin-0.1.10-py3-none-any.whl` (first commit), and
the changes follow in their own commits. Licensed under Apache-2.0, as upstream (LICENSE.txt).

## Changes from 0.1.10

- `nyx_renderer.py`, `nyx_scene_exporter.py`: read visual geom poses with `rigid_solver.get_vgeoms_pos/quat()`;
  Genesis 1.5 removed `rigid_solver.dyn_state.vgeoms`.
- `nyx_camera_sensor.py`: fall back to `Visualizer.update_cameras()`, the 1.5 name of `update_visual_states()`.
- `nyx_scene_utils.py`, `nyx_scene_exporter.py`, `nyx_renderer.py`: export URDF robots per visual geom, as MJCF
  ones already were. Upstream hands the URDF to Nyx's importer and updates poses by link name, so of a link with
  several `<visual>` elements only one is drawn (the others still cast shadows), and URDF colors are lost. This
  also lifts the need for `merge_fixed_links=False`.
- `nyx_scene_exporter.py`: a vgeom exported on its own takes the roughness and metalness of its surface
  (`vgeom.vmesh.surface`), not only its color.
- `nyx_scene_exporter.py`, `nyx_scene_utils.py`: convert Genesis colors (sRGB, as the rasterizer shows them) to the
  linear albedo Nyx shades with. Upstream passed them as linear, so dark colors rendered grey and saturated ones
  washed out (a (0.85, 0.2, 0.2) red came out pink).
- `pyproject.toml`: requires `genesis-world==1.5.0` and `gs-nyx==0.1.9`.

## Install

```
pip install "gs-nyx-plugin @ git+https://github.com/ErykHalicki/gs-nyx-plugin@<commit>"
```

Nyx needs an RTX-class GPU (Vulkan ray tracing) and a CUDA build of PyTorch.
