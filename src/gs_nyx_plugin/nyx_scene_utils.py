# Modified from gs-nyx-plugin 0.1.10 to run on Genesis World 1.5.0 (see README.md).
"""Internal helpers used by the Nyx scene exporter.

Not part of the public plugin API. ``__all__`` is empty so Sphinx's
autosummary skips this module entirely (see ``api_reference/index.rst``);
the symbols defined here are only meant to be imported by sibling modules
inside :mod:`gs_nyx_plugin`.
"""

# External dependencies
import os
import math
import numpy as np
import torch

# Internal dependencies
import genesis as gs
import genesis.utils.geom as gu
from gs_nyx import nyx_py_sdk as nps

# Disable docs for all the symbols in this file
__all__: list[str] = []


# ========================== Utility Functions ==========================
def get_rel_asset_path(path, genesis_assets_dir, export_dir=None):
    if not os.path.isabs(path):
        path = os.path.join(genesis_assets_dir, path)

    abs_path = os.path.abspath(path)

    if export_dir is not None:
        return os.path.relpath(abs_path, export_dir).replace("\\", "/")

    return os.path.relpath(abs_path, ".").replace("\\", "/")


def get_basename_no_extension(path):
    return os.path.splitext(os.path.basename(path))[0]


def rel_asset_path(path, genesis_assets_dir, export_dir=None):
    if not os.path.isabs(path):
        path = os.path.join(genesis_assets_dir, path)

    abs_path = os.path.abspath(path)

    if export_dir is not None:
        return os.path.relpath(abs_path, export_dir).replace("\\", "/")

    return os.path.relpath(abs_path, ".").replace("\\", "/")


def is_exportable_entity(entity):
    if not entity.morph.visualization:
        return False

    if is_rigid_entity(entity):
        return True

    # MPM entities: "particle" mode isn't supported by the Nyx plugin; raise early so users
    # get a clear error instead of a crash deeper in the pipeline.
    if is_mpm_entity(entity):
        vis_mode = get_mpm_vis_mode(entity)
        if vis_mode == "particle":
            gs.raise_exception(
                f"MPM entity '{getattr(entity, 'name', '<unnamed>')}' uses vis_mode='particle', which "
                "the Nyx plugin does not support. Use vis_mode='visual' (solid MPM: Elastic / "
                "ElastoPlastic / Muscle) or vis_mode='recon' (fluids: Liquid / Sand / Snow)."
            )
        return vis_mode in ("visual", "recon")

    # SPH is fluid-only (Liquid material); only the recon path applies. Reject "particle" early
    # with a message that points users at the supported setup.
    if is_sph_entity(entity):
        vis_mode = get_sph_vis_mode(entity)
        if vis_mode != "recon":
            gs.raise_exception(
                f"SPH entity '{getattr(entity, 'name', '<unnamed>')}' uses vis_mode='{vis_mode}', which "
                "the Nyx plugin does not support. Set surface=gs.surfaces.Default(vis_mode='recon')."
            )
        return True

    if isinstance(entity.morph, gs.morphs.FileMorph):
        return True
    if isinstance(entity.morph, gs.morphs.Primitive):
        return True
    return False


def is_rigid_entity(entity):
    return isinstance(entity, gs.engine.entities.RigidEntity)


def is_pbd_entity(entity):
    return isinstance(entity, gs.engine.entities.pbd_entity.PBDBaseEntity)


def is_fem_entity(entity):
    return isinstance(entity, gs.engine.entities.fem_entity.FEMEntity)


def is_mpm_entity(entity):
    return isinstance(entity, gs.engine.entities.mpm_entity.MPMEntity)


def get_mpm_vis_mode(entity):
    # Honors entity.surface.vis_mode when set. Otherwise: fluid materials default to "recon",
    # everything else defaults to "visual" (matches Genesis's MPM skinning rules).
    vis_mode = getattr(entity.surface, "vis_mode", None)
    if vis_mode is not None:
        return vis_mode

    fluid_materials = (
        gs.materials.MPM.Liquid,
        gs.materials.MPM.Sand,
        gs.materials.MPM.Snow,
    )
    return "recon" if isinstance(entity.material, fluid_materials) else "visual"


def is_mpm_visual_entity(entity):
    return is_mpm_entity(entity) and get_mpm_vis_mode(entity) == "visual"


def is_mpm_recon_entity(entity):
    return is_mpm_entity(entity) and get_mpm_vis_mode(entity) == "recon"


def is_sph_entity(entity):
    return isinstance(entity, gs.engine.entities.sph_entity.SPHEntity)


def get_sph_vis_mode(entity):
    # SPH only ships a Liquid material today, so default to "recon". A user can still set
    # surface.vis_mode explicitly to opt out; the exporter rejects anything other than "recon".
    vis_mode = getattr(entity.surface, "vis_mode", None)
    return vis_mode if vis_mode is not None else "recon"


def is_sph_recon_entity(entity):
    return is_sph_entity(entity) and get_sph_vis_mode(entity) == "recon"


def is_dynamic_mesh_entity(entity):
    return (
        is_pbd_entity(entity)
        or is_fem_entity(entity)
        or is_mpm_visual_entity(entity)
        or is_mpm_recon_entity(entity)
        or is_sph_recon_entity(entity)
    )


def should_export_at_geom_level(entity):
    if is_dynamic_mesh_entity(entity):
        return False

    # GLTF mesh morphs are loaded directly by Nyx (instead of re-split into vgeoms)
    # to preserve their embedded materials.
    if isinstance(entity.morph, gs.morphs.Mesh):
        ext = os.path.splitext(entity.morph.file)[1]
        if ext in gs.morphs.GLTF_FORMATS:
            return False

    if isinstance(entity.morph, gs.morphs.Primitive):
        return False

    # Remaining: mjcfs and usd files.
    return True


def instance_type(morph):
    if isinstance(morph, gs.morphs.URDF):
        return nps.EInstanceType.SubScene
    elif isinstance(morph, gs.morphs.FileMorph):
        return nps.EInstanceType.Mesh
    elif isinstance(morph, gs.morphs.Primitive):
        return nps.EInstanceType.Primitive
    return nps.EInstanceType.Mesh


def primitive_type(morph):
    if isinstance(morph, gs.morphs.Box):
        return nps.EPrimitiveType.Box
    elif isinstance(morph, gs.morphs.Sphere):
        return nps.EPrimitiveType.Sphere
    elif isinstance(morph, gs.morphs.Cylinder):
        return nps.EPrimitiveType.Cylinder
    elif isinstance(morph, gs.morphs.Plane):
        return nps.EPrimitiveType.Plane
    return nps.EPrimitiveType.Box


def primitive_scale(morph):
    # Returns Z-up scale; caller applies the Z-up to Y-up swap.
    if isinstance(morph, gs.morphs.Box):
        return nps.float3(morph.size[0], morph.size[1], morph.size[2])
    elif isinstance(morph, gs.morphs.Sphere):
        r = morph.radius
        return nps.float3(r, r, r)
    elif isinstance(morph, gs.morphs.Cylinder):
        return nps.float3(morph.radius, morph.radius, morph.height * 0.5)
    elif isinstance(morph, gs.morphs.Plane):
        return nps.float3(morph.plane_size[0], morph.plane_size[1], 1.0)
    return nps.float3(1.0, 1.0, 1.0)


def file_morph_scale(morph):
    if isinstance(morph.scale, float):
        s = morph.scale
        return nps.float3(s, s, s)
    elif isinstance(morph.scale, tuple) and len(morph.scale) == 3:
        return nps.float3(morph.scale[0], morph.scale[1], morph.scale[2])
    return nps.float3(1.0, 1.0, 1.0)


def exports_mesh_from_memory(vgeom):
    return (
        isinstance(vgeom.entity.morph, (gs.morphs.MJCF, gs.morphs.URDF))
        or "mesh_path" not in vgeom.metadata
    )


def mesh_instance_scale(vgeom):
    # Vertices written from memory already carry the morph scale; scaling the instance
    # too would square it.
    if exports_mesh_from_memory(vgeom):
        return nps.float3(1.0, 1.0, 1.0)
    if isinstance(vgeom.entity.morph, gs.morphs.FileMorph):
        return file_morph_scale(vgeom.entity.morph)
    return nps.float3(1.0, 1.0, 1.0)


def surface_for_material(entity):
    # For primitives, the textured surface lives on the vgeom's vmesh after Genesis
    # converts the primitive into visual geometry — not on entity.surface.
    surface = None
    overriddenSurface = False
    if isinstance(entity.morph, gs.morphs.Primitive):
        if hasattr(entity, "vgeoms") and entity.vgeoms:
            vgeom = entity.vgeoms[0]
            if hasattr(vgeom, "vmesh") and vgeom.vmesh is not None:
                surface = vgeom.vmesh.surface
    elif isinstance(entity.morph, gs.morphs.Mesh):
        if hasattr(entity, "vgeoms") and entity.vgeoms:
            vgeom = entity.vgeoms[0]
            if hasattr(vgeom, "vmesh") and vgeom.vmesh is not None:
                overriddenSurface = vgeom.vmesh.metadata.get(
                    "is_visual_overwritten", False
                )

    if surface is None:
        surface = entity.surface

    return surface, overriddenSurface


def camera_get_quaternion(cam_def):
    # Build the camera-to-world transform in Z-up space, then return its rotation as WXYZ.
    # Y-up conversion / XYZW swap / conjugation happens later in the exporter.
    cam_pos = np.asarray(cam_def["pos"])
    cam_lookat = np.asarray(cam_def["lookat"])
    cam_up = np.asarray(cam_def["up"])

    cam_pos_t = torch.as_tensor(cam_pos, dtype=torch.float32)
    cam_lookat_t = torch.as_tensor(cam_lookat, dtype=torch.float32)
    cam_up_t = torch.as_tensor(cam_up, dtype=torch.float32)

    transform_mat = gu.pos_lookat_up_to_T(cam_pos_t, cam_lookat_t, cam_up_t)
    return gu.R_to_quat(transform_mat[..., :3, :3])


# ============================================================================
# Particle Reconstruction Budget (MPM + SPH)
# ============================================================================
# Hard ceiling on per-entity triangle budget; if the surface-area estimate exceeds this we clamp
# and warn the user to tighten the domain or coarsen the voxel scale.
PARTICLE_RECON_MAX_TRIANGLES_CAP = 4_000_000

# Back-compat alias.
MPM_RECON_MAX_TRIANGLES_CAP = PARTICLE_RECON_MAX_TRIANGLES_CAP


def _particle_solver_radius(solver):
    # MPM exposes ``particle_radius`` directly; SPH only exposes ``_particle_size`` (= diameter),
    # so derive the radius from it. Keeping this in one place so the budget + per-frame meshing
    # call resolve the radius the same way.
    if hasattr(solver, "particle_radius"):
        return solver.particle_radius
    return solver._particle_size / 2.0


def particle_recon_budget(solver, entity):
    # Worst-case (vertices, triangles) for a particle-recon entity (MPM or SPH).
    # particles_to_mesh() has no max-output knob and the Nyx DynamicMesh must pre-allocate
    # storage at scene-build time. Bound from the solver domain surface area:
    #   max_cells   = domain_surface_area / voxel_size**2
    #   max_tris    ≈ 2 * max_cells   (marching cubes mean ≈1 tri/cell, ×2 safety)
    #   max_verts   ≈ 3 * max_tris    (loose)
    # voxel_size = particle_radius * scale, where scale comes from the recon_backend string
    # (e.g. "openvdb-2.0-vscale-0.5"; openvdb default vscale=1.0, splashsurf cube_size=0.8).
    backend = getattr(entity.surface, "recon_backend", "openvdb")
    args = backend.split("-")
    voxel_scale = 1.0
    if "splashsurf" in args[0]:
        voxel_scale = 0.8
    if len(args) >= 2:
        try:
            voxel_scale = float(args[1])
        except ValueError:
            pass
    for i in range(2, len(args) - 1, 2):
        if args[i] == "vscale":
            try:
                voxel_scale = float(args[i + 1])
            except ValueError:
                pass

    voxel_size = _particle_solver_radius(solver) * voxel_scale
    lower = np.asarray(solver._lower_bound, dtype=np.float64)
    upper = np.asarray(solver._upper_bound, dtype=np.float64)
    extent = upper - lower
    domain_surface_area = 2.0 * float(
        extent[0] * extent[1] + extent[1] * extent[2] + extent[2] * extent[0]
    )

    max_cells = max(1, math.ceil(domain_surface_area / (voxel_size**2)))
    max_triangles = 2 * max_cells
    if max_triangles > PARTICLE_RECON_MAX_TRIANGLES_CAP:
        gs.logger.warning(
            f"Recon entity '{getattr(entity, 'name', '<unnamed>')}' computed budget "
            f"{max_triangles} triangles exceeds cap {PARTICLE_RECON_MAX_TRIANGLES_CAP}; clamping. "
            "Tighten the solver domain (lower_bound/upper_bound) or coarsen the recon voxel scale."
        )
        max_triangles = PARTICLE_RECON_MAX_TRIANGLES_CAP

    max_vertices = 3 * max_triangles
    return max_vertices, max_triangles


# Back-compat alias kept so external callers (and the renderer's transitional code paths)
# can resolve either name. Prefer ``particle_recon_budget`` for new code.
def mpm_recon_budget(mpm_solver, entity):
    return particle_recon_budget(mpm_solver, entity)


def srgb_to_linear(c):
    """A Genesis color, sRGB as the rasterizer shows it, as the linear albedo Nyx shades with."""
    c = float(c)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
