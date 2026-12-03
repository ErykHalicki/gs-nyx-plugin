# Modified from gs-nyx-plugin 0.1.10 to run on Genesis World 1.5.0 (see README.md).
"""Nyx Renderer integration for Genesis simulation."""

# External imports
try:
    import torch
except ImportError as e:
    raise ImportError(
        "'torch' module not available. Please install pytorch manually: https://pytorch.org/get-started/locally/"
    ) from e
from typing import NamedTuple

# Internal imports
import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.misc import qd_to_torch
from gs_nyx import nyx_py_renderer as npr
from gs_nyx import nyx_py_sdk as nps
from gs_nyx.nyx_external_memory import NyxExternalMemoryImporter

# Relative imports
from .nyx_scene_utils import (
    _particle_solver_radius,
    is_mpm_recon_entity,
    is_mpm_visual_entity,
    is_sph_recon_entity,
    particle_recon_budget,
)

# Aliases
NyxRenderer = npr.NyxRenderer
BridgeStartupParams = npr.BridgeStartupParams
BridgeUpdateDesc = npr.BridgeUpdateDesc
EBridgeBuffer = npr.EBridgeBuffer
ERenderMode = npr.ERenderMode
EDebugView = npr.EDebugView


# Excludes the npr re-export aliases above on purpose: they are already
# documented in gs_nyx.nyx_py_renderer and re-stubbing them here would create
# duplicate cross-reference targets in the Sphinx inventory.
__all__ = ["NyxPyRenderer", "entity_to_uuid", "uuid_to_entity"]


class _ReconSlot(NamedTuple):
    """Per-entity bookkeeping for a particle-recon entity in the shared deformable buffer.

    Used for both MPM-recon and SPH-recon entities; the ``solver`` field carries the owning
    solver so the per-frame meshing step can pull particles and the correct radius from the
    right place without the update loop branching on entity type.
    """

    entity: object  # MPMEntity or SPHEntity (kept for surface.recon_backend access)
    solver: object  # MPMSolver or SPHSolver (source of particle_radius + domain bounds)
    deform_idx: int  # Index within the deformable iteration order (FEM, PBD, MPM-visual, MPM-recon, SPH-recon)
    vert_start: int  # Start offset into _deformable_verts_backend (in vertices)
    tri_start: int  # Start offset into _deformable_indices_backend (in triangles)
    max_vertices: int  # Pre-allocated vertex budget
    max_triangles: int  # Pre-allocated triangle budget


# ========================== Utility Functions ==========================
def entity_to_uuid(pair_list, entity):
    """Look up the Nyx UUID assigned to a Genesis entity.

    Parameters
    ----------
    pair_list : list of tuple
        ``(entity, uuid)`` pairs produced by :class:`NyxSceneExporter` during
        scene export. The list is ordered by export order and uses object
        identity for the entity field.
    entity : object
        The Genesis entity to look up. Compared by identity (``is``), not
        equality, because two distinct entities can compare equal under
        Genesis's ``__eq__``.

    Returns
    -------
    uuid or None
        The Nyx UUID registered for that entity, or ``None`` if the entity was
        not exported (e.g. its morph had ``visualization=False``).
    """
    for e, u in pair_list:
        if e is entity:  # identity comparison (important)
            return u
    return None


def uuid_to_entity(pair_list, uuid):
    """Reverse lookup: return the Genesis entity that owns a Nyx UUID.

    Used to translate the ``targetUUID`` returned by Nyx's pixel-pick raycast
    back into the Genesis-side entity object.

    Parameters
    ----------
    pair_list : list of tuple
        ``(entity, uuid)`` pairs from :class:`NyxSceneExporter`.
    uuid : object
        UUID value to match (Nyx's :class:`gs_nyx.nyx_py_sdk.uuid` type).

    Returns
    -------
    object or None
        The Genesis entity, or ``None`` if the UUID is not present in the
        pair list.
    """
    for e, u in pair_list:
        if u == uuid:
            return e
    return None


# ========================== Nyx Renderer ==========================
class NyxPyRenderer:
    """Python-side wrapper around the native Nyx renderer.

    Imports the GPU buffers the Nyx renderer exports (see
    :mod:`gs_nyx.nyx_external_memory`) and writes Genesis simulation state
    (rigid transforms, deformable vertex positions, camera poses) straight
    into them, then drives the per-frame render. End users
    typically interact with the renderer indirectly via
    :class:`NyxCameraSensor`; this class is exposed for advanced use
    cases that need to drive the renderer manually.

    Coordinate convention
    ---------------------
    Genesis is Z-up, Nyx is Y-up. Static scene data is converted on the
    CPU at export time by :class:`NyxSceneExporter`; per-frame transforms
    are uploaded as raw Genesis-space (Z-up, WXYZ) values and converted
    on the GPU.

    Lifecycle
    ---------
    1. Construct with the scene, exported scene-description path, and
       max viewport size.
    2. Call :meth:`build` once after the Genesis scene has been built,
       passing the entity-to-UUID mapping from
       :class:`NyxSceneExporter`. This starts the renderer, loads the
       scene, and allocates GPU buffers sized to the current geometry
       counts.
    3. Each frame: :meth:`update` (window event loop and animation clock),
       :meth:`update_scene` once for every environment, then
       :meth:`render_all` once. The images of camera ``c`` for all envs are
       the ``(n_envs, H, W, 3)`` view returned by :meth:`camera_image`.
    4. :meth:`destroy` releases the native renderer and GPU buffers.

    Multi-environment batching
    --------------------------
    All per-frame interop tensors carry a leading env dimension and alias
    Nyx's own buffers, so writing a frame is one batched copy followed by a
    single compute/graphics synchronization. Nyx then renders every (env,
    camera) pair itself into the packed color buffer the views of
    :meth:`camera_image` alias, so the per-env cost includes no Python work,
    compute sync, or memcpy.

    Every tensor the renderer hands out lives on :attr:`device`, the torch
    device paired with the GPU Nyx renders on, whichever compute API
    (CUDA or HIP) the torch build drives it with.
    """

    def __init__(
        self,
        scene,
        scene_file_path,
        max_width,
        max_height,
        n_envs=1,
        open_window=False,
        camera_defs=None,
        render_mode=ERenderMode.FastPathTracer,
        debug_view=EDebugView.Meshlet,
        gpu_vendor=None,
    ):
        """Construct the renderer wrapper. Does **not** start the native renderer.

        The native renderer is started inside :meth:`build`; this constructor
        only captures parameters and inspects the Genesis solvers so the
        geometry-count properties can be queried before build.

        Parameters
        ----------
        scene : genesis.Scene
            The built Genesis scene. Its solvers (rigid / FEM / PBD / MPM) are
            queried for geometry counts and per-step state.
        scene_file_path : str
            Path to the Nyx scene-description JSON produced by
            :class:`NyxSceneExporter`. Loaded once during :meth:`build`.
        max_width, max_height : int
            Maximum viewport size in pixels. Nyx pre-allocates framebuffers up
            to this size; cameras with smaller resolutions render into a
            sub-region. Set this to the largest ``res`` across all cameras
            that will be registered.
        n_envs : int, optional
            Number of Genesis parallel environments (i.e. ``scene._B``).
            Sizes the leading dimension of every interop tensor and the
            number of env blocks Nyx allocates; :meth:`update_scene` and
            :meth:`render_all` always process all of them.
        open_window : bool, optional
            If ``True``, open a native GUI window for live preview. Default
            ``False`` (offscreen).
        camera_defs : list of dict or None, optional
            Per-camera definition dicts (built by
            :class:`NyxCameraSensor.build`). When provided, the renderer uses
            the dict-driven path and skips Genesis ``Camera`` objects. Pass
            ``None`` when no Nyx sensors are registered to fall back to the
            Genesis visualizer's cameras.
        render_mode : gs_nyx.nyx_py_renderer.ERenderMode, optional
            Rendering algorithm. Defaults to
            :attr:`~gs_nyx.nyx_py_renderer.ERenderMode.FastPathTracer`.
        debug_view : gs_nyx.nyx_py_renderer.EDebugView, optional
            Debug visualization channel (e.g. meshlet IDs, normals).
            Only takes effect when ``render_mode`` is the debug mode.
        gpu_vendor : gs_nyx.nyx_py_sdk.EGPUVendor, optional
            Vendor of the GPU Nyx renders on; the compute side is paired with
            it. ``None`` picks the GPU with the most memory.
        """
        # Keep track of the parameters.
        self._scene = scene
        self._visualizer = self._scene.visualizer
        self._scene_file_path = scene_file_path
        self._max_width = max_width
        self._max_height = max_height
        self._n_envs = n_envs
        self._open_window = open_window
        self._render_mode = render_mode
        self._debug_view = debug_view
        self._gpu_vendor = gpu_vendor

        # Create nyx instance
        self._renderer = NyxRenderer()

        # Get the supported solvers
        self._rigid_solver = self._scene.rigid_solver
        self._fem_solver = self._scene.fem_solver
        self._pbd_solver = self._scene.pbd_solver
        self._mpm_solver = self._scene.mpm_solver
        self._sph_solver = self._scene.sph_solver

        # Camera tensor data
        self._num_cameras = 0
        self._cam_pos_tensor_backend = None
        self._cam_rot_tensor_backend = None

        # Views over Nyx's rigid geometry buffers (shape: [n_envs, n_vgeoms, 3/4])
        self._geom_pos_tensor_backend: torch.Tensor
        self._geom_rot_tensor_backend: torch.Tensor

        # Shared deformable GPU buffers for all the supported deformable solvers
        self._deformable_verts_backend: torch.Tensor
        self._deformable_uvs_backend: torch.Tensor
        self._deformable_indices_backend: torch.Tensor

        # Per-section views into the shared vertex buffer
        self._deformable_fem_verts_view: torch.Tensor
        self._deformable_pbd_verts_view: torch.Tensor
        self._deformable_mpm_visual_verts_view: torch.Tensor

        # MPM-recon and SPH-recon entities: per-entity slot info; populated in _import_interop_buffers.
        # Kept as separate lists so the per-section vert/tri budgets and the reference-table
        # ordering remain easy to follow, but a single _ReconSlot type drives both via slot.solver.
        self._mpm_recon_slots: list[_ReconSlot] = []
        self._sph_recon_slots: list[_ReconSlot] = []

        # Cached MPM-visual entity list (in solver order) for per-step updates
        self._mpm_visual_entities: list = []

        # MPM-visual section offsets (set when allocating)
        self._mpm_visual_vert_start = 0
        self._mpm_visual_tri_start = 0

        # Camera definitions from sensor (if using NyxCameraSensor)
        # Used only at build time for scene export. Not mutated at runtime.
        self._camera_defs = camera_defs

        # Nyx's interop buffers imported into the compute API behind torch; every tensor above aliases them
        self._importer: NyxExternalMemoryImporter | None = None
        self._imports: list = []

        # Packed color output filled by render_batch, viewed per camera as (n_envs, H, W, 3)
        self._color_output: torch.Tensor | None = None
        self._camera_views: list[torch.Tensor] = []
        self._batch_dirty = True
        self._render_env_index = 0

    # -------------------------------------------------------------------------
    # Solver geometry counts (per single Genesis env)
    # -------------------------------------------------------------------------

    @property
    def _num_rigid_geoms(self) -> int:
        return self._rigid_solver.n_vgeoms

    @property
    def _num_fem_verts(self) -> int:
        # Render vertices, not simulated ones: texture seams and co-located
        # visual geoms duplicate a simulated vertex so that each render vertex
        # carries its own UVs.
        return self._fem_solver.n_vverts if self._fem_solver.is_active else 0

    @property
    def _num_fem_tris(self) -> int:
        return self._fem_solver.n_vfaces if self._fem_solver.is_active else 0

    @property
    def _num_fem_entities(self) -> int:
        return len(self._fem_solver.entities) if self._fem_solver.is_active else 0

    @property
    def _num_pbd_verts(self) -> int:
        return self._pbd_solver.n_vverts if self._pbd_solver.is_active else 0

    @property
    def _num_pbd_tris(self) -> int:
        return self._pbd_solver.n_vfaces if self._pbd_solver.is_active else 0

    @property
    def _num_pbd_entities(self) -> int:
        return len(self._pbd_solver.entities) if self._pbd_solver.is_active else 0

    def _mpm_entities(self, predicate) -> list:
        if not self._mpm_solver.is_active:
            return []
        return [e for e in self._mpm_solver.entities if predicate(e)]

    @property
    def _mpm_visual_entity_list(self) -> list:
        return self._mpm_entities(is_mpm_visual_entity)

    @property
    def _mpm_recon_entity_list(self) -> list:
        return self._mpm_entities(is_mpm_recon_entity)

    @property
    def _num_mpm_visual_verts(self) -> int:
        return sum(e.n_vverts for e in self._mpm_visual_entity_list)

    @property
    def _num_mpm_visual_tris(self) -> int:
        return sum(e.n_vfaces for e in self._mpm_visual_entity_list)

    @property
    def _num_mpm_visual_entities(self) -> int:
        return len(self._mpm_visual_entity_list)

    @property
    def _num_mpm_recon_entities(self) -> int:
        return len(self._mpm_recon_entity_list)

    # SPH (recon-only — SPH ships a fluid material exclusively, no skinning path).
    def _sph_entities(self, predicate) -> list:
        if not self._sph_solver.is_active:
            return []
        return [e for e in self._sph_solver.entities if predicate(e)]

    @property
    def _sph_recon_entity_list(self) -> list:
        return self._sph_entities(is_sph_recon_entity)

    @property
    def _num_sph_recon_entities(self) -> int:
        return len(self._sph_recon_entity_list)

    @property
    def _num_deform_verts(self) -> int:
        return (
            self._num_fem_verts
            + self._num_pbd_verts
            + self._num_mpm_visual_verts
            + self._mpm_recon_verts_budget
            + self._sph_recon_verts_budget
        )

    @property
    def _num_deform_tris(self) -> int:
        return (
            self._num_fem_tris
            + self._num_pbd_tris
            + self._num_mpm_visual_tris
            + self._mpm_recon_tris_budget
            + self._sph_recon_tris_budget
        )

    @property
    def _num_deform_objs(self) -> int:
        return (
            self._num_fem_entities
            + self._num_pbd_entities
            + self._num_mpm_visual_entities
            + self._num_mpm_recon_entities
            + self._num_sph_recon_entities
        )

    # MPM-recon worst-case budgets — computed once and cached so the property is stable
    @property
    def _mpm_recon_verts_budget(self) -> int:
        return sum(
            particle_recon_budget(self._mpm_solver, e)[0]
            for e in self._mpm_recon_entity_list
        )

    @property
    def _mpm_recon_tris_budget(self) -> int:
        return sum(
            particle_recon_budget(self._mpm_solver, e)[1]
            for e in self._mpm_recon_entity_list
        )

    @property
    def _sph_recon_verts_budget(self) -> int:
        return sum(
            particle_recon_budget(self._sph_solver, e)[0]
            for e in self._sph_recon_entity_list
        )

    @property
    def _sph_recon_tris_budget(self) -> int:
        return sum(
            particle_recon_budget(self._sph_solver, e)[1]
            for e in self._sph_recon_entity_list
        )

    # -------------------------------------------------------------------------

    @property
    def device(self) -> torch.device:
        """The torch device paired with the GPU Nyx renders on; available once :meth:`build` ran.

        Every tensor this renderer hands out, the camera images included, lives on it.
        """
        if self._importer is None:
            gs.raise_exception("NyxRenderer: the device is known once build() has run.")
        return self._importer.torch_device

    def build(self, pair_list):
        """Start the native renderer and allocate all GPU buffers.

        Must be called exactly once after the Genesis scene has been built
        and the scene-description JSON has been exported by
        :class:`NyxSceneExporter`. Inspects the active Genesis solvers to
        determine vertex / triangle / camera counts, then:

        1. Starts the Nyx native renderer with the configured viewport size,
           render mode, and debug view.
        2. Loads the scene description from ``scene_file_path``.
        3. Allocates Nyx scene buffers sized for current geometry.
        4. Imports the exported interop buffers as torch tensors.
        5. Uploads the static deformable data (UVs, triangle indices) for
           FEM / PBD / MPM-visual entities. MPM-recon meshes are streamed
           per frame.

        Parameters
        ----------
        pair_list : list of tuple
            ``(entity, uuid)`` pairs from
            :attr:`NyxSceneExporter._entity_uuid_pairs`. Used to populate
            the rigid- and deformable-geometry reference tables so per-frame
            transforms can be matched to the right scene instances.

        Notes
        -----
        If any MPM-recon entities are present this also primes the configured
        reconstruction backend (openvdb or splashsurf) with a one-particle
        call so missing dependencies fail at build time rather than on the
        first rendered frame.
        """
        self._cameras = gs.List(
            [camera for camera in self._visualizer._cameras if not camera.debug]
        )

        # Cache the MPM-visual entity list for per-step updates (solver order)
        self._mpm_visual_entities = self._mpm_visual_entity_list

        # Log per-entity geometry counts so the user can sanity-check the allocated buffers
        self._log_mpm_entity_counts()

        # If any particle-recon entities (MPM or SPH) are in play, smoke-test the reconstruction
        # backend so a missing ParticleMesher / pysplashsurf surfaces here instead of every frame.
        if self._num_mpm_recon_entities > 0 or self._num_sph_recon_entities > 0:
            self._check_recon_backend_available()

        # Startup the renderer
        startup_params = BridgeStartupParams()
        startup_params.renderMode = self._render_mode
        startup_params.debugView = self._debug_view
        startup_params.maxViewportWidth = self._max_width
        startup_params.maxViewportHeight = self._max_height
        startup_params.openWindow = self._open_window
        if self._gpu_vendor is not None:
            startup_params.pickStrategy = nps.EPickStrategy.VendorID
            startup_params.deviceData = int(self._gpu_vendor.value)
        self._renderer.startup(startup_params)

        # Import on the GPU Nyx picked: the importer pairs the compute device with the renderer's device identity
        self._importer = NyxExternalMemoryImporter.create(
            self._renderer.device_identity(),
            self._renderer.external_memory_handle_type(),
        )
        # The renderer's own tensors are created on self.device explicitly; selecting it as torch's
        # current device keeps the tensors user code creates next to the images by default.
        if self._importer.device_index != torch.cuda.current_device():
            gs.logger.info(
                f"[NyxRenderer] Nyx renders on torch device {self._importer.device_index}, selecting it."
            )
            torch.cuda.set_device(self._importer.device_index)

        # Load the scene from file (exported by NyxSceneExporter)
        self._renderer.load_scene_from_file(self._scene_file_path)

        # Allocate the interop buffers based on geometry counts and import them
        self._allocate_scene_buffers(pair_list)

    def _log_mpm_entity_counts(self):
        """Print per-particle-entity vertex/triangle counts (visual: fixed; recon: worst-case budget)."""
        if self._mpm_solver.is_active:
            for i, entity in enumerate(self._mpm_visual_entities):
                name = getattr(entity, "name", None) or f"entity[{i}]"
                print(
                    f"[NyxRenderer] MPM-visual '{name}': "
                    f"n_vverts={entity.n_vverts}, n_vfaces={entity.n_vfaces}"
                )

            for i, entity in enumerate(self._mpm_recon_entity_list):
                name = getattr(entity, "name", None) or f"entity[{i}]"
                max_v, max_t = particle_recon_budget(self._mpm_solver, entity)
                backend = getattr(entity.surface, "recon_backend", "openvdb")
                print(
                    f"[NyxRenderer] MPM-recon  '{name}': budget verts={max_v}, "
                    f"budget triangles={max_t}, backend='{backend}'"
                )

        if self._sph_solver.is_active:
            for i, entity in enumerate(self._sph_recon_entity_list):
                name = getattr(entity, "name", None) or f"entity[{i}]"
                max_v, max_t = particle_recon_budget(self._sph_solver, entity)
                backend = getattr(entity.surface, "recon_backend", "openvdb")
                print(
                    f"[NyxRenderer] SPH-recon  '{name}': budget verts={max_v}, "
                    f"budget triangles={max_t}, backend='{backend}'"
                )

    def _check_recon_backend_available(self):
        """Smoke-test the reconstruction backend for each particle-recon entity (MPM or SPH).

        `particles_to_mesh()` raises if the configured backend isn't usable on the current platform
        (openvdb is Linux+py3.9 only; splashsurf needs pysplashsurf installed). Run a one-particle
        call here so the user gets a clean failure at build time, not on the first render.
        """
        import numpy as np
        from genesis.utils.particle import particles_to_mesh

        probe_positions = np.zeros((1, 3), dtype=np.float32)

        recon_targets = [
            ("MPM", self._mpm_solver, self._mpm_recon_entity_list),
            ("SPH", self._sph_solver, self._sph_recon_entity_list),
        ]
        for solver_name, solver, entity_list in recon_targets:
            if not entity_list:
                continue
            radius = _particle_solver_radius(solver)
            for entity in entity_list:
                backend = getattr(entity.surface, "recon_backend", "openvdb")
                try:
                    particles_to_mesh(probe_positions, radius, backend)
                except Exception as e:
                    gs.raise_exception_from(
                        f"{solver_name} recon entity '{getattr(entity, 'name', '<unnamed>')}' requested "
                        f"backend '{backend}', but it isn't available on this platform. openvdb requires "
                        "Linux + Python 3.9; splashsurf requires 'pysplashsurf' to be installed. Use "
                        "vis_mode='visual' if the material supports it, or skip this scene on this platform.",
                        e,
                    )

    def _allocate_scene_buffers(self, pair_list):
        """Allocate Nyx scene buffers based on geometry counts."""

        # Create the update description
        update_desc = BridgeUpdateDesc()

        # Determine number of cameras (from sensor definitions or Genesis visualizer)
        if self._camera_defs is not None:
            self._num_cameras = len(self._camera_defs)
        else:
            self._num_cameras = len(self._cameras)
        update_desc.numCameras = self._num_cameras

        # Rigid geometry
        update_desc.numRigidGeom = self._num_rigid_geoms

        # Deformable counts (includes MPM budgets)
        update_desc.numDeformVertices = self._num_deform_verts
        update_desc.numDeformTriangles = self._num_deform_tris
        update_desc.numDeformObjects = self._num_deform_objs

        # All envs are uploaded and rendered together
        update_desc.numEnvs = self._n_envs

        # Build the reference table mapping geometry to UUIDs for Nyx
        self._build_reference_table(update_desc, pair_list)

        # Allocate the scene buffers in Nyx based on the update description. Imports of the previous
        # buffers must be gone first: Nyx destroys the buffers behind them.
        self._release_interop_buffers()
        self._renderer.allocate_scene_buffers(update_desc)

        # Import the interop buffers as torch tensors
        self._import_interop_buffers()

        # Upload static deformable data (UVs + indices) straight into Nyx's buffers
        self._upload_static_deformable_data()

        # Import the packed color output
        self._import_color_output()

    def _camera_resolution(self, cam_index):
        """Return ``(width, height)`` of a registered camera."""
        if self._camera_defs is not None:
            return tuple(self._camera_defs[cam_index]["res"])
        return tuple(self._cameras[cam_index].res)

    def _import_color_output(self):
        """Import the packed color buffer `render_batch` fills, plus one ``(B, H, W, 3)`` view per camera.

        Nyx packs the images camera-major: camera ``c`` owns ``B`` consecutive slots of ``stride``
        bytes starting at ``offset``, with ``(offset, stride) = color_slot(c)``. Each slot holds
        tightly packed RGB8 rows, so a strided view exposes it as a regular image batch without a copy.
        """
        self._color_output = self._import_view(
            EBridgeBuffer.CameraColor,
            (int(self._renderer.color_output_size()),),
            torch.uint8,
        )
        self._camera_views = []
        for cam_index in range(self._num_cameras):
            w, h = self._camera_resolution(cam_index)
            offset, stride = self._renderer.color_slot(cam_index)
            view = torch.as_strided(
                self._color_output,
                (self._n_envs, h, w, 3),
                (stride, w * 3, 3, 1),
                storage_offset=offset,
            )
            self._camera_views.append(view)

    def camera_image(self, cam_index):
        """Return the ``(B, H, W, 3)`` uint8 GPU view holding the last rendered images of a camera.

        The view aliases the renderer's output buffer: it is refreshed in place by every
        :meth:`render_all`, so copy it to keep a frame.
        """
        return self._camera_views[cam_index]

    def _import_view(self, buffer, shape, dtype=torch.float32):
        """Import one of Nyx's buffers and return a zeroed torch tensor aliasing it, or None when Nyx has none."""
        exported = self._renderer.export_buffer(buffer)
        if exported is None:
            return None
        imported = self._importer.import_buffer(exported)
        self._imports.append(imported)
        # Fresh device memory holds garbage; the static sections rely on zeros (unused UVs, index tails)
        tensor = imported.tensor(shape, dtype)
        tensor.zero_()
        return tensor

    def _release_interop_buffers(self):
        """Drop every tensor aliasing Nyx's buffers, then release the imports."""
        self._cam_pos_tensor_backend = None
        self._cam_rot_tensor_backend = None
        self._geom_pos_tensor_backend = None
        self._geom_rot_tensor_backend = None
        self._deformable_verts_backend = None
        self._deformable_uvs_backend = None
        self._deformable_indices_backend = None
        self._deformable_fem_verts_view = None
        self._deformable_pbd_verts_view = None
        self._deformable_mpm_visual_verts_view = None
        self._camera_views = []
        self._color_output = None
        for imported in self._imports:
            imported.release()
        self._imports = []

    def _import_interop_buffers(self):
        """Import Nyx's camera, rigid and deformable buffers as torch tensors.

        Every per-frame tensor carries a leading env dimension so the whole batch is written
        in one copy; the deformable UVs are static and shared by all envs.
        """
        n_envs = self._n_envs

        # Camera tensors
        if self._num_cameras > 0:
            self._cam_pos_tensor_backend = self._import_view(
                EBridgeBuffer.CamPos, (n_envs, self._num_cameras, 3)
            )
            self._cam_rot_tensor_backend = self._import_view(
                EBridgeBuffer.CamRot, (n_envs, self._num_cameras, 4)
            )

        # Rigid geometry tensors (None when the scene has no rigid geometry)
        self._geom_pos_tensor_backend = self._import_view(
            EBridgeBuffer.RigidGeomPos, (n_envs, self._num_rigid_geoms, 3)
        )
        self._geom_rot_tensor_backend = self._import_view(
            EBridgeBuffer.RigidGeomRot, (n_envs, self._num_rigid_geoms, 4)
        )

        # Deformable geometry tensors
        if self._num_deform_verts == 0:
            return

        # Section offsets (in vertices / triangles): FEM | PBD | MPM-visual | MPM-recon | SPH-recon.
        # The SPH-recon section starts where MPM-recon ends; the slot-build loop below carries the
        # running offset forward through both recon sections, so SPH start offsets aren't named here.
        fem_verts = self._num_fem_verts
        fem_tris = self._num_fem_tris
        pbd_verts = self._num_pbd_verts
        pbd_tris = self._num_pbd_tris
        mpm_v_verts = self._num_mpm_visual_verts
        mpm_v_tris = self._num_mpm_visual_tris

        pbd_vert_start = fem_verts
        pbd_tri_start = fem_tris
        mpm_visual_vert_start = pbd_vert_start + pbd_verts
        mpm_visual_tri_start = pbd_tri_start + pbd_tris
        mpm_recon_vert_start = mpm_visual_vert_start + mpm_v_verts
        mpm_recon_tri_start = mpm_visual_tri_start + mpm_v_tris

        self._mpm_visual_vert_start = mpm_visual_vert_start
        self._mpm_visual_tri_start = mpm_visual_tri_start

        # Flat per-env arrays: float3 positions, int32 indices (n_envs, ...); float2 UVs are shared.
        self._deformable_verts_backend = self._import_view(
            EBridgeBuffer.DeformVertexPos, (n_envs, self._num_deform_verts, 3)
        )
        self._deformable_uvs_backend = self._import_view(
            EBridgeBuffer.DeformVertexUVs, (self._num_deform_verts, 2)
        )
        self._deformable_indices_backend = self._import_view(
            EBridgeBuffer.DeformTriangleIndices,
            (n_envs, self._num_deform_tris * 3),
            torch.int32,
        )

        # Calculate the starting index for PBD vertices in the shared vertex buffer.
        pbd_vert_start = self._num_fem_verts

        # Create per-solver views into the shared vertex buffer (all envs at once)
        if self._fem_solver.is_active and fem_verts > 0:
            self._deformable_fem_verts_view = self._deformable_verts_backend[
                :, :pbd_vert_start
            ]
        if self._pbd_solver.is_active and pbd_verts > 0:
            self._deformable_pbd_verts_view = self._deformable_verts_backend[
                :, pbd_vert_start:mpm_visual_vert_start
            ]
        if mpm_v_verts > 0:
            self._deformable_mpm_visual_verts_view = self._deformable_verts_backend[
                :, mpm_visual_vert_start:mpm_recon_vert_start
            ]

        # Bookkeeping for particle-recon entities (MPM then SPH). deform_idx must match the order
        # references are added in _build_reference_table:
        #   FEM (n_fem) -> PBD (n_pbd) -> MPM-visual (n_mpm_v) -> MPM-recon -> SPH-recon.
        self._mpm_recon_slots = []
        self._sph_recon_slots = []

        mpm_recon_deform_base = (
            self._num_fem_entities
            + self._num_pbd_entities
            + self._num_mpm_visual_entities
        )
        cur_vert_start = mpm_recon_vert_start
        cur_tri_start = mpm_recon_tri_start
        for i, entity in enumerate(self._mpm_recon_entity_list):
            max_v, max_t = particle_recon_budget(self._mpm_solver, entity)
            self._mpm_recon_slots.append(
                _ReconSlot(
                    entity=entity,
                    solver=self._mpm_solver,
                    deform_idx=mpm_recon_deform_base + i,
                    vert_start=cur_vert_start,
                    tri_start=cur_tri_start,
                    max_vertices=max_v,
                    max_triangles=max_t,
                )
            )
            cur_vert_start += max_v
            cur_tri_start += max_t

        # SPH-recon section starts where MPM-recon ends (matches sph_recon_vert_start above; we
        # carry cur_* across instead of resetting to keep the running offset honest if budgets
        # are clamped per entity later).
        sph_recon_deform_base = mpm_recon_deform_base + self._num_mpm_recon_entities
        for i, entity in enumerate(self._sph_recon_entity_list):
            max_v, max_t = particle_recon_budget(self._sph_solver, entity)
            self._sph_recon_slots.append(
                _ReconSlot(
                    entity=entity,
                    solver=self._sph_solver,
                    deform_idx=sph_recon_deform_base + i,
                    vert_start=cur_vert_start,
                    tri_start=cur_tri_start,
                    max_vertices=max_v,
                    max_triangles=max_t,
                )
            )
            cur_vert_start += max_v
            cur_tri_start += max_t

    def _build_reference_table(self, update_desc, pair_list):
        """Build the reference table mapping geometry to UUIDs for Nyx.

        Deformable order MUST match _import_interop_buffers's section layout:
        FEM, PBD, MPM-visual, MPM-recon, SPH-recon. Each _ReconSlot's deform_idx is
        the index of its entity in this iteration.
        """

        # Build the reference table for all geometry (rigid + all deformables)
        total_refs = update_desc.numRigidGeom + update_desc.numDeformObjects
        update_desc.reference_resize(total_refs)

        # Rigid geometry references
        for refIdx in range(update_desc.numRigidGeom):
            currentRef = update_desc.get_reference(refIdx)
            current_vgeom = self._rigid_solver.vgeoms[refIdx]
            current_entity = current_vgeom.entity

            currentRef.targetUUID = entity_to_uuid(pair_list, current_entity)
            # A URDF link may hold several visuals: address each one, as for MJCF
            if isinstance(current_entity.morph, (gs.morphs.MJCF, gs.morphs.URDF)):
                currentRef.nodeName = f"{current_vgeom.link.name}_{current_vgeom.link.vgeoms.index(current_vgeom)}"
            else:
                currentRef.nodeName = ""

            update_desc.set_reference(refIdx, currentRef)

        # Deformable references in order: FEM -> PBD -> MPM-visual -> MPM-recon -> SPH-recon
        deform_idx = update_desc.numRigidGeom

        deformable_entity_lists = []
        if self._fem_solver.is_active:
            deformable_entity_lists.append(self._fem_solver.entities)
        if self._pbd_solver.is_active:
            deformable_entity_lists.append(self._pbd_solver.entities)
        deformable_entity_lists.append(self._mpm_visual_entity_list)
        deformable_entity_lists.append(self._mpm_recon_entity_list)
        deformable_entity_lists.append(self._sph_recon_entity_list)

        for entity_list in deformable_entity_lists:
            for entity in entity_list:
                currentRef = update_desc.get_reference(deform_idx)
                currentRef.targetUUID = entity_to_uuid(pair_list, entity)
                currentRef.nodeName = ""
                update_desc.set_reference(deform_idx, currentRef)
                deform_idx += 1

    def _upload_static_deformable_data(self):
        """Upload static deformable data (UVs + indices) for FEM, PBD, and MPM-visual entities.

        MPM-recon UVs and indices are streamed per frame, so we leave their buffer slots zeroed.
        """
        if self._num_deform_verts == 0:
            return

        pbd_vert_start = self._num_fem_verts
        pbd_tris_start = self._num_fem_tris
        mpm_v_vert_start = self._mpm_visual_vert_start
        mpm_v_tri_start = self._mpm_visual_tri_start

        # Static topology is identical in every env: fill env 0, then broadcast below
        indices_env0 = self._deformable_indices_backend[0]

        # FEM
        if self._fem_solver.is_active and self._num_fem_verts > 0:
            _, fem_vu, fem_fi = self._fem_solver.get_state_render(
                self._fem_solver._sim.cur_substep_local
            )
            fem_uvs_src = qd_to_torch(fem_vu, transpose=False, copy=True).to(
                torch.float32
            )
            fem_idx_src = qd_to_torch(fem_fi, transpose=False, copy=True).reshape(-1)
            self._deformable_uvs_backend[:pbd_vert_start].copy_(fem_uvs_src)
            indices_env0[: pbd_tris_start * 3].copy_(fem_idx_src)

        # PBD (indices need remapping into the shared vertex space)
        if self._pbd_solver.is_active and self._num_pbd_verts > 0:
            _, pbd_vu, pbd_fi = self._pbd_solver.get_state_render()
            pbd_uvs_src = qd_to_torch(pbd_vu, transpose=False, copy=True).to(
                torch.float32
            )
            pbd_idx_src = qd_to_torch(pbd_fi, transpose=False, copy=True).reshape(-1)
            pbd_uv_dst = self._deformable_uvs_backend[pbd_vert_start:mpm_v_vert_start]
            pbd_idx_dst = indices_env0[pbd_tris_start * 3 : mpm_v_tri_start * 3]
            pbd_uv_dst.copy_(pbd_uvs_src)
            pbd_idx_dst.copy_(pbd_idx_src)
            pbd_idx_dst.add_(pbd_vert_start)

        # MPM-visual: per-entity static face indices + (zero) UVs, remapped into shared vertex space
        cur_vert = mpm_v_vert_start
        cur_tri = mpm_v_tri_start
        for entity in self._mpm_visual_entities:
            n_v = entity.n_vverts
            n_t = entity.n_vfaces
            if n_v == 0 or n_t == 0:
                continue
            # Genesis exposes the static face indices via _vfaces (numpy, local to the entity)
            faces = torch.as_tensor(
                entity._vfaces, dtype=torch.int32, device=self.device
            ).reshape(-1)
            indices_env0[cur_tri * 3 : (cur_tri + n_t) * 3].copy_(faces + cur_vert)
            cur_vert += n_v
            cur_tri += n_t

        # Replicate the static sections to every env (recon sections are rewritten per frame anyway)
        if self._n_envs > 1:
            self._deformable_indices_backend[1:].copy_(indices_env0.unsqueeze(0))

    def _update_geometry_tensors(self):
        """Update geometry buffers each frame for every env: rigid transforms + deformable vertex positions.

        Genesis exposes its state as ``(n_envs, N, ...)`` tensors once transposed, so each section
        is a single ``copy_`` into the matching ``(n_envs, N, ...)`` interop tensor. ``copy_`` also
        performs the float64 to float32 conversion and any CPU to GPU transfer.
        """
        # Get the current frame rigid geometry data from Genesis
        # Genesis 1.5 keeps visual geom poses in the render context: read them through the solver,
        # (n_envs, n_vgeoms, k), a leading env axis added for an unbatched scene
        geom_pos_tensor = self._rigid_solver.get_vgeoms_pos()
        geom_rot_tensor = self._rigid_solver.get_vgeoms_quat()
        if geom_pos_tensor.dim() == 2:
            geom_pos_tensor, geom_rot_tensor = geom_pos_tensor[None], geom_rot_tensor[None]
        if self._geom_pos_tensor_backend is not None:
            self._geom_pos_tensor_backend.copy_(geom_pos_tensor)
            self._geom_rot_tensor_backend.copy_(geom_rot_tensor)

        # Copy deformable vertex positions (all envs) to the pre-allocated views
        if self._fem_solver.is_active and self._num_fem_verts > 0:
            fem_sv, _, _ = self._fem_solver.get_state_render(
                self._fem_solver._sim.cur_substep_local
            )
            fem_src = qd_to_torch(fem_sv, transpose=True, copy=False)
            self._deformable_fem_verts_view.copy_(fem_src)

        if self._pbd_solver.is_active and self._num_pbd_verts > 0:
            pbd_vp, _, _ = self._pbd_solver.get_state_render()
            pbd_src = qd_to_torch(pbd_vp, transpose=True, copy=False)
            self._deformable_pbd_verts_view.copy_(pbd_src)

        # MPM-visual: skinned vertices on GPU (mpm_solver.vverts_render.pos). Topology fixed.
        if self._num_mpm_visual_verts > 0:
            self._mpm_solver.update_render_fields()
            mpm_vverts = qd_to_torch(
                self._mpm_solver.vverts_render.pos, transpose=True, copy=False
            )
            # Shape: (n_envs, total_vverts, 3)
            self._deformable_mpm_visual_verts_view.copy_(mpm_vverts)

        # Particle-recon meshes on the CPU per entity per env, the one section that stays a per-env loop.
        for env_index in range(self._n_envs):
            for slot in self._mpm_recon_slots:
                self._update_recon_slot(slot, env_index)
            for slot in self._sph_recon_slots:
                self._update_recon_slot(slot, env_index)

    def _update_recon_slot(self, slot: _ReconSlot, env_index: int):
        """Reconstruct a particle-fluid surface and stream it into the shared deformable buffer."""
        import numpy as np
        from genesis.utils.particle import particles_to_mesh

        # Get particle positions for this env (numpy)
        poss = slot.entity.get_particles_pos(envs_idx=env_index)
        if hasattr(poss, "cpu"):
            poss = poss.cpu().numpy()
        poss = np.ascontiguousarray(poss.reshape(-1, 3), dtype=np.float32)

        backend = getattr(slot.entity.surface, "recon_backend", "openvdb")
        radius = _particle_solver_radius(slot.solver)
        mesh = particles_to_mesh(poss, radius, backend)

        n_v = int(mesh.vertices.shape[0])
        n_t = int(mesh.faces.shape[0])

        # Clamp to the pre-allocated budget; warn (once) if exceeded so the user can resize.
        if n_v > slot.max_vertices or n_t > slot.max_triangles:
            gs.logger.warning(
                f"Recon reconstruction exceeded budget ({n_v}v/{n_t}t > "
                f"{slot.max_vertices}v/{slot.max_triangles}t); clamping. Coarsen recon voxel scale "
                "or tighten the solver domain."
            )
            n_v = min(n_v, slot.max_vertices)
            n_t = min(n_t, slot.max_triangles)

        if n_v > 0:
            verts = torch.as_tensor(
                mesh.vertices[:n_v], dtype=torch.float32, device=self.device
            )
            self._deformable_verts_backend[
                env_index, slot.vert_start : slot.vert_start + n_v
            ].copy_(verts)

        indices = self._deformable_indices_backend[
            env_index, slot.tri_start * 3 : (slot.tri_start + slot.max_triangles) * 3
        ]
        if n_t > 0:
            # Remap face indices into the shared vertex space (faces are local to the recon mesh)
            faces = torch.as_tensor(
                mesh.faces[:n_t], dtype=torch.int32, device=self.device
            ).reshape(-1)
            indices[: n_t * 3].copy_(faces + slot.vert_start)

        # Pad the budget with degenerate triangles so Nyx needs no per-env live triangle count.
        indices[n_t * 3 :].fill_(slot.vert_start)

    def update_camera_tensor(self, cam_index, pos, lookat, up):
        """Write one camera pose, shared by every env, into the camera buffers.

        Parameters
        ----------
        cam_index : int
            Camera index in the shared tensor.
        pos, lookat, up : array-like (3,)
            Camera pose in Z-up coordinates, applied to all envs.
        """
        cam_pos_t = torch.as_tensor(pos, dtype=torch.float32)
        cam_lookat_t = torch.as_tensor(lookat, dtype=torch.float32)
        cam_up_t = torch.as_tensor(up, dtype=torch.float32)

        transform_mat = gu.pos_lookat_up_to_T(cam_pos_t, cam_lookat_t, cam_up_t)
        cam_quat_zup_wxyz = gu.R_to_quat(transform_mat[..., :3, :3])

        # Broadcast the single pose over the env dimension
        self._cam_pos_tensor_backend[:, cam_index] = cam_pos_t.to(self.device)
        self._cam_rot_tensor_backend[:, cam_index] = cam_quat_zup_wxyz.to(self.device)

    def update_camera_tensors_batched(self, cam_index, pos, lookat, up):
        """Write one camera's per-env poses into the camera buffers in a single batched op.

        Parameters
        ----------
        cam_index : int
            Camera index in the shared tensor.
        pos, lookat, up : torch.Tensor (B, 3)
            Per-env camera pose in Z-up coordinates (e.g. from a rig attachment). ``B`` must
            match the number of envs the renderer was built for.
        """
        pos = torch.as_tensor(pos, dtype=torch.float32, device=self.device)
        lookat = torch.as_tensor(lookat, dtype=torch.float32, device=self.device)
        up = torch.as_tensor(up, dtype=torch.float32, device=self.device)

        transform_mat = gu.pos_lookat_up_to_T(pos, lookat, up)
        cam_quat_zup_wxyz = gu.R_to_quat(transform_mat[..., :3, :3])

        self._cam_pos_tensor_backend[:, cam_index].copy_(pos)
        self._cam_rot_tensor_backend[:, cam_index].copy_(cam_quat_zup_wxyz)

    def _update_camera_tensors(self):
        """Update camera tensors from Genesis Camera objects (Z-up, WXYZ format), all envs at once.

        Only used when no Nyx sensor is registered (camera_defs is None).
        When Nyx sensors are active, they call update_camera_tensor() directly.
        """
        if self._cam_pos_tensor_backend is None:
            return

        # Nyx sensors manage their own cameras via update_camera_tensor()
        if self._camera_defs is not None:
            return

        # Genesis Camera poses are (B, 3) / (B, 4), or (3,) / (4,) for non-batched scenes
        for cam_idx, camera in enumerate(self._cameras):
            cam_pos = torch.as_tensor(
                camera.get_pos(), dtype=torch.float32, device=self.device
            )
            cam_quat = torch.as_tensor(
                camera.get_quat(), dtype=torch.float32, device=self.device
            )  # WXYZ

            self._cam_pos_tensor_backend[:, cam_idx] = cam_pos.reshape(-1, 3)
            self._cam_rot_tensor_backend[:, cam_idx] = cam_quat.reshape(-1, 4)

    def update_scene(self, env_index=None):
        """Sync every Genesis environment's state to the Nyx GPU buffers in one upload.

        Per-frame entry point. Pulls the current rigid-body transforms,
        deformable vertex positions, and (when no Nyx sensor is registered)
        Genesis camera poses for all envs, writes them into the ``(n_envs, ...)``
        tensors that alias Nyx's buffers, waits for the writes and tells Nyx
        the buffers changed, so the whole batch costs a single compute /
        graphics synchronization and no copy.

        MPM-recon entities also get their per-frame surface reconstruction
        run here: particles are pulled to the CPU, meshed via
        :func:`genesis.utils.particle.particles_to_mesh`, and the resulting
        vertices + remapped indices are streamed into the env's slot of the
        shared deformable buffer, the unused tail of the slot being filled
        with degenerate triangles.

        Parameters
        ----------
        env_index : int, optional
            Every env is synced by each call; when given, it only selects the
            env that :meth:`render` returns by default (previous per-env API).

        Notes
        -----
        Z-up (Genesis) to Y-up (Nyx) conversion for per-frame transforms is
        deferred to the Nyx GPU shaders; the tensors uploaded here remain in
        Genesis-native coordinates with WXYZ quaternions.
        """
        # Update camera tensors with current Genesis state (raw Z-up data)
        self._update_camera_tensors()

        # Update all geometry buffers
        self._update_geometry_tensors()

        # The tensors alias Nyx's buffers: wait for the writes, then tell Nyx to re-run its interop
        # dispatches on the next render (the GPU shader handles the Z-up to Y-up conversion)
        self._importer.synchronize()
        self._renderer.update_scene()

        # The next render() / render_all() must re-render the batch
        self._batch_dirty = True
        self._render_env_index = 0 if env_index is None else env_index

    def update(self):
        """Drive the native renderer's per-frame tick (window + animation clock).

        Call once per simulation step, before :meth:`render_all`. When
        :attr:`open_window` is ``True`` this pumps window events; otherwise
        it advances the renderer's internal animation timing.
        """
        self._renderer.update()

    def render_all(self):
        """Render every (env, camera) pair and return the per-camera image batches.

        Runs the whole batch inside Nyx: for each env the interop dispatches
        patch the scene from that env's block of the uploaded buffers, every
        camera renders, and the readbacks land in the packed color buffer that
        :meth:`camera_image` aliases. Nyx waits for the GPU before returning,
        so the images are ready to consume.

        Returns
        -------
        list of torch.Tensor
            One ``(n_envs, H, W, 3)`` uint8 GPU view per camera, in camera
            index order. The views alias the renderer output and are
            overwritten by the next call; copy them to keep a frame.
        """
        if not self._renderer.render_batch():
            gs.raise_exception("NyxRenderer: render_batch failed.")
        self._batch_dirty = False
        return self._camera_views

    def render(self, camera_index=0, env_index=None):
        """Return one camera's image for one env, rendering the batch first if needed.

        Kept for callers of the previous per-env API. The batch is rendered at
        most once per :meth:`update_scene`, so calling this for several
        cameras or envs in a row does not re-render.

        Parameters
        ----------
        camera_index : int, optional
            Index into the registered camera list (matches the order in
            which :class:`NyxCameraSensor` instances were built, or the
            Genesis visualizer's non-debug camera order when no sensors are
            registered). Default 0.
        env_index : int, optional
            Which parallel environment's image to return. Defaults to the env
            last passed to :meth:`update_scene`, or 0.

        Returns
        -------
        torch.Tensor
            ``uint8`` image of shape ``(H, W, 3)`` on :attr:`device`,
            where ``(H, W)`` matches the camera's configured resolution.
            The buffer is owned by the renderer — copy it if you need to
            keep the data past the next render.
        """
        if self._batch_dirty:
            self.render_all()
        if env_index is None:
            env_index = self._render_env_index
        return self._camera_views[camera_index][env_index]

    def pick_pixel(
        self, pair_list, camera_index: int, x: int, y: int
    ) -> (
        tuple[gs.engine.entities.base_entity.Entity, str, tuple[float, float, float]]
        | None
    ):
        """Cast a ray through one pixel and return the entity and hit point.

        Wraps the native :meth:`gs_nyx.nyx_py_renderer.NyxRenderer.pick_pixel`
        and translates Nyx's UUID + Y-up hit location back to Genesis world
        space.

        Parameters
        ----------
        pair_list : list of tuple
            ``(entity, uuid)`` pairs from :class:`NyxSceneExporter`. Used to
            convert the picked UUID back into a Genesis entity.
        camera_index : int
            Camera to cast through. Matches the index used by :meth:`render`.
        x, y : int
            Pixel coordinates with the origin at the top-left of the
            camera's framebuffer.

        Returns
        -------
        tuple or None
            ``None`` if the ray missed all geometry. Otherwise a 3-tuple
            ``(entity, node_name, position)``:

            - ``entity`` — the Genesis entity that was hit
            - ``node_name`` — link / subgeometry name (URDF: link name;
              MJCF: ``"<link>_<vgeom_idx>"``; otherwise empty)
            - ``position`` — world-space hit point as ``(x, y, z)`` in
              Genesis Z-up coordinates
        """
        # Try to intersect with the scene.
        ray_result = nps.float3(0.0, 0.0, 0.0)
        scene_ref = npr.SceneReference()
        trace_result = self._renderer.pick_pixel(
            camera_index, nps.uint2(x, y), ray_result, scene_ref
        )

        # If we actually did hit something, evaluate the intersection data
        if trace_result:
            # Convert the return uuid to a Genesis entity and return the entity, node name, and hit location
            entity = uuid_to_entity(pair_list, scene_ref.targetUUID)
            # Nyx is Y-up, Genesis is Z-up
            return (
                entity,
                scene_ref.nodeName,
                nps.float3_y_up_a_to_z_up(ray_result),
            )

        # If we didn't hit anything, return None
        return None

    def unload_scene(self):
        """Release the loaded scene without shutting down the renderer.

        The native renderer remains alive; another scene can be loaded by
        calling :meth:`build` again with a different scene-description
        path. Most users should call :meth:`destroy` instead.
        """
        self._renderer.unload_scene()

    def destroy(self):
        """Shut down the native renderer and release the interop buffers.

        After this call the wrapper is no longer usable: calling any of
        the per-frame methods will fail. Safe to call from a sensor's
        ``destroy()`` hook.
        """

        # Release the imports before Nyx destroys the buffers behind them, then the compute context.
        self._release_interop_buffers()
        if self._importer is not None:
            self._importer.close()
            self._importer = None

        # Destroy the renderer
        if hasattr(self, "_renderer") and self._renderer is not None:
            self._renderer.shutdown()
            del self._renderer
            self._renderer = None
