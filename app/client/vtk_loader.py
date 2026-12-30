"""NIfTI reference-grid loading and display meshes (not morphometry meshes)."""
from dataclasses import dataclass
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
import vtkmodules.all as vtk
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from scipy import ndimage

if __package__:
    from .case_loader import (
        compute_window_level,
        coverage_palette,
        roi20_palette,
        voxel_to_reslice_plane,
        voxel_to_world_ras,
    )
else:
    from case_loader import (
        compute_window_level,
        coverage_palette,
        roi20_palette,
        voxel_to_reslice_plane,
        voxel_to_world_ras,
    )


@dataclass
class Volume:
    image: object
    affine: np.ndarray
    shape: tuple
    spacing: np.ndarray


def load_volume(path, reference=None, labels=False):
    raw_source = nib.load(str(path), mmap=False)
    try:
        source = raw_source
        if len(source.shape) != 3:
            raise ValueError("需要三维 NIfTI 文件")
        if not np.all(np.isfinite(source.affine)) or abs(np.linalg.det(source.affine[:3, :3])) < 1e-12:
            raise ValueError("NIfTI 空间变换无效")
        if reference is None:
            source = nib.as_closest_canonical(source)
        elif source.shape != reference.shape or not np.allclose(source.affine, reference.affine, atol=1e-4):
            source = resample_from_to(source, (reference.shape, reference.affine), order=0 if labels else 1)
        data = np.asarray(source.dataobj).copy()
        affine = source.affine.copy()
    finally:
        raw_source.uncache()
        del raw_source
    if not np.all(np.isfinite(data)):
        raise ValueError("图像包含非有限数值")
    if labels and (not np.allclose(data, np.rint(data)) or not np.isin(data, range(6)).all()):
        raise ValueError("分割标签必须为 0～5 的整数")
    data = data.astype(np.uint8 if labels else np.float32)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    image = vtk.vtkImageData()
    image.SetDimensions(*data.shape)
    image.SetSpacing(*spacing)
    image.SetOrigin(0, 0, 0)
    image.GetPointData().SetScalars(numpy_to_vtk(data.ravel(order="F"), deep=True))
    return Volume(image, affine, data.shape, spacing)


def world_matrix(volume):
    # vtk image already includes spacing; apply only direction/shear + translation.
    affine = volume.affine.copy()
    affine[:3, :3] /= volume.spacing[None, :]
    matrix = vtk.vtkMatrix4x4()
    for i in range(4):
        for j in range(4):
            matrix.SetElement(i, j, float(affine[i, j]))
    return matrix


def create_surface_actors(volume, labels=range(1, 6)):
    """Return label -> Actor. Exact 0.5 boundary, no geometry smoothing."""
    actors = {}
    colors = [
        (0.84, 0.80, 0.72),  # femur bone: ivory
        (0.18, 0.84, 0.48),  # femoral cartilage: emerald
        (0.62, 0.74, 0.86),  # tibia bone: cool slate-blue
        (0.94, 0.84, 0.24),  # medial tibial cartilage: warm yellow
        (0.26, 0.76, 0.94),  # lateral tibial cartilage: sky cyan
    ]
    for label in labels:
        threshold = vtk.vtkImageThreshold()
        threshold.SetInputData(volume.image)
        threshold.ThresholdBetween(label, label)
        threshold.SetInValue(1)
        threshold.SetOutValue(0)
        threshold.SetOutputScalarTypeToUnsignedChar()
        pad = vtk.vtkImageConstantPad()
        pad.SetInputConnection(threshold.GetOutputPort())
        e = volume.image.GetExtent()
        pad.SetOutputWholeExtent(e[0]-1, e[1]+1, e[2]-1, e[3]+1, e[4]-1, e[5]+1)
        pad.SetConstant(0)
        mc = vtk.vtkMarchingCubes()
        mc.SetInputConnection(pad.GetOutputPort())
        mc.SetValue(0, .5)
        mc.ComputeNormalsOn()
        mc.Update()
        if mc.GetOutput().GetNumberOfPoints() == 0:
            continue
        poly = vtk.vtkPolyData()
        poly.DeepCopy(mc.GetOutput())
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.ScalarVisibilityOff()
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.SetUserMatrix(world_matrix(volume))
        prop = actor.GetProperty()
        prop.SetColor(*colors[label-1])
        prop.SetOpacity(.7)
        actors[label] = actor
    return actors


def create_template_cartilage_actors(volume):
    """Display-only template cartilage in patient world coordinates."""
    actors = create_surface_actors(volume, labels=(2, 4, 5))
    for actor in actors.values():
        actor.GetProperty().SetColor(.8, .25, 1.)
        actor.GetProperty().SetOpacity(.35)
    return actors


def load_coverage_actors(path):
    """Read world-RAS metric geometry. No affine, smoothing or marching cubes."""
    from pathlib import Path
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    poly = reader.GetOutput()
    n = poly.GetNumberOfCells()
    if reader.GetErrorCode() or n == 0 or poly.GetNumberOfPoints() == 0:
        raise ValueError("分析网格为空或 VTP 无法读取")
    if poly.GetNumberOfPolys() != n:
        raise ValueError("分析网格必须只包含表面面片")
    arrays = {}
    for name, allowed in (("coverage_class", [0, 1, 2]), ("bone_label", [1, 3])):
        array = poly.GetCellData().GetArray(name)
        if array is None or array.GetNumberOfComponents() != 1 or array.GetNumberOfTuples() != n:
            raise ValueError(f"VTP 缺少有效的面片属性：{name}")
        values = vtk_to_numpy(array)
        if not np.isin(values, allowed).all():
            raise ValueError(f"VTP 属性 {name} 包含未知分类")
        arrays[name] = values
    if not np.isfinite(vtk_to_numpy(poly.GetPoints().GetData())).all():
        raise ValueError("分析网格坐标无效")
    # Deterministic colors from categorical CELL labels; no interpolated point labels.
    rgb = coverage_palette()[arrays["coverage_class"].astype(int)]
    colors = numpy_to_vtk(rgb, deep=True)
    colors.SetName("coverage_rgb")
    poly.GetCellData().AddArray(colors)
    actors = {}
    for label in (1, 3):
        ids = np.flatnonzero(arrays["bone_label"] == label)
        if not len(ids):
            continue
        cell_ids = vtk.vtkIdList()
        for i in ids:
            cell_ids.InsertNextId(int(i))
        extract = vtk.vtkExtractCells()
        extract.SetInputData(poly)
        extract.SetCellList(cell_ids)
        geometry = vtk.vtkGeometryFilter()
        geometry.SetInputConnection(extract.GetOutputPort())
        geometry.Update()
        surface = vtk.vtkPolyData()
        surface.DeepCopy(geometry.GetOutput())
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(surface)
        mapper.SetScalarModeToUseCellFieldData()
        mapper.SelectColorArray("coverage_rgb")
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetOpacity(1.0)
        actor.GetProperty().SetAmbient(.35)
        actor.GetProperty().SetDiffuse(.65)
        actor._coverage_surface = surface
        actors[label] = actor
    return actors


def load_roi20_actors(femur_vtp_path, tibia_vtp_path):
    """Load femur/tibia thickness VTPs colored by categorical 20-subregion roi_id (non-red)."""
    from pathlib import Path

    palette = roi20_palette()
    actors = {}
    for path, bone_label in ((femur_vtp_path, 1), (tibia_vtp_path, 3)):
        if not path or not Path(path).is_file():
            continue
        reader = vtk.vtkXMLPolyDataReader()
        reader.SetFileName(str(path))
        reader.Update()
        poly = reader.GetOutput()
        n = poly.GetNumberOfCells()
        if reader.GetErrorCode() or n == 0 or poly.GetNumberOfPolys() != n:
            continue
        roi_arr = poly.GetCellData().GetArray("roi_id")
        if roi_arr is None or roi_arr.GetNumberOfComponents() != 1 or roi_arr.GetNumberOfTuples() != n:
            continue
        roi_vals = vtk_to_numpy(roi_arr).copy().astype(np.int32)
        if not np.isin(roi_vals, range(21)).all():
            continue
        surface = vtk.vtkPolyData()
        surface.DeepCopy(poly)
        rgb = palette[roi_vals]
        colors = numpy_to_vtk(rgb, deep=True)
        colors.SetName("roi20_rgb")
        surface.GetCellData().RemoveArray("roi20_rgb")
        surface.GetCellData().AddArray(colors)

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(surface)
        mapper.SetScalarModeToUseCellFieldData()
        mapper.SelectColorArray("roi20_rgb")
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetOpacity(1.0)
        actor.GetProperty().SetAmbient(0.40)
        actor.GetProperty().SetDiffuse(0.60)
        actor._roi_surface = surface
        pick_arrays = {"roi_id": roi_vals}
        for key in ("coverage_class", "thickness_mm", "thickness_valid", "fcl_percent", "fcl_valid"):
            arr = surface.GetCellData().GetArray(key)
            if arr is not None and arr.GetNumberOfTuples() == n:
                pick_arrays[key] = vtk_to_numpy(arr).copy()
        actor._roi_arrays = pick_arrays
        actors[bone_label] = actor
    return actors


def create_slice_actors(volume):
    """Reference-grid central slices; oblique acquisitions remain grid-aligned."""
    center = (np.asarray(volume.shape) // 2) * volume.spacing
    directions = {
        "x": (0, 1, 0, 0, 0, 1, 1, 0, 0),
        "y": (1, 0, 0, 0, 0, 1, 0, 1, 0),
        "z": (1, 0, 0, 0, 1, 0, 0, 0, 1),
    }
    

    values = vtk_to_numpy(
        volume.image.GetPointData().GetScalars()
    )

    # 排除常见的零背景，以组织灰度估计显示范围
    valid = values[np.isfinite(values) & (values > 0)]

    if valid.size:
        lo, hi = np.percentile(valid, [1, 99])
    else:
        lo, hi = volume.image.GetScalarRange()

    window = max(float(hi - lo), 1.0)
    level = float((lo + hi) / 2)
    actors = {}
    for axis, direction in directions.items():
        reslice = vtk.vtkImageReslice()
        reslice.SetInputData(volume.image)
        reslice.SetOutputDimensionality(2)
        reslice.SetResliceAxesDirectionCosines(*direction)
        reslice.SetResliceAxesOrigin(*center)
        reslice.SetInterpolationModeToLinear()
        # Fix in-plane geometry so moving through slices does not move the image.
        reslice.Update()
        grid = reslice.GetOutput()
        origin, spacing, extent = grid.GetOrigin(), grid.GetSpacing(), grid.GetExtent()
        reslice.SetOutputOrigin(*origin)
        reslice.SetOutputSpacing(*spacing)
        reslice.SetOutputExtent(*extent)
        mapper = vtk.vtkImageSliceMapper()
        mapper.SetInputConnection(reslice.GetOutputPort())
        actor = vtk.vtkImageSlice()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColorWindow(window)
        actor.GetProperty().SetColorLevel(level)
        actor._default_window = window
        actor._default_level = level
        actor._reslice = reslice
        actors[axis] = actor
    return actors


def reset_slice_window_level(slice_actors):
    """Restore each 2D slice actor's initial percentile window/level."""
    for actor in slice_actors.values():
        if hasattr(actor, "_default_window") and hasattr(actor, "_default_level"):
            actor.GetProperty().SetColorWindow(actor._default_window)
            actor.GetProperty().SetColorLevel(actor._default_level)


def adjust_slice_window_level(slice_actors, dx, dy):
    """Synchronously adjust window/level across all 2D slice actors from mouse drag."""
    if not slice_actors:
        return None
    first = next(iter(slice_actors.values()))
    prop = first.GetProperty()
    base_w = getattr(first, "_default_window", prop.GetColorWindow())
    new_w, new_l = compute_window_level(prop.GetColorWindow(), prop.GetColorLevel(), dx, dy, base_w)
    for actor in slice_actors.values():
        actor.GetProperty().SetColorWindow(new_w)
        actor.GetProperty().SetColorLevel(new_l)
    return (new_w, new_l)


def center_slice_camera_on_voxel(renderer, axis, volume, indices):
    """Pan a 2D slice camera so the given voxel sits at the viewport center (preserving zoom)."""
    if renderer is None or volume is None:
        return
    u, v = voxel_to_reslice_plane(axis, indices, volume.shape, volume.spacing)
    cam = renderer.GetActiveCamera()
    pos = cam.GetPosition()
    cam.SetFocalPoint(u, v, 0.0)
    cam.SetPosition(u, v, pos[2])
    renderer.ResetCameraClippingRange()


def nudge_3d_camera(renderer, direction, step_deg=10.0):
    """Orbit the 3D perspective camera by a fixed angle step (Mimics arrow-key orbit)."""
    if renderer is None:
        return
    cam = renderer.GetActiveCamera()
    step = float(step_deg)
    if direction == "left":
        cam.Azimuth(-step)
    elif direction == "right":
        cam.Azimuth(step)
    elif direction == "up":
        cam.Elevation(step)
        cam.OrthogonalizeViewUp()
    elif direction == "down":
        cam.Elevation(-step)
        cam.OrthogonalizeViewUp()
    renderer.ResetCameraClippingRange()


def create_template_overlays(volume, base_actors):
    return create_cartilage_overlays(volume, base_actors, (.8, .25, 1.), 1)


def create_patient_overlays(volume, base_actors):
    """Distinct per-cartilage colors: FC green, MTC yellow, LTC orange."""
    color_map = {
        2: (0.15, 0.90, 0.35),
        4: (0.95, 0.85, 0.20),
        5: (0.95, 0.55, 0.15),
    }
    return create_cartilage_overlays(volume, base_actors, color_map, 2)


def create_bone_contour_overlays(volume, base_actors, color, layer):
    """Build 1-voxel 3D bone surface contour overlays aligned to the MRI reference grid."""
    scalars = vtk_to_numpy(volume.image.GetPointData().GetScalars()).reshape(volume.shape, order="F")
    contour = np.zeros(volume.shape, dtype=np.uint8)
    struct = ndimage.generate_binary_structure(3, 1)
    for bone_label in (1, 3):
        mask = scalars == bone_label
        if not np.any(mask):
            continue
        shell = mask & ~ndimage.binary_erosion(mask, structure=struct, border_value=0)
        contour[shell] = bone_label
    contour_img = vtk.vtkImageData()
    contour_img.SetDimensions(*volume.shape)
    contour_img.SetSpacing(*volume.spacing)
    contour_img.SetOrigin(0, 0, 0)
    contour_img.GetPointData().SetScalars(numpy_to_vtk(contour.ravel(order="F"), deep=True))

    lut = vtk.vtkLookupTable()
    lut.SetNumberOfTableValues(6)
    lut.SetTableRange(0, 5)
    lut.Build()
    for label in range(6):
        lut.SetTableValue(label, *color, 1.0 if label in (1, 3) else 0.0)

    overlays = {}
    for axis, base in base_actors.items():
        reference = base._reslice
        reference.Update()
        grid = reference.GetOutput()
        reslice = vtk.vtkImageReslice()
        reslice.SetInputData(contour_img)
        reslice.SetOutputDimensionality(2)
        reslice.SetResliceAxes(reference.GetResliceAxes())
        reslice.SetOutputOrigin(*grid.GetOrigin())
        reslice.SetOutputSpacing(*grid.GetSpacing())
        reslice.SetOutputExtent(*grid.GetExtent())
        reslice.SetInterpolationModeToNearestNeighbor()
        colors = vtk.vtkImageMapToColors()
        colors.SetInputConnection(reslice.GetOutputPort())
        colors.SetLookupTable(lut)
        colors.SetOutputFormatToRGBA()
        mapper = vtk.vtkImageSliceMapper()
        mapper.SetInputConnection(colors.GetOutputPort())
        actor = vtk.vtkImageSlice()
        actor.SetMapper(mapper)
        actor.GetProperty().SetLayerNumber(layer)
        actor.GetProperty().SetInterpolationTypeToNearest()
        actor.GetProperty().SetOpacity(0.95)
        actor._reslice = reslice
        overlays[axis] = actor
    return overlays


def create_cartilage_overlays(volume, base_actors, color, layer):
    """Template/patient labels must already be resampled onto the MRI reference grid."""
    lut = vtk.vtkLookupTable()
    lut.SetNumberOfTableValues(6)
    lut.SetTableRange(0, 5)
    lut.Build()
    for label in range(6):
        if isinstance(color, dict):
            rgb = color.get(label)
            if rgb is not None:
                lut.SetTableValue(label, *rgb, 1.0)
            else:
                lut.SetTableValue(label, 0.0, 0.0, 0.0, 0.0)
        else:
            lut.SetTableValue(label, *color, 1. if label in (2, 4, 5) else 0.)
    overlays = {}
    for axis, base in base_actors.items():
        reference = base._reslice
        reference.Update()
        grid = reference.GetOutput()
        reslice = vtk.vtkImageReslice()
        reslice.SetInputData(volume.image)
        reslice.SetOutputDimensionality(2)
        reslice.SetResliceAxes(reference.GetResliceAxes())
        reslice.SetOutputOrigin(*grid.GetOrigin())
        reslice.SetOutputSpacing(*grid.GetSpacing())
        reslice.SetOutputExtent(*grid.GetExtent())
        reslice.SetInterpolationModeToNearestNeighbor()
        colors = vtk.vtkImageMapToColors()
        colors.SetInputConnection(reslice.GetOutputPort())
        colors.SetLookupTable(lut)
        colors.SetOutputFormatToRGBA()
        mapper = vtk.vtkImageSliceMapper()
        mapper.SetInputConnection(colors.GetOutputPort())
        actor = vtk.vtkImageSlice()
        actor.SetMapper(mapper)
        actor.GetProperty().SetLayerNumber(layer)
        actor.GetProperty().SetInterpolationTypeToNearest()
        actor.GetProperty().SetOpacity(.4)
        actor._reslice = reslice
        overlays[axis] = actor
    return overlays


def set_slice_index(volume, axis, index, base_actor, overlay_actor=None):
    """Zero-based reference-grid slice; keep MRI and label reslices together."""
    dimension = {"x": 0, "y": 1, "z": 2}[axis]
    index = int(index)
    if not 0 <= index < volume.shape[dimension]:
        raise ValueError("切片序号超出影像范围")
    origin = list(base_actor._reslice.GetResliceAxesOrigin())
    origin[dimension] = index * float(volume.spacing[dimension])
    base_actor._reslice.SetResliceAxesOrigin(*origin)
    base_actor._reslice.Modified()
    if overlay_actor is None:
        return
    overlays = overlay_actor if isinstance(overlay_actor, (list, tuple)) else (overlay_actor,)
    axes = base_actor._reslice.GetResliceAxes()
    for actor in overlays:
        if actor is not None:
            actor._reslice.SetResliceAxes(axes)
            actor._reslice.Modified()


# Color-coding for orthogonal MPR crosshair lines (matches Mimics/Slicer conventions)
_CROSSHAIR_COLORS = {
    "x": (0.96, 0.62, 0.26),  # Sagittal-X plane (#f59e42)
    "y": (0.20, 0.83, 0.60),  # Coronal-Y plane (#34d399)
    "z": (0.22, 0.74, 0.97),  # Axial-Z plane (#38bdf8)
}


def display_to_slice_plane(renderer, dx, dy):
    """Project a VTK display coordinate (dx, dy) onto the z=0 2D slice plane."""
    if renderer is None:
        return None
    pts = []
    for depth in (0.0, 1.0):
        renderer.SetDisplayPoint(float(dx), float(dy), depth)
        renderer.DisplayToWorld()
        wx, wy, wz, ww = renderer.GetWorldPoint()
        if abs(ww) < 1e-12:
            return None
        pts.append((wx / ww, wy / ww, wz / ww))
    p0, p1 = pts
    dz = p1[2] - p0[2]
    if abs(dz) < 1e-12:
        return (float(p0[0]), float(p0[1]))
    t = -p0[2] / dz
    return (float(p0[0] + t * (p1[0] - p0[0])), float(p0[1] + t * (p1[1] - p0[1])))


def _make_line_actor(color):
    line = vtk.vtkLineSource()
    line.SetPoint1(0.0, 0.0, 0.5)
    line.SetPoint2(0.0, 0.0, 0.5)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(line.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetLineWidth(1.5)
    actor.GetProperty().SetOpacity(0.85)
    actor.PickableOff()
    actor._line_source = line
    return actor


def create_crosshair_actors(slice_actors):
    """Create vertical and horizontal MPR crosshair line actors for each 2D view."""
    # On each view (axis), vertical line represents the u-axis plane, horizontal represents the v-axis plane.
    axis_planes = {
        "x": ("y", "z"),
        "y": ("x", "z"),
        "z": ("x", "y"),
    }
    crosshairs = {}
    for axis, (u_plane, v_plane) in axis_planes.items():
        base = slice_actors.get(axis)
        if base is None:
            continue
        base._reslice.Update()
        bounds = base._reslice.GetOutput().GetBounds()
        vline = _make_line_actor(_CROSSHAIR_COLORS[u_plane])
        hline = _make_line_actor(_CROSSHAIR_COLORS[v_plane])
        vline._bounds = bounds
        hline._bounds = bounds
        crosshairs[axis] = (vline, hline)
    return crosshairs


def update_crosshair_actors(crosshair_actors, volume, indices, visible=True):
    """Reposition all 2D orthogonal crosshair lines to match voxel (ix, iy, iz)."""
    for axis, pair in crosshair_actors.items():
        vline, hline = pair
        vline.SetVisibility(bool(visible))
        hline.SetVisibility(bool(visible))
        if not visible or volume is None:
            continue
        u, v = voxel_to_reslice_plane(axis, indices, volume.shape, volume.spacing)
        umin, umax, vmin, vmax = vline._bounds[:4]
        vline._line_source.SetPoint1(u, vmin, 0.5)
        vline._line_source.SetPoint2(u, vmax, 0.5)
        vline._line_source.Modified()
        hline._line_source.SetPoint1(umin, v, 0.5)
        hline._line_source.SetPoint2(umax, v, 0.5)
        hline._line_source.Modified()


def create_3d_cursor_actor(radius=1.8):
    """Create a small amber sphere marker showing the synchronized crosshair point in 3D."""
    sphere = vtk.vtkSphereSource()
    sphere.SetRadius(float(radius))
    sphere.SetThetaResolution(16)
    sphere.SetPhiResolution(16)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(sphere.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(0.96, 0.62, 0.26)
    actor.GetProperty().SetAmbient(0.6)
    actor.GetProperty().SetDiffuse(0.4)
    actor.PickableOff()
    actor.SetVisibility(False)
    actor._sphere_source = sphere
    return actor


def update_3d_cursor_actor(actor, volume, indices, visible=True):
    """Move the 3D crosshair cursor sphere to the world RAS coordinate of voxel indices."""
    if actor is None:
        return
    if not visible or volume is None:
        actor.SetVisibility(False)
        return
    wx, wy, wz = voxel_to_world_ras(indices, volume.affine)
    actor.SetPosition(wx, wy, wz)
    actor.SetVisibility(True)


def sample_volume_voxel(volume, indices):
    """Read the scalar value at integer voxel indices (ix, iy, iz), or None if invalid."""
    if volume is None:
        return None
    ix, iy, iz = int(indices[0]), int(indices[1]), int(indices[2])
    if not (0 <= ix < volume.shape[0] and 0 <= iy < volume.shape[1] and 0 <= iz < volume.shape[2]):
        return None
    return float(volume.image.GetScalarComponentAsDouble(ix, iy, iz, 0))


def fit_slice_camera(renderer, slice_actor, widget=None, margin=1.03):
    """Use tight orthographic projection so a 2D MRI slice fills its viewport."""
    if renderer is None or slice_actor is None:
        return
    slice_actor._reslice.Update()
    umin, umax, vmin, vmax = slice_actor._reslice.GetOutput().GetBounds()[:4]
    cu = 0.5 * (umin + umax)
    cv = 0.5 * (vmin + vmax)
    bw = max(1e-3, umax - umin)
    bh = max(1e-3, vmax - vmin)

    aspect = 1.2
    if widget is not None:
        rw_w, rw_h = widget.GetRenderWindow().GetSize()
        if rw_w > 1 and rw_h > 1:
            aspect = float(rw_w) / float(rw_h)
        elif widget.width() > 1 and widget.height() > 1:
            aspect = float(widget.width()) / float(widget.height())

    cam = renderer.GetActiveCamera()
    cam.ParallelProjectionOn()
    cam.SetFocalPoint(cu, cv, 0.0)
    cam.SetPosition(cu, cv, max(bw, bh) * 2.0 + 10.0)
    cam.SetViewUp(0.0, 1.0, 0.0)
    scale = max(bh * 0.5, (bw * 0.5) / max(0.1, aspect)) * float(margin)
    cam.SetParallelScale(max(2.0, scale))
    renderer.ResetCameraClippingRange()


def zoom_camera(renderer, factor, is_3d=False):
    """Zoom a 2D orthographic slice camera or a 3D perspective camera."""
    if renderer is None:
        return
    f = float(factor)
    if f <= 0:
        return
    cam = renderer.GetActiveCamera()
    if is_3d:
        cam.Dolly(f)
    else:
        cam.ParallelProjectionOn()
        new_scale = max(2.0, min(600.0, cam.GetParallelScale() / f))
        cam.SetParallelScale(new_scale)
    renderer.ResetCameraClippingRange()
