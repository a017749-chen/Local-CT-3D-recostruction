"""3D Marching Cubes mesh reconstruction and offline WebGL HTML viewer generation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import plotly.graph_objects as go
from PIL import Image, ImageDraw, ImageColor
from scipy import ndimage, sparse
from skimage.measure import marching_cubes

from geometry_guard import require_same_grid
from liver3d.labels import COUINAUD_TUMOR
from liver3d.spatial import SLICE_STACK, source_ras_affine

DEFAULT_LABEL_STYLES: dict[int, tuple[str, str, float, int]] = {
    1: ("肝臟 (Liver)", "#e89980", 0.26, 1),
    2: ("🔴 腫瘤 (Tumor / 主病灶)", "#ff2a2a", 1.00, 1),
    3: ("🟠 疑似病灶 (Lesion S4a/S8)", "#ff7b00", 0.95, 1),
    4: ("🟢 膽囊 (Gallbladder)", "#00d66c", 0.92, 1),
    5: ("🔵 門靜脈系統 (Portal Vein)", "#00b4ff", 0.95, 1),
    6: ("🟣 肝靜脈與下腔靜脈 (HV & IVC)", "#7b61ff", 0.92, 1),
    7: ("🌸 腹主動脈 (Aorta)", "#e63976", 0.90, 1),
    8: ("🟡 第8段 / 輔助結構", "#facc15", 0.85, 1),
    9: ("肝內血管 (Intrahepatic Vessels)", "#6de2ff", 0.82, 1),
}

COUINAUD_LABEL_STYLES: dict[int, tuple[str, str, float, int]] = {
    1: ("Couinaud S1 (尾狀葉)", "#f43f5e", 0.65, 1),
    2: ("Couinaud S2 (左外側上段)", "#fb923c", 0.65, 1),
    3: ("Couinaud S3 (左外側下段)", "#facc15", 0.65, 1),
    4: ("Couinaud S4 (左內側段)", "#4ade80", 0.65, 1),
    5: ("Couinaud S5 (右前下段)", "#2dd4bf", 0.65, 1),
    6: ("Couinaud S6 (右後下段)", "#38bdf8", 0.65, 1),
    7: ("Couinaud S7 (右後上段)", "#818cf8", 0.65, 1),
    8: ("Couinaud S8 (右前上段)", "#e879f9", 0.65, 1),
    COUINAUD_TUMOR: ("腫瘤 (Tumor)", "#ff2a2a", 0.95, 1),
}


def _smooth_surface(vertices, faces, affine, passes=4):
    """Taubin smoothing in world space, bounded relative to the original voxel grid."""
    edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, ::2]))
    graph = sparse.csr_matrix((np.ones(len(edges), dtype=np.float32), tuple(edges.T)),
                              shape=(len(vertices), len(vertices)))
    graph = graph.maximum(graph.T)
    graph.data.fill(1)
    degree = np.maximum(1, graph.sum(axis=1).A)
    basis = affine[:3, :3]
    points = vertices @ basis.T
    for _ in range(passes):
        for weight in (0.5, -0.53):
            points += weight * ((graph @ points) / degree - points)
    delta = points @ np.linalg.inv(basis).T - vertices
    distance = np.linalg.norm(delta, axis=1, keepdims=True)
    displacement_mm = np.linalg.norm(delta @ basis.T, axis=1, keepdims=True)
    # Thick slices must not allow a large physical displacement along z.
    limit_mm = 0.4 * np.linalg.norm(basis, axis=0).min()
    return vertices + delta / np.maximum(1, np.maximum(distance / 0.4, displacement_mm / limit_mm))


def _mesh_in_voxels(mask, z_up, step_size, affine, smooth=True):
    # Extract at native resolution before smoothing. A volume blur can erase
    # one-voxel branches or the thin edge of a lobe before triangulation.
    box = ndimage.find_objects(mask.view(np.uint8), max_label=1)[0]
    if box is None:
        return None
    offset = np.array([sl.start for sl in box])
    sampled = mask[box].astype(np.float32)
    if z_up > 1:
        sampled = ndimage.affine_transform(
            sampled, np.diag([1.0, 1.0, 1.0 / z_up]),
            output_shape=(*sampled.shape[:2], (sampled.shape[2] - 1) * z_up + 1),
            order=1,
        )
    # Pad in native z units so that terminal caps retain their half-voxel extent.
    padded = np.pad(sampled, ((1, 1), (1, 1), (z_up, z_up)), mode="linear_ramp")
    vertices, faces, _, _ = marching_cubes(
        padded, level=0.5, step_size=step_size, allow_degenerate=False,
    )
    vertices[:, 2] /= z_up
    vertices = vertices - 1 + offset
    if smooth:
        vertices = _smooth_surface(vertices, faces, affine)
    return vertices, faces


def _draw_mesh_section(draw: ImageDraw.ImageDraw, vertices: np.ndarray, faces: np.ndarray, z: int, color):
    above = vertices[:, 2][faces] > z
    triangles = vertices[faces[above.any(axis=1) & ~above.all(axis=1)]]
    ends = np.roll(triangles, -1, axis=1)
    crossings = (triangles[:, :, 2] > z) != (ends[:, :, 2] > z)
    starts, ends = triangles[crossings], ends[crossings]
    fraction = (z - starts[:, 2]) / (ends[:, 2] - starts[:, 2])
    xy = starts[:, :2] + (ends[:, :2] - starts[:, :2]) * fraction[:, None]
    for a, b in xy.reshape(-1, 2, 2):
        draw.line([tuple(a), tuple(b)], fill=color, width=2)


def _write_slice_review(ct_img, slices, meshes, path: Path, is_8bit: bool) -> None:
    tile = 280
    cols = min(3, len(slices))
    rows = (len(slices) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 24)), "#0b1120")
    caption = ImageDraw.Draw(sheet)
    depth = ct_img.shape[2]
    source_data = np.asanyarray(ct_img.dataobj)
    for i, k in enumerate(slices):
        source = np.asarray(source_data[:, :, k], dtype=np.float32).T
        if not is_8bit:
            source = (source + 100) * (255.0 / 400.0)
        frame = Image.fromarray(np.clip(source, 0, 255).astype(np.uint8)).convert("RGB")
        draw = ImageDraw.Draw(frame)
        for vertices, faces, color in meshes:
            _draw_mesh_section(draw, vertices, faces, k, ImageColor.getrgb(color))
        frame.thumbnail((tile - 8, tile - 8), Image.Resampling.LANCZOS)
        x = i % cols * tile
        y = i // cols * (tile + 24)
        sheet.paste(frame, (x + (tile - frame.width) // 2, y + (tile - frame.height) // 2))
        caption.text((x + 8, y + tile + 2), f"Source slice {k + 1} / {depth}", fill="#e2e8f0")
    sheet.save(path, format="PNG")


def reconstruct_3d_from_nifti(
    ct_nifti_path: str | Path,
    mask_nifti_path: str | Path,
    output_dir: str | Path,
    label_styles: dict[int, tuple[str, str, float, int]] | None = None,
    title: str = "本機肝臟與腫瘤 3D 重建模型",
    *,
    expected_labels: tuple[int, ...] = (),
    input_type: str = "nifti",
    geometry_source: str = "image_header",
    smooth: bool = True,
    liver_layer_path: Path | None = None,
) -> dict[str, Any]:
    """Validate grid alignment, extract smoothed 3D meshes, and export Plotly WebGL HTML + JSON summary."""
    ct_img = nib.load(str(ct_nifti_path))
    seg_img = nib.load(str(mask_nifti_path))
    require_same_grid(ct_img.shape, ct_img.affine, seg_img.shape, seg_img.affine)

    seg_xyz = np.asarray(seg_img.dataobj, dtype=np.int32)
    affine = source_ras_affine(ct_img, input_type)
    dx, dy, dz = nib.affines.voxel_sizes(affine)
    determinant = np.linalg.det(affine[:3, :3])
    voxel_ml = abs(determinant) / 1000.0
    is_8bit = input_type == SLICE_STACK
    measured = not is_8bit and geometry_source == "image_header"
    styles = label_styles or DEFAULT_LABEL_STYLES

    z_dim = seg_xyz.shape[2]
    z_up = max(1, min(4, int(round(dz / max(min(dx, dy), 0.3) / 1.5))))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "3d_liver_tumor_viewer.html"
    summary_path = out_dir / "reconstruction_summary.json"
    review_path = out_dir / "source_slice_review.png"

    fig = go.Figure()
    stats: dict[str, Any] = {}
    lbl_x, lbl_y, lbl_z, lbl_txt, lbl_col = [], [], [], [], []
    review_meshes = []
    review_slices = {0, z_dim // 2, z_dim - 1}

    present_labels = [int(v) for v in np.unique(seg_xyz) if v > 0]

    liver_layer = None
    if liver_layer_path is not None:
        layer = nib.load(liver_layer_path)
        require_same_grid(ct_img.shape, ct_img.affine, layer.shape, layer.affine)
        liver_layer = np.asarray(layer.dataobj) > 0
        if 1 not in present_labels and liver_layer.any():
            present_labels.append(1)

    # Draw higher-priority targets first, liver shell last
    ordered_labels = sorted(present_labels, key=lambda k: (k == 1, k))

    for lid in ordered_labels:
        mask = liver_layer if lid == 1 and liver_layer is not None else seg_xyz == lid
        vox = int(mask.sum())
        name, color, opacity, step_sz = styles.get(lid, (f"Label {lid}", "#38bdf8", 0.85, 1))
        surface = _mesh_in_voxels(mask, z_up, step_sz, affine, smooth) if vox >= 8 else None
        if surface is None:
            continue
        vertices, faces = surface
        if determinant < 0:
            faces = faces[:, ::-1]
        x, y, z = nib.affines.apply_affine(affine, vertices).T
        review_meshes.append((vertices, faces, color))
        review_slices.add(int(np.count_nonzero(mask, axis=(0, 1)).argmax()))
        if lid == 1:
            # Include the slice with the furthest patient-left extent.
            review_slices.add(int(vertices[x.argmin(), 2].round().clip(0, z_dim - 1)))


        center = nib.affines.apply_affine(affine, np.argwhere(mask).mean(axis=0))
        volume = vox * voxel_ml
        volume_ml = round(volume, 2) if measured else None
        diameter_mm = round(2.0 * (3.0 * volume * 1000.0 / (4.0 * np.pi)) ** (1.0 / 3.0), 1) if measured else None

        stats[f"label_{lid}"] = {
            "label_id": lid,
            "name": name,
            "voxels": vox,
            "volume_ml": volume_ml,
            "equivalent_sphere_diameter_mm": diameter_mm,
            "centroid_mm_xyz": np.round(center, 3).tolist() if measured else None,
            "mesh_vertices": len(vertices),
            "mesh_faces": int(len(faces)),
        }

        hover = f"<b>{name}</b>"
        if measured:
            hover += f"<br>體積 {volume_ml:.2f} mL<br>等效球徑 {diameter_mm:.1f} mm"
        fig.add_trace(
            go.Mesh3d(
                x=x,
                y=y,
                z=z,
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                color=color,
                opacity=opacity,
                name=name,
                hovertext=hover,
                hoverinfo="text",
                showlegend=True,
                flatshading=False,
                lighting=dict(ambient=0.45, diffuse=0.82, specular=0.40, roughness=0.30, fresnel=0.18),
                lightposition=dict(x=120, y=-180, z=250),
            )
        )

        if lid != 1:
            lbl_x.append(center[0])
            lbl_y.append(center[1])
            lbl_z.append(center[2])
            short = name.split(" (")[0]
            lbl_txt.append(f"<b>{short}</b>")
            lbl_col.append(color)

    if lbl_x:
        fig.add_trace(
            go.Scatter3d(
                x=lbl_x,
                y=lbl_y,
                z=lbl_z,
                mode="markers+text",
                text=lbl_txt,
                textposition="top center",
                textfont=dict(size=12, color="#f8fafc", family="Microsoft JhengHei, sans-serif"),
                marker=dict(size=5, color=lbl_col, line=dict(color="#ffffff", width=1.5)),
                name="🏷️ 3D 解剖標示",
                hoverinfo="text",
                showlegend=True,
            )
        )

    reconstructed = {structure["label_id"] for structure in stats.values()}
    def label_name(lid):
        return styles[lid][0] if lid in styles else f"Label {lid}"
    missing = [{"label_id": lid, "name": label_name(lid)} for lid in expected_labels if lid not in reconstructed]
    unrendered = [{"label_id": lid, "name": label_name(lid)} for lid in present_labels if lid not in reconstructed]
    warnings = []
    if missing:
        warnings.append("本次未建立表面：" + "、".join(label["name"] for label in missing) + "。請回到來源切片覆核。")
    if 1 in reconstructed and styles.get(1) == DEFAULT_LABEL_STYLES[1] and stats["label_1"]["voxels"] < 100:
        warnings.append("肝臟遮罩過小，請重新核對影像序列與分割結果。")
    if unrendered:
        warnings.append("部分標籤有體素，但未形成可顯示的表面。")
    if is_8bit:
        warnings.append("8-bit 影像採用估計比例及方向，請逐張覆核左肝邊緣、病灶與血管。")
    elif not measured:
        warnings.append("來源影像的座標單位或方向未設定，比例供顯示。")
    status = "no_surface" if not stats else "review_required" if warnings else "complete"
    if status == "no_surface":
        warnings.insert(0, "分割已結束，沒有可顯示的構造表面。")

    cam_ap = dict(eye=dict(x=0.0, y=2.0, z=0.22), center=dict(x=0, y=0, z=0), up=dict(x=0, y=0, z=1))
    cam_vis = dict(eye=dict(x=0.75, y=1.55, z=-1.35), center=dict(x=0, y=0, z=0), up=dict(x=0, y=0, z=1))
    cam_rao = dict(eye=dict(x=1.85, y=1.10, z=0.25), center=dict(x=0, y=0, z=0), up=dict(x=0, y=0, z=1))
    cam_sup = dict(eye=dict(x=0.0, y=0.0, z=2.15), center=dict(x=0, y=0, z=0), up=dict(x=0, y=1, z=0))
    cam_left = dict(eye=dict(x=-1.65, y=1.1, z=0.38), up=dict(x=0, y=0, z=1))
    controls = []
    if 1 in reconstructed and styles.get(1) == DEFAULT_LABEL_STYLES[1]:
        shell = [list(stats).index("label_1")]
        controls = [dict(
            type="buttons", direction="right", x=0.5, xanchor="center", y=0.01, yanchor="bottom",
            bgcolor="#1e293b", font=dict(color="#f8fafc", size=11),
            buttons=[dict(label=label, method="restyle", args=[{"opacity": value}, shell])
                     for label, value in (("半透明", styles[1][2]), ("肝緣強化", 0.75), ("血管優先", 0.06))],
        )]
    axis_unit = "mm" if measured else "顯示尺度"
    subtitle = {
        "complete": "",
        "review_required": "<br><sup>需要覆核 · 詳見切片與重建摘要</sup>",
        "no_surface": "<br><sup>沒有可顯示的構造表面</sup>",
    }[status]

    fig.update_layout(
        title=dict(text=title + subtitle, x=0.5, y=0.99, yanchor="top", font=dict(size=17, color="#f1f5f9", family="Microsoft JhengHei, sans-serif")),
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        margin=dict(l=10, r=10, t=104, b=10),
        legend=dict(x=0.01, y=0.98, bgcolor="rgba(15, 23, 42, 0.85)", bordercolor="#334155", borderwidth=1),
        scene=dict(
            xaxis=dict(title=f"左 → 右 · {axis_unit}", gridcolor="#1e293b", backgroundcolor="#0b1120"),
            yaxis=dict(title=f"後 → 前 · {axis_unit}", gridcolor="#1e293b", backgroundcolor="#0b1120"),
            zaxis=dict(title=f"腳 → 頭 · {axis_unit}", gridcolor="#1e293b", backgroundcolor="#0b1120"),
            aspectmode="data",
            camera=cam_ap,
        ),
        updatemenus=[
            *controls,
            dict(
                type="buttons",
                direction="right",
                x=0.5,
                xanchor="center",
                y=1.01,
                yanchor="bottom",
                bgcolor="#1e293b",
                bordercolor="#475569",
                font=dict(color="#f8fafc", size=11),
                buttons=[
                    dict(label="正前視圖 (AP)", method="relayout", args=[{"scene.camera": cam_ap}]),
                    dict(label="臟面仰視", method="relayout", args=[{"scene.camera": cam_vis}]),
                    dict(label="右前斜視 (RAO)", method="relayout", args=[{"scene.camera": cam_rao}]),
                    dict(label="左前斜視 (LAO)", method="relayout", args=[{"scene.camera": cam_left}]),
                    dict(label="頭側俯視", method="relayout", args=[{"scene.camera": cam_sup}]),
                ],
            )
        ],
    )

    fig.write_html(str(html_path), include_plotlyjs=True, full_html=True)
    _write_slice_review(ct_img, sorted(review_slices), review_meshes, review_path, is_8bit)
    summary = {
        "liver_layer": str(liver_layer_path) if liver_layer_path else None,
        "surface_smoothing": "bounded-taubin" if smooth else "off",
        "status": status,
        "warnings": warnings,
        "missing_labels": missing,
        "unrendered_labels": unrendered,
        "geometry_source": "image_header" if measured else "assumed",
        "coordinate_system": "RAS-mm" if measured else "relative-display",
        "spacing_mm": [dx, dy, dz] if measured else None,
        "display_spacing": [dx, dy, dz],
        "viewer_html": str(html_path),
        "slice_review_png": str(review_path),
        "mask_nifti": str(mask_nifti_path),
        "structures": stats,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
