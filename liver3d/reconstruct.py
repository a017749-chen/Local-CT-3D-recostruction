"""3D Marching Cubes mesh reconstruction and offline WebGL HTML viewer generation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import plotly.graph_objects as go
from scipy import ndimage
from skimage.measure import marching_cubes

from geometry_guard import require_same_grid

DEFAULT_LABEL_STYLES: dict[int, tuple[str, str, float, int]] = {
    1: ("肝臟 (Liver)", "#e89980", 0.16, 2),
    2: ("🔴 腫瘤 (Tumor / 主病灶)", "#ff2a2a", 1.00, 1),
    3: ("🟠 疑似病灶 (Lesion S4a/S8)", "#ff7b00", 0.95, 1),
    4: ("🟢 膽囊 (Gallbladder)", "#00d66c", 0.92, 1),
    5: ("🔵 門靜脈系統 (Portal Vein)", "#00b4ff", 0.95, 1),
    6: ("🟣 肝靜脈與下腔靜脈 (HV & IVC)", "#7b61ff", 0.92, 1),
    7: ("🌸 腹主動脈 (Aorta)", "#e63976", 0.90, 1),
    8: ("🟡 第8段 / 輔助結構", "#facc15", 0.85, 1),
}

COUINAUD_LABEL_STYLES: dict[int, tuple[str, str, float, int]] = {
    1: ("Couinaud S1 (尾狀葉)", "#f43f5e", 0.65, 2),
    2: ("Couinaud S2 (左外側上段)", "#fb923c", 0.65, 2),
    3: ("Couinaud S3 (左外側下段)", "#facc15", 0.65, 2),
    4: ("Couinaud S4 (左內側段)", "#4ade80", 0.65, 2),
    5: ("Couinaud S5 (右前下段)", "#2dd4bf", 0.65, 2),
    6: ("Couinaud S6 (右後下段)", "#38bdf8", 0.65, 2),
    7: ("Couinaud S7 (右後上段)", "#818cf8", 0.65, 2),
    8: ("Couinaud S8 (右前上段)", "#e879f9", 0.65, 2),
}


def reconstruct_3d_from_nifti(
    ct_nifti_path: str | Path,
    mask_nifti_path: str | Path,
    output_dir: str | Path,
    label_styles: dict[int, tuple[str, str, float, int]] | None = None,
    title: str = "本機 nnU-Net v2 肝臟與腫瘤 3D 重建模型",
) -> dict[str, Any]:
    """Validate grid alignment, extract smoothed 3D meshes, and export Plotly WebGL HTML + JSON summary."""
    ct_img = nib.load(str(ct_nifti_path))
    seg_img = nib.load(str(mask_nifti_path))
    require_same_grid(ct_img.shape, ct_img.affine, seg_img.shape, seg_img.affine)

    seg_xyz = np.asarray(seg_img.dataobj, dtype=np.int32)
    dx, dy, dz = [float(v) for v in ct_img.header.get_zooms()[:3]]
    voxel_ml = (dx * dy * dz) / 1000.0
    styles = label_styles or DEFAULT_LABEL_STYLES

    # Flip Z index so superior (head, z_idx=0 in standard axial stack) is +Z upright
    # Note: for arbitrary NIfTI, flipping z_idx=0..Z-1 consistently keeps anatomical display upright.
    z_dim = seg_xyz.shape[2]
    z_up = max(1, min(4, int(round(dz / max(min(dx, dy), 0.3) / 1.5))))
    dz_up = dz / z_up

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "3d_liver_tumor_viewer.html"
    summary_path = out_dir / "reconstruction_summary.json"

    fig = go.Figure()
    stats: dict[str, Any] = {}
    lbl_x, lbl_y, lbl_z, lbl_txt, lbl_col = [], [], [], [], []

    present_labels = [int(v) for v in np.unique(seg_xyz) if v > 0]
    if not present_labels:
        raise RuntimeError("Segmentation mask is empty (no foreground labels > 0).")

    # Draw higher-priority targets first, liver shell last
    ordered_labels = sorted(present_labels, key=lambda k: (k == 1, k))

    for lid in ordered_labels:
        mask = seg_xyz == lid
        vox = int(mask.sum())
        if vox < 8:
            continue
        name, color, opacity, step_sz = styles.get(lid, (f"Label {lid}", "#38bdf8", 0.85, 1))

        # (X, Y, Z) -> transpose to (Z, Y, X) upright for consistent Z-upsampling
        m_zyx = np.transpose(mask, (2, 1, 0))[::-1, :, :].astype(np.float32)
        if z_up > 1:
            m_zyx = ndimage.zoom(m_zyx, (z_up, 1, 1), order=1)
        m_zyx = ndimage.gaussian_filter(m_zyx, sigma=1.0)
        padded = np.pad(m_zyx, 1, mode="constant", constant_values=0.0)
        verts_zyx, faces, _, _ = marching_cubes(
            padded,
            level=0.35,
            spacing=(dz_up, dy, dx),
            step_size=step_sz,
        )
        z_mm = verts_zyx[:, 0] - dz_up
        y_mm = verts_zyx[:, 1] - dy
        x_mm = verts_zyx[:, 2] - dx

        coords = np.argwhere(mask)
        cx_i, cy_i, cz_i = coords.mean(axis=0)
        cx_mm = float(cx_i * dx)
        cy_mm = float(cy_i * dy)
        cz_mm = float((z_dim - 1 - cz_i) * dz)
        vol_ml = round(vox * voxel_ml, 2)
        eq_dia_mm = round(float(2.0 * ((3.0 * vol_ml * 1000.0) / (4.0 * np.pi)) ** (1.0 / 3.0)), 1)

        stats[f"label_{lid}"] = {
            "label_id": lid,
            "name": name,
            "voxels": vox,
            "volume_ml": vol_ml,
            "equivalent_sphere_diameter_mm": eq_dia_mm,
            "centroid_mm_xyz": [round(cx_mm, 1), round(cy_mm, 1), round(cz_mm, 1)],
            "mesh_vertices": int(len(x_mm)),
            "mesh_faces": int(len(faces)),
        }

        hover = f"<b>{name}</b><br>體積: {vol_ml:.2f} mL<br>等效球徑: {eq_dia_mm:.1f} mm"
        fig.add_trace(
            go.Mesh3d(
                x=x_mm,
                y=y_mm,
                z=z_mm,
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
            lbl_x.append(cx_mm)
            lbl_y.append(cy_mm - (10.0 if lid in (2, 4) else 0.0))
            lbl_z.append(cz_mm + (8.0 if lid in (2, 3, 4) else 0.0))
            short = name.split(" (")[0]
            lbl_txt.append(f"<b>{short}</b><br>({vol_ml:.1f} mL)")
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

    cam_ap = dict(eye=dict(x=0.0, y=-2.0, z=0.22), center=dict(x=0, y=0, z=0), up=dict(x=0, y=0, z=1))
    cam_vis = dict(eye=dict(x=-0.75, y=-1.55, z=-1.35), center=dict(x=0, y=0, z=0), up=dict(x=0, y=0, z=1))
    cam_rao = dict(eye=dict(x=-1.85, y=-1.10, z=0.25), center=dict(x=0, y=0, z=0), up=dict(x=0, y=0, z=1))
    cam_sup = dict(eye=dict(x=0.0, y=-0.35, z=2.15), center=dict(x=0, y=0, z=0), up=dict(x=0, y=0, z=1))

    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=17, color="#f1f5f9", family="Microsoft JhengHei, sans-serif")),
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        margin=dict(l=10, r=10, t=72, b=10),
        legend=dict(x=0.01, y=0.98, bgcolor="rgba(15, 23, 42, 0.85)", bordercolor="#334155", borderwidth=1),
        scene=dict(
            xaxis=dict(title="X (mm)", gridcolor="#1e293b", backgroundcolor="#0b1120"),
            yaxis=dict(title="Y (mm)", gridcolor="#1e293b", backgroundcolor="#0b1120"),
            zaxis=dict(title="Z (mm)", gridcolor="#1e293b", backgroundcolor="#0b1120"),
            aspectmode="data",
            camera=cam_ap,
        ),
        updatemenus=[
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
                    dict(label="頭側俯視", method="relayout", args=[{"scene.camera": cam_sup}]),
                ],
            )
        ],
    )

    fig.write_html(str(html_path), include_plotlyjs=True, full_html=True)
    summary = {
        "spacing_mm": [dx, dy, dz],
        "viewer_html": str(html_path),
        "mask_nifti": str(mask_nifti_path),
        "structures": stats,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
