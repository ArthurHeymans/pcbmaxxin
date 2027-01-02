use std::collections::{HashMap, HashSet};
use std::path::Path;

use tiny_skia::{
    Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Rect as SkiaRect, Stroke,
    Transform,
};

use crate::{Board, CongestionGrid, CoreError, Knobs, Side};

/// Render a crisp anti-aliased composite PNG via `tiny-skia` for human or VLM inspection.
pub fn render_board_png(
    board: &Board,
    knobs: &Knobs,
    congestion: Option<&CongestionGrid>,
    out_path: &Path,
    width_px: u32,
) -> Result<(), CoreError> {
    let pad_mm = 4.0;
    let bw = (board.outline.width() + 2.0 * pad_mm).max(10.0);
    let bh = (board.outline.height() + 2.0 * pad_mm).max(10.0);
    let scale = width_px as f32 / bw as f32;
    let height_px = ((bh as f32 * scale).round() as u32).max(64);

    let mut pixmap = Pixmap::new(width_px, height_px)
        .ok_or_else(|| CoreError::Render("invalid pixmap dimensions".into()))?;
    pixmap.fill(Color::from_rgba8(18, 22, 28, 255));

    let ox = (board.outline.x0 - pad_mm) as f32;
    let oy = (board.outline.y0 - pad_mm) as f32;
    let to_px =
        |x: f64, y: f64| -> (f32, f32) { ((x as f32 - ox) * scale, (y as f32 - oy) * scale) };

    // Board substrate fill.
    let (bx0, by0) = to_px(board.outline.x0, board.outline.y0);
    let (bx1, by1) = to_px(board.outline.x1, board.outline.y1);
    fill_rect(
        &mut pixmap,
        bx0,
        by0,
        bx1,
        by1,
        Color::from_rgba8(22, 46, 36, 255),
    );

    // Optional RUDY congestion heatmap.
    if let Some(cg) = congestion {
        let peak = cg.values.iter().copied().fold(0.0f32, f32::max).max(1e-3);
        let cw = (bx1 - bx0) / cg.nx as f32;
        let ch = (by1 - by0) / cg.ny as f32;
        for gy in 0..cg.ny {
            for gx in 0..cg.nx {
                let v = (cg.values[gy * cg.nx + gx] / peak).clamp(0.0, 1.0);
                if v < 0.08 {
                    continue;
                }
                let x0 = bx0 + gx as f32 * cw;
                let y0 = by0 + gy as f32 * ch;
                let col = Color::from_rgba8(
                    (255.0 * v) as u8,
                    (140.0 * (1.0 - v)) as u8,
                    20,
                    (115.0 * v) as u8,
                );
                fill_rect(&mut pixmap, x0, y0, x0 + cw + 0.5, y0 + ch + 0.5, col);
            }
        }
    }

    // Keepout zones.
    for ko in &knobs.keepouts {
        let (x0, y0) = to_px(ko.x0_mm, ko.y0_mm);
        let (x1, y1) = to_px(ko.x1_mm, ko.y1_mm);
        fill_rect(
            &mut pixmap,
            x0,
            y0,
            x1,
            y1,
            Color::from_rgba8(220, 60, 60, 70),
        );
        stroke_rect(
            &mut pixmap,
            x0,
            y0,
            x1,
            y1,
            1.5,
            Color::from_rgba8(240, 90, 90, 220),
        );
    }

    // Footprints (courtyard rectangles + pads).
    for fp in &board.footprints {
        let b = fp.world_bbox(0.0);
        let (x0, y0) = to_px(b.x0, b.y0);
        let (x1, y1) = to_px(b.x1, b.y1);
        let (fill, border) = match fp.side {
            Side::Front => (
                Color::from_rgba8(42, 62, 78, 170),
                Color::from_rgba8(110, 180, 220, 220),
            ),
            Side::Back => (
                Color::from_rgba8(62, 46, 78, 150),
                Color::from_rgba8(170, 120, 210, 200),
            ),
        };
        fill_rect(&mut pixmap, x0, y0, x1, y1, fill);
        stroke_rect(&mut pixmap, x0, y0, x1, y1, 1.2, border);

        for pad in &fp.pads {
            let (wx, wy) = fp.pad_world_pos(pad);
            let (px, py) = to_px(wx, wy);
            let (pw, ph) = pad.world_size();
            let rx = (0.5 * pw as f32 * scale).max(1.5);
            let ry = (0.5 * ph as f32 * scale).max(1.5);
            let col = if pad.is_thru_hole() {
                Color::from_rgba8(235, 200, 95, 255)
            } else {
                Color::from_rgba8(215, 165, 75, 255)
            };
            fill_rect(&mut pixmap, px - rx, py - ry, px + rx, py + ry, col);
        }
    }

    // Routed tracks colored by layer.
    for seg in &board.segments {
        let (x0, y0) = to_px(seg.x0, seg.y0);
        let (x1, y1) = to_px(seg.x1, seg.y1);
        let col = match seg.layer.as_str() {
            "F.Cu" => Color::from_rgba8(235, 75, 75, 235),
            "B.Cu" => Color::from_rgba8(75, 145, 245, 235),
            "In1.Cu" => Color::from_rgba8(235, 195, 65, 220),
            "In2.Cu" => Color::from_rgba8(85, 220, 155, 220),
            _ => Color::from_rgba8(200, 130, 240, 220),
        };
        let thick = (seg.width as f32 * scale).max(1.5);
        stroke_line(&mut pixmap, x0, y0, x1, y1, thick, col);
    }

    // Vias.
    for via in &board.vias {
        let (vx, vy) = to_px(via.x, via.y);
        let r = (0.5 * via.size as f32 * scale).max(2.0);
        if let Some(path) = PathBuilder::from_circle(vx, vy, r) {
            let mut paint = Paint::default();
            paint.set_color(Color::from_rgba8(235, 235, 235, 255));
            paint.anti_alias = true;
            pixmap.fill_path(
                &path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
    }

    // Ratsnest when unrouted.
    if board.segments.is_empty() {
        let ignored: HashSet<&str> = knobs.route.ignore_nets.iter().map(String::as_str).collect();
        let mut net_pts: HashMap<u32, Vec<(f64, f64)>> = HashMap::new();
        for fp in &board.footprints {
            for pad in &fp.pads {
                if pad.net_id == 0 {
                    continue;
                }
                if let Some(name) = board.net_name_by_id.get(&pad.net_id)
                    && ignored.contains(name.as_str())
                {
                    continue;
                }
                net_pts
                    .entry(pad.net_id)
                    .or_default()
                    .push(fp.pad_world_pos(pad));
            }
        }
        for pts in net_pts.values() {
            if pts.len() < 2 {
                continue;
            }
            let (ax, ay) = to_px(pts[0].0, pts[0].1);
            for &(bx, by) in &pts[1..] {
                let (px, py) = to_px(bx, by);
                stroke_line(
                    &mut pixmap,
                    ax,
                    ay,
                    px,
                    py,
                    0.9,
                    Color::from_rgba8(245, 245, 255, 75),
                );
            }
        }
    }

    // Board edge outline.
    let edge_col = Color::from_rgba8(245, 220, 80, 255);
    if board.edge_cuts.is_empty() {
        stroke_rect(&mut pixmap, bx0, by0, bx1, by1, 2.0, edge_col);
    } else {
        for &(ax, ay, bx, by) in &board.edge_cuts {
            let (x0, y0) = to_px(ax, ay);
            let (x1, y1) = to_px(bx, by);
            stroke_line(&mut pixmap, x0, y0, x1, y1, 2.0, edge_col);
        }
    }

    pixmap
        .save_png(out_path)
        .map_err(|e| CoreError::Render(e.to_string()))
}

fn fill_rect(pixmap: &mut Pixmap, x0: f32, y0: f32, x1: f32, y1: f32, color: Color) {
    let Some(rect) = SkiaRect::from_ltrb(x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    pixmap.fill_rect(rect, &paint, Transform::identity(), None);
}

fn stroke_rect(pixmap: &mut Pixmap, x0: f32, y0: f32, x1: f32, y1: f32, width: f32, color: Color) {
    let Some(rect) = SkiaRect::from_ltrb(x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)) else {
        return;
    };
    let path = PathBuilder::from_rect(rect);
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    let stroke = Stroke {
        width,
        line_join: LineJoin::Miter,
        ..Stroke::default()
    };
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

fn stroke_line(pixmap: &mut Pixmap, x0: f32, y0: f32, x1: f32, y1: f32, width: f32, color: Color) {
    let mut pb = PathBuilder::new();
    pb.move_to(x0, y0);
    pb.line_to(x1, y1);
    let Some(path) = pb.finish() else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    let stroke = Stroke {
        width,
        line_cap: LineCap::Round,
        ..Stroke::default()
    };
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}
