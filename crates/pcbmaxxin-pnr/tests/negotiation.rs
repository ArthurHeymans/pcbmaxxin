use pcbmaxxin_core::{Board, Knobs};
use pcbmaxxin_pnr::ocean::negotiated::{Rules, route};
use std::path::Path;

#[test]
fn a_rectangular_outline_does_not_cut_the_board_in_half() {
    // SPD0 and Edge.Cuts extracted from the KiCad 9 USB GbE project. Its
    // two pads are on opposite sides of the rectangle's diagonal.
    let file = Path::new("tests/fixtures/rectangle.kicad_pcb");
    let mut board = Board::load(file).unwrap();
    let rules = Rules::for_project(&board, &Knobs::default(), file, 0.1, false).unwrap();
    let report = route(&mut board, &rules, 4).unwrap();
    assert_eq!(
        (report.routed_connections, report.failed_connections),
        (1, 0)
    );
    assert!(!board.segments.is_empty());
    assert!(
        board
            .segments
            .iter()
            .all(|s| s.net_id == 12 && s.layer == "F.Cu")
    );
    assert!(board.vias.is_empty());
}

#[test]
fn a_round_outline_keeps_its_parts_on_the_board() {
    // The rectangle fixture inside a KiCad circle: centre plus rim point.
    let file = Path::new("tests/fixtures/round.kicad_pcb");
    let mut board = Board::load(file).unwrap();
    let o = &board.outline;
    assert_eq!(
        [o.x0, o.y0, o.x1, o.y1].map(|v| v.round()),
        [56., 52., 76., 72.]
    );
    let rules = Rules::for_project(&board, &Knobs::default(), file, 0.1, false).unwrap();
    let report = route(&mut board, &rules, 4).unwrap();
    assert_eq!(
        (report.routed_connections, report.failed_connections),
        (1, 0)
    );
}

#[test]
#[ignore = "requires kicad-cli with zone refill support"]
fn quality_keeps_a_clean_planar_solution_and_rejects_routed_input() {
    use pcbmaxxin_pnr::ocean::negotiated::quality;
    let file = Path::new("tests/fixtures/rectangle.kicad_pcb");
    let mut board = Board::load(file).unwrap();
    let rules = Rules::for_project(&board, &Knobs::default(), file, 0.1, false).unwrap();
    let (_, drc, comparison) =
        quality::route(&mut board, &rules, file, 4, &["SPD0".into()]).unwrap();
    let result = serde_json::to_value(comparison).unwrap();
    assert_eq!(result["selected"], "original");
    assert_eq!(result["result"], result["baseline"]);
    assert_eq!(result["result"]["vias"], 0);
    assert_eq!(drc.unconnected_count, 0);
    let before = serde_json::to_value(&board.segments).unwrap();
    assert!(!board.segments.is_empty());
    assert!(quality::route(&mut board, &rules, file, 4, &[]).is_err());
    assert_eq!(before, serde_json::to_value(&board.segments).unwrap());
}

#[test]
#[ignore = "requires kicad-cli with zone refill support"]
fn quality_exports_the_refilled_inner_plane() {
    use pcbmaxxin_pnr::ocean::negotiated::quality;
    let file = Path::new("tests/fixtures/ulx3s-plane.kicad_pcb");
    let mut board = Board::load(file).unwrap();
    let version = board.doc.ast().version;
    assert!(board.saved_fills().is_empty());
    let rules = Rules::for_project(&board, &Knobs::default(), file, 0.1, false).unwrap();
    quality::route(&mut board, &rules, file, 4, &[]).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("routed.kicad_pcb");
    board.save(&out).unwrap();
    let routed = Board::load(&out).unwrap();
    assert_eq!(routed.doc.ast().version, version);
    assert!(routed.saved_fills().iter().any(|(net, fill)| {
        net == "GND" && fill.layer == "In2.Cu" && fill.contains_disk(150., 80., 0.5)
    }));
    let report = pcbmaxxin_pnr::run_kicad_drc(&out).unwrap();
    assert_eq!(report.unconnected_count, 0);
}

#[test]
#[ignore = "requires kicad-cli with zone refill support"]
fn opposite_face_ground_lands_need_a_stitching_via() {
    // ULX3S C54 and C59 with their actual pad stacks and ground zone.
    let file = Path::new("tests/fixtures/ulx3s-plane.kicad_pcb");
    let mut board = Board::load(file).unwrap();
    assert!(board.vias.is_empty());
    let added = pcbmaxxin_pnr::ocean::repair_planes(&mut board, file, &Knobs::default()).unwrap();
    assert!(added > 0);
    assert_eq!(board.vias.len(), 1);
    assert_eq!(board.vias[0].net_id, 1);
    for layer in ["F.Cu", "B.Cu"] {
        assert!(
            board
                .segments
                .iter()
                .any(|s| s.layer == layer && s.net_id == 1)
        );
    }
}

#[test]
#[ignore = "set CM5_ROUTED to the connected 160-round Ocean export; requires KiCad 10"]
fn stitch_floating_cm5_copper_without_moving_signals() {
    let input = std::path::PathBuf::from(std::env::var_os("CM5_ROUTED").expect("CM5_ROUTED"));
    let mut board = Board::load(&input).unwrap();
    let mut knobs = Knobs::default();
    knobs.infer_from_board(&board, &input);
    let original_vias = board.vias.len();
    let added = pcbmaxxin_pnr::ocean::repair_planes(&mut board, &input, &knobs).unwrap();
    assert_eq!(added, 0);
    assert_eq!(
        board.vias.len(),
        original_vias,
        "floating fill must be opt-in"
    );
    let added = pcbmaxxin_pnr::ocean::repair_planes_with_stitches(
        &mut board,
        &input,
        &knobs,
        &["GND".into()],
    )
    .unwrap();
    assert_eq!(added.segments, 0);
    let stitches = board.vias.len() - original_vias;
    assert!(stitches > 0 && stitches == added.vias);
    assert!(
        board.vias[original_vias..]
            .iter()
            .all(|v| board.net_name_by_id[&v.net_id] == "GND")
    );

    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("stitched.kicad_pcb");
    std::fs::copy(
        input.with_extension("kicad_pro"),
        out.with_extension("kicad_pro"),
    )
    .unwrap();
    board.save(&out).unwrap();
    let checked = pcbmaxxin_pnr::drc::compare(&input, &out).unwrap();
    assert_eq!(checked["before"]["unconnected_count"], 0);
    assert_eq!(checked["after"]["unconnected_count"], 0);
    assert_eq!(checked["added"], serde_json::json!([]));
    let removed: u64 = checked["removed"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["kind"] == "isolated_copper")
        .map(|item| item["count"].as_u64().unwrap())
        .sum();
    assert!(removed >= stitches as u64);
}

#[test]
fn a_guard_ring_leaves_the_interior_routable() {
    // Glasgow Rev C2 uses a keepout spanning the board with an inner cutout.
    let file = Path::new("tests/fixtures/ring.kicad_pcb");
    let mut board = Board::load(file).unwrap();
    let ring = &board.keepouts[0];
    assert!(ring.intersects_disk(51., 108., 0.1));
    assert!(ring.intersects_disk(51.75, 108., 0.1));
    assert!(!ring.intersects_disk(58., 108., 0.1));
    let rules = Rules::for_project(&board, &Knobs::default(), file, 0.1, false).unwrap();
    let report = route(&mut board, &rules, 4).unwrap();
    assert_eq!(report.routed_connections, 1);
    assert_eq!(report.failed_connections, 0);
    assert!(!board.segments.is_empty());
}
