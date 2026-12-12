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
