use pcbmaxxin_core::Board;
use std::path::Path;

#[test]
fn stencil_apertures_are_not_copper_obstacles() {
    // U8's four paste apertures used to block every thermal via candidate.
    let board = Board::load(Path::new("tests/fixtures/bl616-u8.kicad_pcb")).unwrap();
    let pads = &board.footprints[0].pads;
    assert_eq!(pads.len(), 1);
    assert_eq!(pads[0].name, "25");
    assert!(pads[0].heatsink);
    assert_eq!(board.net_name_by_id[&pads[0].net_id], "GND");
}

#[test]
fn rectangle_primitives_extend_a_custom_pad() {
    // TI's RPW corner land is a 0.6 x 0.3 mm anchor plus a gr_rect toe. A
    // via once shorted the toe because only the anchor was an obstacle.
    let board = Board::load(Path::new("tests/fixtures/rect-land.kicad_pcb")).unwrap();
    let pads = &board.footprints[0].pads;
    assert_eq!(pads[0].polygon_half_size, [0., 0.]);
    assert_eq!(pads[1].polygon_half_size, [0.3, 0.5]);
}
