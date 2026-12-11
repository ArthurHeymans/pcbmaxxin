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
