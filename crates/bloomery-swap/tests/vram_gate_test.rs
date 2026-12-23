use bloomery_swap::card_ready_for_next_occupant;

const MIB: u64 = 1024 * 1024;

#[test]
fn card_is_ready_when_external_used_is_within_idle_limit() {
    assert_eq!(
        card_ready_for_next_occupant(Some(200 * MIB), Some(0), 1024 * MIB),
        Some(true)
    );
}

#[test]
fn card_is_not_ready_while_basalt_holds_vram() {
    assert_eq!(
        card_ready_for_next_occupant(Some(12 * 1024 * MIB), Some(0), 1024 * MIB),
        Some(false)
    );
}

#[test]
fn missing_used_sample_is_unmeasured_not_ready() {
    assert_eq!(
        card_ready_for_next_occupant(None, Some(0), 1024 * MIB),
        None
    );
}

#[test]
fn used_below_own_is_unmeasured_not_ready() {
    assert_eq!(
        card_ready_for_next_occupant(Some(100), Some(200), 1024 * MIB),
        None
    );
}
