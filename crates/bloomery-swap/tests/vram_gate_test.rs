use bloomery_swap::{card_ready_after_occupant_stop, card_ready_for_next_occupant};

const MIB: u64 = 1024 * 1024;
const DESKTOP_USED: u64 = 2_836_398_080;
const BASALT_HELD: u64 = 15_000 * MIB;
const IDLE_1024: u64 = 1024 * MIB;
const IDLE_4096: u64 = 4096 * MIB;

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

#[test]
fn desktop_leftover_is_ready_under_default_idle_limit() {
    assert_eq!(
        card_ready_for_next_occupant(Some(DESKTOP_USED), Some(0), IDLE_4096),
        Some(true)
    );
}

#[test]
fn desktop_leftover_is_not_ready_under_a_small_absolute_limit() {
    assert_eq!(
        card_ready_for_next_occupant(Some(DESKTOP_USED), Some(0), IDLE_1024),
        Some(false)
    );
}

#[test]
fn occupant_release_is_ready_even_when_desktop_exceeds_small_idle_limit() {
    assert_eq!(
        card_ready_after_occupant_stop(Some(DESKTOP_USED), Some(0), IDLE_1024, Some(BASALT_HELD)),
        Some(true)
    );
}

#[test]
fn basalt_still_holding_after_stop_is_not_ready() {
    assert_eq!(
        card_ready_after_occupant_stop(Some(BASALT_HELD), Some(0), IDLE_4096, Some(BASALT_HELD)),
        Some(false)
    );
}

#[test]
fn idle_limit_stays_configurable_against_basalt_hold() {
    assert_eq!(
        card_ready_for_next_occupant(Some(12 * 1024 * MIB), Some(0), IDLE_4096),
        Some(false)
    );
}
