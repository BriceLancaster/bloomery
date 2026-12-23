use bloomery_core::vram::external_used_bytes;

/// Whether the card is free enough for the next occupant.
///
/// Uses [`external_used_bytes`]: driver used minus the swap process's own
/// GPU bytes. A missing or self-contradictory sample stays `None`.
///
/// The card is ready when leftover external memory is within
/// `idle_limit_bytes`, which is the configurable desktop allowance. When
/// `occupied_before_bytes` is the used sample taken while the outgoing
/// occupant still held the card, the card is also ready once current used
/// has fallen to at most half of that sample. That release check lets a
/// normal desktop remain above a small leftover, while still refusing if
/// Basalt never dropped its memory.
pub fn card_ready_for_next_occupant(
    used_bytes: Option<u64>,
    own_bytes: Option<u64>,
    idle_limit_bytes: u64,
) -> Option<bool> {
    card_ready_after_occupant_stop(used_bytes, own_bytes, idle_limit_bytes, None)
}

/// Same as [`card_ready_for_next_occupant`], plus the pre-stop used sample.
pub fn card_ready_after_occupant_stop(
    used_bytes: Option<u64>,
    own_bytes: Option<u64>,
    idle_limit_bytes: u64,
    occupied_before_bytes: Option<u64>,
) -> Option<bool> {
    let own = own_bytes?;
    let external = external_used_bytes(used_bytes, own)?;
    if external <= idle_limit_bytes {
        return Some(true);
    }
    let Some(occupied_used) = occupied_before_bytes else {
        return Some(false);
    };
    let occupied_external = external_used_bytes(Some(occupied_used), own)?;
    Some(occupied_external > idle_limit_bytes && external <= occupied_external / 2)
}
