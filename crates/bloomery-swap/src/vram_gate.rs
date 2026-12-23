use bloomery_core::vram::external_used_bytes;

/// Whether the card is free enough for the next occupant.
///
/// Uses [`external_used_bytes`]: driver used minus the swap process's own
/// GPU bytes. A missing or self-contradictory sample stays `None`.
pub fn card_ready_for_next_occupant(
    used_bytes: Option<u64>,
    own_bytes: Option<u64>,
    idle_limit_bytes: u64,
) -> Option<bool> {
    let own = own_bytes?;
    let external = external_used_bytes(used_bytes, own)?;
    Some(external <= idle_limit_bytes)
}
