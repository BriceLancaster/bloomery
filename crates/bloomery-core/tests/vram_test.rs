use bloomery_core::vram::{external_used_bytes, free_vram_bytes};

#[test]
fn parses_nvidia_smi_mib() {
    let out = free_vram_bytes(|_, _| Ok("14558\n".to_string()));
    assert_eq!(out, Some(14558 * 1024 * 1024));
}

#[test]
fn multi_gpu_takes_first_line() {
    let out = free_vram_bytes(|_, _| Ok("14558\n8192\n".to_string()));
    assert_eq!(out, Some(14558 * 1024 * 1024));
}

#[test]
fn missing_binary_is_none_not_zero() {
    let out = free_vram_bytes(|_, _| Err(std::io::Error::from(std::io::ErrorKind::NotFound)));
    assert_eq!(out, None);
}

#[test]
fn garbage_output_is_none() {
    let out = free_vram_bytes(|_, _| Ok("N/A\n".to_string()));
    assert_eq!(out, None);
}

#[test]
fn overflow_mib_is_none() {
    let out = free_vram_bytes(|_, _| Ok("18446744073709551615\n".to_string()));
    assert_eq!(out, None);
}

#[test]
fn external_used_is_driver_minus_charged() {
    assert_eq!(external_used_bytes(Some(10_000), 7_000), Some(3_000));
}

#[test]
fn external_used_zero_when_the_driver_matches_the_books() {
    assert_eq!(external_used_bytes(Some(7_000), 7_000), Some(0));
}

#[test]
fn missing_used_sample_is_none() {
    assert_eq!(external_used_bytes(None, 7_000), None);
}

#[test]
fn used_below_charged_is_none_not_zero() {
    assert_eq!(external_used_bytes(Some(100), 7_000), None);
}
