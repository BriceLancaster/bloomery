use bloomery_core::vram::{
    external_used_bytes, free_vram_bytes, process_vram_bytes, used_vram_bytes,
};
use std::cell::RefCell;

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

fn assert_used_query(cmd: &str, args: &[&str]) {
    assert_eq!(cmd, "nvidia-smi");
    assert_eq!(
        args,
        &["--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    );
    assert!(
        args.iter().any(|a| a.contains("memory.used")),
        "runner must query memory.used, not memory.free"
    );
    assert!(
        args.iter().all(|a| !a.contains("memory.free")),
        "runner must not query memory.free"
    );
}

#[test]
fn used_parses_nvidia_smi_mib() {
    let seen = RefCell::new(None);
    let out = used_vram_bytes(|cmd, args| {
        *seen.borrow_mut() = Some((
            cmd.to_string(),
            args.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        ));
        Ok("14558\n".to_string())
    });
    assert_eq!(out, Some(14558 * 1024 * 1024));
    let (cmd, args) = seen.into_inner().expect("runner was invoked");
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    assert_used_query(&cmd, &arg_refs);
}

#[test]
fn used_multi_gpu_takes_first_line() {
    let seen = RefCell::new(None);
    let out = used_vram_bytes(|cmd, args| {
        *seen.borrow_mut() = Some((
            cmd.to_string(),
            args.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        ));
        Ok("14558\n8192\n".to_string())
    });
    assert_eq!(out, Some(14558 * 1024 * 1024));
    let (cmd, args) = seen.into_inner().expect("runner was invoked");
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    assert_used_query(&cmd, &arg_refs);
}

#[test]
fn used_missing_binary_is_none_not_zero() {
    let seen = RefCell::new(false);
    let out = used_vram_bytes(|cmd, args| {
        assert_used_query(cmd, args);
        *seen.borrow_mut() = true;
        Err(std::io::Error::from(std::io::ErrorKind::NotFound))
    });
    assert_eq!(out, None);
    assert!(*seen.borrow(), "runner must be invoked with memory.used");
}

#[test]
fn used_garbage_output_is_none() {
    let seen = RefCell::new(false);
    let out = used_vram_bytes(|cmd, args| {
        assert_used_query(cmd, args);
        *seen.borrow_mut() = true;
        Ok("N/A\n".to_string())
    });
    assert_eq!(out, None);
    assert!(*seen.borrow(), "runner must be invoked with memory.used");
}

#[test]
fn used_overflow_mib_is_none() {
    let seen = RefCell::new(false);
    let out = used_vram_bytes(|cmd, args| {
        assert_used_query(cmd, args);
        *seen.borrow_mut() = true;
        Ok("18446744073709551615\n".to_string())
    });
    assert_eq!(out, None);
    assert!(*seen.borrow(), "runner must be invoked with memory.used");
}

fn assert_compute_apps_query(cmd: &str, args: &[&str]) {
    assert_eq!(cmd, "nvidia-smi");
    assert_eq!(
        args,
        &[
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits"
        ]
    );
}

#[test]
fn process_vram_reads_this_pid() {
    let out = process_vram_bytes(
        |cmd, args| {
            assert_compute_apps_query(cmd, args);
            Ok("111, 10\n222, 264\n".to_string())
        },
        222,
    );
    assert_eq!(out, Some(264 * 1024 * 1024));
}

#[test]
fn process_vram_absent_pid_is_measured_zero() {
    let out = process_vram_bytes(|_, _| Ok("111, 10\n".to_string()), 222);
    assert_eq!(out, Some(0));
}

#[test]
fn process_vram_empty_list_is_measured_zero() {
    let out = process_vram_bytes(|_, _| Ok(String::new()), 222);
    assert_eq!(out, Some(0));
}

#[test]
fn process_vram_missing_binary_is_none() {
    let out = process_vram_bytes(
        |_, _| Err(std::io::Error::from(std::io::ErrorKind::NotFound)),
        222,
    );
    assert_eq!(out, None);
}

#[test]
fn process_vram_unparseable_own_row_is_none() {
    let out = process_vram_bytes(|_, _| Ok("222, N/A\n".to_string()), 222);
    assert_eq!(out, None);
}
