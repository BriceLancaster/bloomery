use std::fs;

/// Count established TCP connections whose local port is `port`.
///
/// The engine accepts chat on its own port (8081 for Basalt), so an in-flight
/// reply shows up as an established socket on that local port. Listen sockets are ignored.
pub fn established_on_port(port: u16) -> usize {
    let mut count = 0;
    for table in ["/proc/net/tcp", "/proc/net/tcp6"] {
        let Ok(text) = fs::read_to_string(table) else {
            continue;
        };
        count += established_in_table(&text, port);
    }
    count
}

pub fn established_in_table(table: &str, port: u16) -> usize {
    let want = format!("{port:04X}");
    let mut count = 0;
    for line in table.lines().skip(1) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 4 {
            continue;
        }
        let local = cols[1];
        let state = cols[3];
        if state != "01" {
            continue;
        }
        let Some((_, port_hex)) = local.rsplit_once(':') else {
            continue;
        };
        if port_hex.eq_ignore_ascii_case(&want) {
            count += 1;
        }
    }
    count
}
