//! Keep a bounded, PCM-free history for an opt-in investigation. Serialize it
//! once after Stop, never while holding a WASAPI packet or checking a route.
use serde::Serialize;
use std::collections::VecDeque;

#[derive(Default, Serialize)]
pub struct Trace {
    route_count: u64,
    longest_route_100ns: u64,
    recent_routes: VecDeque<RouteCheck>,
    recent_packets: VecDeque<PacketRead>,
}

#[derive(Serialize)]
struct RouteCheck {
    start_100ns: u64,
    duration_100ns: u64,
    ok: bool,
}

#[derive(Serialize)]
struct PacketRead {
    read_100ns: u64,
    qpc_100ns: u64,
    device_position: u64,
    frames: u32,
    flags: u32,
}

impl Trace {
    pub fn route(&mut self, start: u64, end: u64, ok: bool) {
        let duration = end.saturating_sub(start);
        self.route_count += 1;
        self.longest_route_100ns = self.longest_route_100ns.max(duration);
        if self.recent_routes.len() == 8 {
            self.recent_routes.pop_front();
        }
        self.recent_routes.push_back(RouteCheck {
            start_100ns: start,
            duration_100ns: duration,
            ok,
        });
    }

    pub fn packet(&mut self, read: u64, qpc: u64, device_position: u64, frames: u32, flags: u32) {
        if self.recent_packets.len() == 16 {
            self.recent_packets.pop_front();
        }
        self.recent_packets.push_back(PacketRead {
            read_100ns: read,
            qpc_100ns: qpc,
            device_position,
            frames,
            flags,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_recordings_keep_the_last_failure_and_worst_route_time_within_the_log_budget() {
        let mut trace = Trace::default();
        trace.route(0, 900_000, true);
        for index in 1..=2400 {
            let start = index * 2_500_000;
            trace.route(start, start + 10_000, index != 2400);
            for offset in 0..25 {
                let time = start + offset * 100_000;
                trace.packet(time + 25, time, time / 625, 160, u32::from(index == 2400));
            }
        }
        assert_eq!(trace.route_count, 2401);
        assert_eq!(trace.longest_route_100ns, 900_000);
        assert_eq!(trace.recent_routes.len(), 8);
        assert!(!trace.recent_routes.back().unwrap().ok);
        assert_eq!(trace.recent_packets.len(), 16);
        assert_eq!(trace.recent_packets.back().unwrap().flags, 1);
        assert!(serde_json::to_vec(&trace).unwrap().len() < 4096);
    }
}
