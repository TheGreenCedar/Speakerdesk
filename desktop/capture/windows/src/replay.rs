//! Exercise the production packet pump on every host without activating a device.
mod wasapi {
    use crate::protocol::{ProducerClock, Source};
    use std::{cell::Cell, collections::VecDeque};

    pub struct Packet {
        pub samples: Vec<f32>,
        pub ticks: u64,
        pub device_position: u64,
        pub error_after: Option<String>,
    }
    pub struct Endpoint {
        pub source: Source,
        pub queue: VecDeque<Packet>,
        pub route: (),
        pub processing: (),
        pub checks: Cell<usize>,
        pub route_changed: bool,
        pub inactive: bool,
        pub stop_error: Option<String>,
    }
    impl Endpoint {
        pub fn open(source: Source) -> Result<Self, String> {
            Ok(Self {
                source,
                queue: VecDeque::new(),
                route: (),
                processing: (),
                checks: Cell::default(),
                route_changed: false,
                inactive: false,
                stop_error: None,
            })
        }
        pub fn start(&mut self, _: bool) -> Result<(), String> {
            Ok(())
        }
        pub fn stop(&mut self) -> Result<(), String> {
            self.stop_error.take().map_or(Ok(()), Err)
        }
        pub fn verify_route(&self) -> Result<(), String> {
            self.checks.set(self.checks.get() + 1);
            if self.route_changed {
                return Err("route changed".into());
            }
            Ok(())
        }
        pub fn next(&mut self) -> Result<Option<Packet>, String> {
            Ok(self.queue.pop_front())
        }
        pub fn observe(&mut self) -> Result<ProducerClock, String> {
            if self.inactive {
                return Err("endpoint inactive".into());
            }
            Ok(ProducerClock {
                ticks: now()?,
                ..ProducerClock::default()
            })
        }
    }
    pub struct Apartment;
    impl Apartment {
        pub fn initialize() -> Result<Self, String> {
            unreachable!()
        }
    }
    pub fn now() -> Result<u64, String> {
        Ok(10_000_000)
    }
}
mod runtime {
    include!("runtime.rs");
    fn replay(stale: usize, error: Option<&str>, tail: bool) -> (Option<String>, usize, usize) {
        let mut session = Session::new(true, false).unwrap();
        for index in 0..stale {
            session.producers[0]
                .endpoint
                .queue
                .push_back(wasapi::Packet {
                    samples: vec![1.],
                    ticks: session.floor - 625 * (stale - index) as u64,
                    device_position: index as u64,
                    error_after: error.map(String::from),
                });
        }
        if tail {
            session.producers[0]
                .endpoint
                .queue
                .push_back(wasapi::Packet {
                    samples: vec![1.],
                    ticks: session.floor,
                    device_position: stale as u64,
                    error_after: None,
                });
        }
        let (output, _received) = Output::test_queue(32);
        let err = session.packets(&output).err().map(|e| e.message);
        (
            err,
            session.pending.len(),
            session.producers[0].endpoint.queue.len(),
        )
    }
    #[test]
    fn fully_trimmed_audio_still_reports_release_failure() {
        assert_eq!(
            replay(1, Some("ReleaseBuffer failed"), false),
            (Some("ReleaseBuffer failed".into()), 0, 0)
        );
    }
    #[test]
    fn fully_trimmed_audio_still_counts_toward_the_drain_limit() {
        assert_eq!(
            replay(128, None, true),
            (
                Some("WASAPI did not drain within its bounded producer pass.".into()),
                0,
                1
            )
        );
    }
    #[test]
    fn a_short_stale_batch_drains_cleanly() {
        assert_eq!(replay(127, None, false), (None, 0, 0));
    }
    #[test]
    fn a_fresh_packet_after_stale_audio_is_kept() {
        assert_eq!(replay(1, None, true), (None, 1, 0));
    }

    #[test]
    fn resume_keeps_the_stereo_suffix_at_its_own_time_before_reporting_failure() {
        let mut session = Session::new(false, true).unwrap();
        session.phase = Phase::Resuming;
        session.producers[0]
            .endpoint
            .queue
            .push_back(wasapi::Packet {
                samples: vec![1., 2., 3., 4., 5., 6.],
                ticks: session.floor - 626,
                device_position: 20,
                error_after: Some("release failed".into()),
            });
        let (output, _received) = Output::test_queue(32);
        assert_eq!(
            session.packets(&output).err().unwrap().message,
            "release failed"
        );
        assert_eq!(
            session.pending,
            protocol::audio_events(protocol::Source::System, 624.0 / 10_000_000.0, &[5., 6.])
                .unwrap()
        );
    }

    #[test]
    fn first_fence_shares_the_ready_route_check_and_later_changes_block_progress() {
        for phase in [Phase::Starting, Phase::Resuming] {
            let mut session = Session::new(false, true).unwrap();
            session.phase = phase;
            let (output, received) = Output::test_queue(32);
            session
                .poll(&output)
                .unwrap_or_else(|e| panic!("{}", e.message));
            let kinds: Vec<_> = received
                .try_iter()
                .map(|event| event["type"].clone())
                .collect();
            assert_eq!(kinds, ["capture_runtime", "recording", "clock"]);
            assert_eq!(session.producers[0].endpoint.checks.get(), 1);
            session.producers[0].endpoint.route_changed = true;
            session.next_fence = Instant::now();
            assert_eq!(
                session.poll(&output).err().unwrap().message,
                "route changed"
            );
            assert_eq!(session.producers[0].endpoint.checks.get(), 2);
            assert!(received.try_recv().is_err());
        }
    }

    #[test]
    fn an_idle_system_can_start_but_a_frozen_device_clock_cannot_extend_it() {
        let mut session = Session::new(false, true).unwrap();
        let (output, received) = Output::test_queue(32);
        session
            .poll(&output)
            .unwrap_or_else(|error| panic!("{}", error.message));
        assert_eq!(received.try_iter().last().unwrap()["type"], "clock");
        session.next_fence = Instant::now();
        let error = session.poll(&output).err().unwrap();
        assert!(error.message.contains("fresh drained producer observation"));
        assert!(received.try_recv().is_err());
    }

    #[test]
    fn microphone_discontinuity_keeps_queued_system_audio_and_blocks_the_fence() {
        let mut session = Session::new(true, true).unwrap();
        session.phase = Phase::Recording;
        let (output, received) = Output::test_queue(32);
        for producer in &mut session.producers {
            let source = producer.endpoint.source;
            producer.endpoint.queue.push_back(wasapi::Packet {
                samples: vec![0.25; 160 * source.channels()],
                ticks: session.floor,
                device_position: 0,
                error_after: (source == Source::Microphone).then(|| "device discontinuity".into()),
            });
        }
        let failure = session.poll(&output).err().unwrap();
        assert_eq!(failure.message, "device discontinuity");
        let expected: Vec<_> = [Source::Microphone, Source::System]
            .into_iter()
            .flat_map(|source| {
                protocol::audio_events(source, 0., &vec![0.25; 160 * source.channels()]).unwrap()
            })
            .collect();
        assert_eq!(received.try_iter().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn device_loss_does_not_drop_the_other_source_on_poll_pause_or_stop() {
        for (failed, action) in
            (0..2).flat_map(|index| ["poll", "pause", "stop"].map(|action| (index, action)))
        {
            let mut session = Session::new(true, true).unwrap();
            session.phase = Phase::Recording;
            let endpoint = &mut session.producers[failed].endpoint;
            if action == "poll" {
                endpoint.inactive = true;
            } else {
                endpoint.stop_error = Some("endpoint inactive".into());
            }
            let peer = &mut session.producers[1 - failed].endpoint;
            let samples = vec![0.5; 160 * peer.source.channels()];
            let expected = protocol::audio_events(peer.source, 0., &samples).unwrap();
            peer.queue.push_back(wasapi::Packet {
                samples,
                ticks: session.floor,
                device_position: 0,
                error_after: None,
            });
            let (output, received) = Output::test_queue(32);
            let failure = match action {
                "poll" => session.poll(&output),
                "pause" => session.pause(&output),
                "stop" => session.stop(&output),
                _ => unreachable!(),
            }
            .err()
            .unwrap();
            assert_eq!(failure.message, "endpoint inactive");
            assert_eq!(
                received
                    .try_recv()
                    .unwrap_or_else(|_| panic!("lost peer on {action}")),
                expected[0]
            );
            assert!(received.try_recv().is_err(), "no {action} acknowledgement");
        }
    }

    #[test]
    #[ignore = "Accelerated ten-minute dual-source packet replay, no devices or wall-clock waits"]
    fn ten_minutes_preserve_sample_clocks_and_both_tracks_with_delivery_jitter() {
        use base64::{Engine, engine::general_purpose::STANDARD};
        let mut session = Session::new(true, true).unwrap();
        session.phase = Phase::Recording;
        let (output, received) = Output::test_queue(32);
        // Two independently jittering 10 ms packet clocks. Check all 60,000
        // packets per source, including the prior 164.929 s interruption point.
        for index in 0_u64..60_000 {
            let position = index * 160;
            let values = [index as f32 / 60_000., -0.25];
            for producer in &mut session.producers {
                let channels = producer.endpoint.source.channels();
                let jitter = (index * channels as u64 % 7) * 250;
                producer.endpoint.queue.push_back(wasapi::Packet {
                    samples: values[..channels].repeat(160),
                    ticks: session.floor + position * 625 + jitter,
                    device_position: position,
                    error_after: None,
                });
            }
            session
                .packets(&output)
                .unwrap_or_else(|error| panic!("{}", error.message));
            for source in [Source::Microphone, Source::System] {
                let event = received.try_recv().unwrap();
                assert_eq!(event["source"], source.name());
                assert_eq!(event["time"], position as f64 / 16_000.);
                let frame = values[..source.channels()]
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>();
                assert_eq!(
                    STANDARD.decode(event["pcm"].as_str().unwrap()).unwrap(),
                    frame.repeat(160)
                );
            }
        }
        assert!(received.try_recv().is_err());
    }
}
