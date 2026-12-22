//! The registry decoder reports the visible size and pixel layout of the
//! frame it last returned (oxideav-core `Decoder::output_video_dimensions`
//! / `output_pixel_format`): the conformance-cropped size, odd sizes
//! included, at 8, 10 and 12 bits. A new size or layout is reported with
//! the first frame that has it, not when its parameter sets arrive.
//!
//! `decoded_format/*.hevc` are three-frame libx265 streams (FFmpeg
//! `testsrc`, `bframes=2`) coded at 40×24 / 48×32 and cropped by their
//! conformance windows.

mod fixture_bytes;

use oxideav_core::{
    CodecParameters, DecodedFrame, Decoder, Error, Frame, Packet, PixelFormat, TimeBase, VideoFrame,
};

/// A stream and the size and layout of each of its frames.
struct Segment {
    bytes: &'static [u8],
    width: u32,
    height: u32,
    format: PixelFormat,
    frames: usize,
}

fn segments() -> [Segment; 5] {
    use PixelFormat::*;
    [
        Segment {
            bytes: include_bytes!("decoded_format/a_444_33x17.hevc"),
            width: 33,
            height: 17,
            format: Yuv444P,
            frames: 3,
        },
        Segment {
            bytes: include_bytes!("decoded_format/b_gray12_47x31.hevc"),
            width: 47,
            height: 31,
            format: Gray12Le,
            frames: 3,
        },
        Segment {
            bytes: include_bytes!("decoded_format/c_422p10_34x17.hevc"),
            width: 34,
            height: 17,
            format: Yuv422P10Le,
            frames: 3,
        },
        Segment {
            bytes: fixture_bytes::I_THEN_P_HEVC,
            width: 64,
            height: 64,
            format: Yuv420P,
            frames: 2,
        },
        Segment {
            bytes: fixture_bytes::MAIN10_HEVC,
            width: 32,
            height: 32,
            format: Yuv420P10Le,
            frames: 2,
        },
    ]
}

/// The layout each frame of the concatenated segments must report.
fn expected() -> Vec<(u32, u32, PixelFormat)> {
    segments()
        .iter()
        .flat_map(|s| std::iter::repeat_n((s.width, s.height, s.format), s.frames))
        .collect()
}

/// Asserts that `frame` holds a `w`×`h` picture of `format`: the plane
/// count, and each plane's visible row bytes and rows (this decoder packs
/// the cropped window without padding).
fn assert_geometry(frame: &VideoFrame, (w, h, format): (u32, u32, PixelFormat), at: usize) {
    use PixelFormat::*;
    let (bytes, sub_x, sub_y, count) = match format {
        Yuv420P => (1, 2, 2, 3),
        Yuv420P10Le => (2, 2, 2, 3),
        Yuv422P10Le => (2, 2, 1, 3),
        Yuv444P => (1, 1, 1, 3),
        Gray12Le => (2, 1, 1, 1),
        other => panic!("frame {at}: no plane layout for {other:?} in this test"),
    };
    let planes = frame.image_planes();
    assert_eq!(planes.len(), count, "frame {at}: plane count");
    for (i, plane) in planes.iter().enumerate() {
        let (pw, ph) = if i == 0 {
            (w, h)
        } else {
            (w.div_ceil(sub_x), h.div_ceil(sub_y))
        };
        assert_eq!(
            plane.stride,
            pw as usize * bytes,
            "frame {at}: plane {i} stride"
        );
        assert_eq!(
            plane.data.len(),
            plane.stride * ph as usize,
            "frame {at}: plane {i} rows"
        );
    }
}

fn decoder() -> Box<dyn Decoder> {
    oxideav_h265::make_decoder(&CodecParameters::video("h265".into())).expect("decoder")
}

#[test]
fn preroll_keeps_references_and_only_hides_the_timed_access_unit() {
    // One packet can start several access units. The first picture
    // supplies references to the others, even when it is not displayed.
    for (bytes, views) in [
        (include_bytes!("fixture_bytes/r462-mvhevc-3au.hevc").as_slice(), 2),
        (include_bytes!("decoded_format/c_422p10_34x17.hevc").as_slice(), 1),
    ] {
        for threads in [1, 4] {
            // LayerIdentity carries the access-unit index across resets.
            // Compare all side records at the same point in both streams.
            let mut control = decoder();
            let mut candidate = decoder();
            let ctx = oxideav_core::ExecutionContext::with_threads(threads);
            control.set_execution_context(&ctx);
            candidate.set_execution_context(&ctx);
            let run = |dec: &mut dyn Decoder, discard| {
                dec.reset().unwrap();
                let mut pkt = Packet::new(0, TimeBase::new(1, 25), bytes.to_vec()).with_pts(100);
                pkt.flags.discard = discard;
                dec.send_packet(&pkt).unwrap();
                dec.flush().unwrap();
                let mut out = Vec::new();
                loop {
                    match dec.receive_frame() {
                        Ok(Frame::Video(v)) => {
                            out.push((v.pts, v.planes.into_iter().map(|p| p.data).collect::<Vec<_>>()));
                        }
                        Err(Error::NeedMore | Error::Eof) => return out,
                        other => panic!("unexpected HEVC output: {other:?}"),
                    }
                }
            };
            for discard in [false, true, false] {
                let full = run(control.as_mut(), false);
                let actual = run(candidate.as_mut(), discard);
                assert_eq!(full.len(), 3 * views);
                assert!(full[..views].iter().all(|f| f.0 == Some(100)));
                assert!(full[views..].iter().all(|f| f.0.is_none()));
                let expected = if discard { &full[views..] } else { &full[..] };
                assert_eq!(actual.len(), expected.len(), "{threads} threads, {views} views");
                for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                    assert_eq!(a.0, b.0, "PTS at {i}");
                    assert_eq!(a.1.len(), b.1.len(), "plane count at {i}");
                    for (plane, (got, want)) in a.1.iter().zip(&b.1).enumerate() {
                        assert!(got == want, "{threads} threads, {views} views: frame {i}, plane {plane}");
                    }
                }
            }
        }
    }
}

fn report(dec: &dyn Decoder) -> Option<(u32, u32, PixelFormat)> {
    let (w, h) = dec.output_video_dimensions()?;
    Some((w, h, dec.output_pixel_format()?))
}

/// Receives every available frame, checking each against the next
/// expected layout right after it is returned.
fn receive_all(dec: &mut dyn Decoder, expected: &[(u32, u32, PixelFormat)], seen: &mut usize) {
    loop {
        match dec.receive_frame() {
            Ok(Frame::Video(frame)) => {
                let want = expected[*seen];
                assert_eq!(report(dec), Some(want), "report after frame {seen}");
                assert_geometry(&frame, want, *seen);
                *seen += 1;
            }
            // A shape change is announced by a `Frame::StreamParams`
            // event ahead of its first frame.
            Ok(event) if event.is_stream_params() => {}
            Ok(_) => panic!("non-video frame"),
            Err(Error::NeedMore | Error::Eof) => return,
            Err(e) => panic!("receive: {e}"),
        }
    }
}

/// All five streams in one packet: every parameter set is parsed before
/// the first frame comes out, so the reports must follow the frames.
#[test]
fn each_frame_reports_its_own_size_and_layout() {
    let expected = expected();
    let stream: Vec<u8> = segments()
        .iter()
        .flat_map(|s| s.bytes.iter().copied())
        .collect();
    let mut dec = decoder();
    dec.send_packet(&Packet::new(0, TimeBase::new(1, 25), stream))
        .expect("send");
    // Before any frame is returned, the next frame in output order (the
    // first stream's), not the newest parameter sets.
    assert_eq!(
        report(&*dec),
        Some(expected[0]),
        "report before the first frame"
    );
    let mut seen = 0;
    receive_all(&mut *dec, &expected, &mut seen);
    dec.flush().expect("flush");
    receive_all(&mut *dec, &expected, &mut seen);
    assert_eq!(seen, expected.len(), "frames");
    // After the end, the last frame returned.
    assert_eq!(report(&*dec), expected.last().copied());
}

/// Alternate APIs within each segment. Compare every visible byte with
/// the sequence decoder's independently cropped output, including B frames.
#[test]
fn mixed_output_matches_cropped_pictures() {
    let mut dec = decoder();
    for (i, s) in segments().iter().enumerate() {
        let mut packet = Packet::new(0, TimeBase::new(1, 25), s.bytes.to_vec());
        packet.pts = Some(100 + i as i64);
        dec.send_packet(&packet).unwrap();
        dec.flush().unwrap();
        if i != 0 {
            let Ok(DecodedFrame::Owned(Frame::StreamParams(params))) = dec.receive_decoded() else {
                panic!("missing format change at segment {i}");
            };
            assert_eq!(params.pixel_format, Some(s.format));
            assert_eq!(
                params.color_signal,
                dec.output_params().unwrap().color_signal
            );
        }
        let reference = oxideav_h265::sequence::decode_annexb_sequence(s.bytes).unwrap();
        for (j, f) in reference.iter().enumerate() {
            let output = if j == 1 {
                DecodedFrame::Owned(dec.receive_frame().unwrap())
            } else {
                dec.receive_decoded().unwrap()
            };
            let pic = f.output_picture();
            let native = cfg!(target_endian = "little") && pic.bit_depth_luma() > 8 && j != 1;
            let frame = match output {
                DecodedFrame::Picture(p) if native => {
                    assert_eq!(p.rows(p.plane_count()), 0);
                    assert!(p.row(p.plane_count(), 0).is_none());
                    assert!(p.row(0, p.rows(0)).is_none());
                    p.to_video_frame()
                }
                DecodedFrame::Owned(Frame::Video(v)) if !native => v,
                _ => panic!("wrong output at segment {i}, frame {j}"),
            };
            assert_eq!(dec.output_params_generation(), i as u64);
            assert_eq!(frame.pts, if j == 0 { packet.pts } else { None });
            assert_geometry(&frame, (s.width, s.height, s.format), j);
            let expected = pic.to_planar_u8().unwrap_or_else(|| pic.to_planar_le16());
            let bytes = frame.image_planes().iter().flat_map(|p| &p.data);
            assert!(bytes.eq(&expected), "segment {i}, frame {j}");
        }
        assert!(matches!(dec.receive_decoded(), Err(Error::Eof)));
        dec.reset().unwrap();
    }
}

#[cfg(target_endian = "little")]
#[test]
fn retained_main10_survives_advancing_seeking_and_dropping_decoder() {
    let mut dec = decoder();
    let time_base = TimeBase::new(1, 25);
    let packet = Packet::new(0, time_base, fixture_bytes::MAIN10_HEVC.repeat(3));
    dec.send_packet(&packet).unwrap();
    let Ok(DecodedFrame::Picture(held)) = dec.receive_decoded() else {
        panic!("expected retained Main10 picture");
    };
    assert!(held.retained_bytes() >= 32 * 32 * 3);
    let next = Packet::new(0, time_base, fixture_bytes::I_THEN_P_HEVC.to_vec());
    dec.send_packet(&next).unwrap();
    dec.reset().unwrap(); // Discard queued pictures and pending slices.
    assert!(matches!(dec.receive_decoded(), Err(Error::NeedMore)));
    dec.send_packet(&next).unwrap();
    dec.flush().unwrap();
    assert!(matches!(dec.receive_frame(), Ok(Frame::StreamParams(_))));
    assert!(matches!(
        dec.receive_decoded(),
        Ok(DecodedFrame::Owned(Frame::Video(_)))
    ));
    drop(dec);

    let frame = held.to_video_frame();
    let bytes = frame.image_planes().iter().flat_map(|p| &p.data);
    assert!(bytes.eq(&fixture_bytes::MAIN10_YUV[..32 * 32 * 3]));
}

/// One NAL unit per packet, receiving after each, as a demuxer feeds it.
#[test]
fn reports_change_with_the_frame_that_carries_the_change() {
    let expected = expected();
    let stream: Vec<u8> = segments()
        .iter()
        .flat_map(|s| s.bytes.iter().copied())
        .collect();
    let starts: Vec<usize> = (0..stream.len().saturating_sub(3))
        .filter(|&i| stream[i..i + 3] == [0, 0, 1])
        .collect();
    let mut dec = decoder();
    let mut seen = 0;
    for (k, &start) in starts.iter().enumerate() {
        let end = starts.get(k + 1).copied().unwrap_or(stream.len());
        let nal = [&[0u8][..], &stream[start..end]].concat();
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 25), nal))
            .expect("send");
        receive_all(&mut *dec, &expected, &mut seen);
    }
    dec.flush().expect("flush");
    receive_all(&mut *dec, &expected, &mut seen);
    assert_eq!(seen, expected.len(), "frames");
}
