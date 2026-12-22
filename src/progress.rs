//! Row-progressive publication of a picture still being decoded — the
//! frame-threaded decoder's reference store.
//!
//! With a thread budget the [`crate::sequence::SequenceDecoder`] runs
//! the slice data of several pictures at once, in decode order. A
//! picture whose reconstruction is still under way can already be a
//! reference of a later one. Once a reader needs early access, the
//! worker publishes final CTB rows — reconstructed, deblocked (§8.7.2) and SAO-
//! filtered (§8.7.3), which is one CTB row behind the reconstruction
//! because the next row's horizontal edges and the SAO window reach
//! into it — together with that row's motion cells (the §8.5.3.2.8
//! collocated motion). A reader blocks until the rows its motion
//! vector (plus the interpolation filter taps, after the `Clip3` edge
//! extension) or its collocated position reaches are published; every
//! sample it reads is therefore the final sample the serial decoder
//! would read.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::motion::{MotionCell, MotionField};
use crate::picture::{Picture, Plane};

/// Luma lines per published band.
const BAND: usize = 4;

/// One in-flight picture: its geometry, the published sample lines and
/// the published motion rows.
#[derive(Debug)]
pub(crate) struct InFlightPicture {
    /// `CtbLog2SizeY`.
    ctb_log2: u32,
    /// Number of CTB rows (`PicHeightInCtbsY`).
    rows: usize,
    /// Plane widths (luma, Cb, Cr) and heights.
    dims: [(usize, usize); 3],
    /// `SubHeightC` of each plane (1 for luma).
    sub_h: [usize; 3],
    /// Final samples per plane per band of [`BAND`] luma lines.
    bands: [Vec<OnceLock<Box<[u16]>>>; 3],
    /// Motion cells per CTB row.
    motion: Vec<OnceLock<MotionField>>,
    /// Only snapshot prefixes for readers that got here before finish.
    /// These are hints: missing a concurrent request delays the reader
    /// until the next row or finish, which always wakes both sets.
    need_samples: AtomicBool,
    need_motion: AtomicBool,
    /// Luma lines published (a prefix; chroma follows at `SubHeightC`).
    lines: AtomicUsize,
    /// CTB rows of motion published (a prefix).
    motion_rows: AtomicUsize,
    /// The finished picture and motion field, once the worker is done:
    /// readers then take the whole planes directly.
    done: OnceLock<(Picture, Arc<MotionField>)>,
    lock: Mutex<()>,
    cv: Condvar,
}

impl InFlightPicture {
    /// The store for a picture of `geometry`'s format (only its
    /// dimensions are read) with `1 << ctb_log2` luma rows per CTB row.
    pub(crate) fn new(geometry: &Picture, ctb_log2: u32) -> Self {
        let ctb = 1usize << ctb_log2;
        let (pw, ph) = geometry.plane_dims(Plane::Luma);
        let rows = ph.div_ceil(ctb);
        let chroma = geometry.chroma_array_type() != 0;
        let (cw, ch) = if chroma {
            geometry.plane_dims(Plane::Cb)
        } else {
            (0, 0)
        };
        let sh = if chroma && ch > 0 { ph / ch } else { 1 };
        let n_bands = ph.div_ceil(BAND);
        let bands = || (0..n_bands).map(|_| OnceLock::new()).collect::<Vec<_>>();
        Self {
            ctb_log2,
            rows,
            dims: [(pw, ph), (cw, ch), (cw, ch)],
            sub_h: [1, sh, sh],
            bands: [bands(), bands(), bands()],
            motion: (0..rows).map(|_| OnceLock::new()).collect(),
            need_samples: AtomicBool::new(false),
            need_motion: AtomicBool::new(false),
            lines: AtomicUsize::new(0),
            motion_rows: AtomicUsize::new(0),
            done: OnceLock::new(),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    /// The finished picture and motion field (see [`Self::finish`]).
    pub(crate) fn done(&self) -> Option<&(Picture, Arc<MotionField>)> {
        self.done.get()
    }

    /// The worker is done: everything is published, and later reads go
    /// straight to the whole picture.
    pub(crate) fn finish(&self, picture: Picture, motion: Arc<MotionField>) {
        // Readers that already hold a prefix keep borrowing it. For
        // all uncopied bands, publish the final storage before waking.
        let _ = self.done.set((picture, motion));
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.lines.store(self.height(), Ordering::Release);
        self.motion_rows.store(self.rows, Ordering::Release);
        self.cv.notify_all();
    }

    /// The picture height in luma lines.
    pub(crate) fn height(&self) -> usize {
        self.dims[0].1
    }

    /// Block until `counter` reaches `n`.
    fn wait_for(&self, counter: &AtomicUsize, n: usize, demand: &AtomicBool) {
        if counter.load(Ordering::Acquire) >= n {
            return;
        }
        demand.store(true, Ordering::Relaxed);
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while counter.load(Ordering::Acquire) < n {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Block until plane row `y` (clamped into the plane) and every row
    /// above it are published.
    pub(crate) fn wait_plane_row(&self, plane: usize, y: i32) {
        let h = self.dims[plane].1 as i32;
        let y = y.clamp(0, (h - 1).max(0)) as usize;
        let need = ((y + 1) * self.sub_h[plane]).min(self.dims[0].1);
        self.wait_for(&self.lines, need, &self.need_samples);
    }

    /// `(rows per band, row width)` of `plane`.
    #[inline]
    pub(crate) fn band_geom(&self, plane: usize) -> (usize, usize) {
        (BAND / self.sub_h[plane], self.dims[plane].0)
    }

    /// Band `b` of `plane` (published).
    #[inline]
    pub(crate) fn band(&self, plane: usize, b: usize) -> &[u16] {
        if let Some(samples) = self.bands[plane][b].get() {
            return samples;
        }
        let pic = &self.done.get().expect("a published band").0;
        let (w, h) = self.dims[plane];
        let bh = BAND / self.sub_h[plane];
        let samples = pic.plane([Plane::Luma, Plane::Cb, Plane::Cr][plane]);
        &samples[b * bh * w..((b + 1) * bh).min(h) * w]
    }

    /// Plane row `y` (published).
    pub(crate) fn row(&self, plane: usize, y: usize) -> &[u16] {
        let bh = BAND / self.sub_h[plane];
        let w = self.dims[plane].0;
        let band = self.band(plane, y / bh);
        let o = (y % bh) * w;
        &band[o..o + w]
    }

    /// The collocated motion cell covering luma `(x, y)`, once its CTB
    /// row is published.
    pub(crate) fn cell_at(&self, x: usize, y: usize) -> MotionCell {
        if let Some((_, motion)) = self.done.get() {
            return motion.cell_at(x, y);
        }
        let r = (y >> self.ctb_log2).min(self.rows.saturating_sub(1));
        self.wait_for(&self.motion_rows, r + 1, &self.need_motion);
        match self.motion[r].get() {
            Some(row) => row.cell_at(x, y),
            None => self
                .done
                .get()
                .expect("a published CTB row")
                .1
                .cell_at(x, y),
        }
    }

    fn notify(&self, counter: &AtomicUsize, value: usize) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        counter.store(value, Ordering::Release);
        self.cv.notify_all();
    }

    /// Publish the final luma lines `published .. upto` (a multiple of
    /// the band height, or the picture height) and the matching chroma
    /// lines from the worker's whole-picture `pic`.
    pub(crate) fn publish_lines(&self, upto: usize, pic: &Picture) {
        if !self.need_samples.load(Ordering::Relaxed) {
            return;
        }
        let (_, ph) = self.dims[0];
        let upto = upto.min(ph);
        let from = self.lines.load(Ordering::Acquire);
        if upto <= from {
            return;
        }
        for b in from / BAND..upto.div_ceil(BAND) {
            for (pi, plane) in [Plane::Luma, Plane::Cb, Plane::Cr].into_iter().enumerate() {
                let (w, h) = self.dims[pi];
                if w == 0 {
                    let _ = self.bands[pi][b].set(Box::new([]));
                    continue;
                }
                let bh = BAND / self.sub_h[pi];
                let (y0, y1) = (b * bh, ((b + 1) * bh).min(h));
                let (buf, _) = pic.plane_slice(plane);
                let _ = self.bands[pi][b].set(buf[y0 * w..y1 * w].into());
            }
        }
        self.notify(&self.lines, upto);
    }

    /// Publish the motion cells of CTB rows `published .. upto`.
    pub(crate) fn publish_motion(&self, upto: usize, field: &MotionField) {
        if !self.need_motion.load(Ordering::Relaxed) {
            return;
        }
        let upto = upto.min(self.rows);
        let from = self.motion_rows.load(Ordering::Acquire);
        if upto <= from {
            return;
        }
        let ctb = 1usize << self.ctb_log2;
        let (_, ph) = self.dims[0];
        for (r, slot) in self.motion.iter().enumerate().take(upto).skip(from) {
            let y0 = r * ctb;
            let _ = slot.set(field.band_copy(y0, ctb.min(ph - y0)));
        }
        self.notify(&self.motion_rows, upto);
    }

    /// Failed worker: copy the finalized prefix before the original
    /// storage disappears, even when no reader has arrived yet.
    pub(crate) fn preserve(&self, lines: usize, pic: &Picture, rows: usize, field: &MotionField) {
        self.need_samples.store(true, Ordering::Relaxed);
        self.need_motion.store(true, Ordering::Relaxed);
        self.publish_motion(rows, field);
        self.publish_lines(lines, pic);
    }

    /// Publish everything not published yet with whatever the worker
    /// holds (zero samples, intra cells — a failed or abandoned
    /// picture), so no reader blocks.
    pub(crate) fn abandon(&self) {
        for (pi, bands) in self.bands.iter().enumerate() {
            let (w, h) = self.dims[pi];
            let bh = BAND / self.sub_h[pi];
            for (b, slot) in bands.iter().enumerate() {
                let n = if w == 0 {
                    0
                } else {
                    (((b + 1) * bh).min(h).saturating_sub(b * bh)) * w
                };
                slot.get_or_init(|| vec![0u16; n].into());
            }
        }
        let ctb = 1usize << self.ctb_log2;
        let (pw, ph) = self.dims[0];
        for (r, slot) in self.motion.iter().enumerate() {
            let y0 = r * ctb;
            slot.get_or_init(|| MotionField::new_band(pw, ph, y0, ctb.min(ph - y0)));
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.lines.store(ph, Ordering::Release);
        self.motion_rows.store(self.rows, Ordering::Release);
        self.cv.notify_all();
    }
}

/// A shared handle on an [`InFlightPicture`]: equal only to itself.
#[derive(Debug, Clone)]
pub(crate) struct Pending(pub(crate) Arc<InFlightPicture>);

impl PartialEq for Pending {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Pending {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn picture() -> (Picture, Arc<MotionField>) {
        let mut pic = Picture::new(32, 34, 1, 10, 10);
        for (i, plane) in [Plane::Luma, Plane::Cb, Plane::Cr].into_iter().enumerate() {
            for (j, sample) in pic.plane_mut(plane).0.iter_mut().enumerate() {
                *sample = ((i * 213 + j + 1) % 1024) as u16;
            }
        }
        let mut motion = MotionField::new(32, 34);
        motion.fill_rect(
            0,
            0,
            32,
            34,
            MotionCell {
                pred_flag_l0: true,
                ref_poc_l0: 7,
                mv_l0: [-18, 4],
                ..MotionCell::default()
            },
        );
        (pic, Arc::new(motion))
    }

    #[test]
    fn late_reader_borrows_finished_planes_including_partial_chroma_bands() {
        let (pic, field) = picture();
        let progress = InFlightPicture::new(&pic, 4);
        progress.publish_motion(2, &field);
        progress.publish_lines(32, &pic);
        progress.finish(pic, field);
        let (pic, motion) = progress.done().unwrap();
        for (i, plane) in [Plane::Luma, Plane::Cb, Plane::Cr].into_iter().enumerate() {
            let (w, h) = pic.plane_dims(plane);
            progress.wait_plane_row(i, h as i32 + 1);
            for y in 0..h {
                let row = &pic.plane(plane)[y * w..][..w];
                assert!(std::ptr::eq(row, progress.row(i, y)));
            }
        }
        assert_eq!(progress.cell_at(8, 33), motion.cell_at(8, 33));
        assert!(progress.motion.iter().all(|row| row.get().is_none()));
    }

    #[test]
    fn failed_picture_keeps_the_same_finalized_prefix_for_late_readers() {
        let (pic, motion) = picture();
        // Error during a filter, between CTB rows, or after the last CTB.
        for (lines, rows) in [(0, 1), (12, 1), (28, 2), (34, 3)] {
            for early in [true, false] {
                let p = InFlightPicture::new(&pic, 4);
                p.need_samples.store(early, Ordering::Relaxed);
                p.need_motion.store(early, Ordering::Relaxed);
                p.publish_motion(rows, &motion);
                p.publish_lines(lines, &pic);
                p.preserve(lines, &pic, rows, &motion);
                p.abandon();
                for (i, plane) in [Plane::Luma, Plane::Cb, Plane::Cr].into_iter().enumerate() {
                    let (w, h) = pic.plane_dims(plane);
                    p.wait_plane_row(i, h as i32 - 1);
                    for y in 0..h {
                        let row = p.row(i, y);
                        if y * p.sub_h[i] < lines {
                            assert_eq!(row, &pic.plane(plane)[y * w..][..w]);
                        } else {
                            assert!(row.iter().all(|&v| v == 0));
                        }
                    }
                }
                for y in 0..34 {
                    assert_eq!(p.cell_at(8, y).pred_flag_l0, y / 16 < rows);
                }
            }
        }
    }

    #[test]
    fn early_readers_get_final_prefixes_then_finish_or_abandon_unblocks_the_tail() {
        for success in [true, false] {
            let (pic, motion) = picture();
            let p = InFlightPicture::new(&pic, 4);
            p.publish_lines(8, &pic);
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::scope(|s| {
                let out = tx.clone();
                let progress = &p;
                let pixels = s.spawn(move || {
                    progress.wait_plane_row(1, 7);
                    out.send(i32::from(progress.row(1, 7)[2])).unwrap();
                    progress.wait_plane_row(0, 33);
                    i32::from(progress.row(0, 33)[1])
                });
                let mc = s.spawn(move || {
                    tx.send(progress.cell_at(8, 9).ref_poc_l0).unwrap();
                    progress.cell_at(8, 33)
                });
                let deadline = Instant::now() + Duration::from_secs(5);
                while !(p.need_motion.load(Ordering::Relaxed)
                    && p.need_samples.load(Ordering::Relaxed))
                    && Instant::now() < deadline
                {
                    std::thread::yield_now();
                }
                p.publish_lines(16, &pic);
                p.publish_motion(1, &motion);
                let first = rx.recv_timeout(Duration::from_secs(2));
                let second = rx.recv_timeout(Duration::from_secs(2));
                let expected = pic.sample(Plane::Cb, 2, 7);
                let tail = if success {
                    pic.sample(Plane::Luma, 1, 33)
                } else {
                    0
                };
                if success {
                    p.finish(pic, motion);
                } else {
                    p.abandon();
                }
                let mut got = [first.unwrap(), second.unwrap()];
                got.sort();
                assert_eq!(got, [7, expected]);
                assert_eq!(mc.join().unwrap().ref_poc_l0 == 7, success);
                assert_eq!(pixels.join().unwrap(), tail);
            });
        }
    }
}
