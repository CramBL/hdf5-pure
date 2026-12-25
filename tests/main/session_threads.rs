use core::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use hdf5_pure::{FileBuilder, MaxExtent};
use test_util::temp;
use test_util_hdf5::session;

#[test]
fn appends_finish_while_eight_threads_read_the_session_in_a_loop() {
    let path = temp::temp_path("session-threads.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("rows")
        .with_data(&[0u64])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[4])
        .with_shuffle();
    let samples: Vec<u32> = (0..16_384).collect();
    builder
        .create_dataset("samples")
        .with_data(&samples)
        .with_chunks(&[1024])
        .with_shuffle();
    builder.write(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    let appended = AtomicBool::new(false);

    thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                let rows = file.dataset("rows").unwrap();
                while !appended.load(Ordering::Relaxed) {
                    let samples_read = file.dataset("samples").unwrap().read::<u32>().unwrap();
                    assert_eq!(samples_read, samples);
                    let values = rows.read::<u64>().unwrap();
                    let expected: Vec<u64> = (0..values.len() as u64).collect();
                    assert_eq!(values, expected);
                }
            });
        }
        let mut rows = file.dataset("rows").unwrap();
        let result = (1..64u64).try_for_each(|value| rows.append(&[value]));
        appended.store(true, Ordering::Relaxed);
        result.unwrap();
    });

    let expected: Vec<u64> = (0..64).collect();
    assert_eq!(
        file.dataset("rows").unwrap().read::<u64>().unwrap(),
        expected
    );
    file.close().unwrap();
}
