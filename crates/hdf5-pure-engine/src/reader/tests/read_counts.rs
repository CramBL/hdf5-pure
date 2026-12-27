use test_util_io::CountingSource;

pub(super) fn measure_counted_reads<S>(
    source: &CountingSource<S>,
    read: impl FnOnce(),
) -> (usize, usize) {
    let reads = source.read_count();
    let bytes = source.bytes_read();
    read();
    (source.read_count() - reads, source.bytes_read() - bytes)
}
