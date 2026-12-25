//! Typed `MatTable` / `MatTimetable` / `MatColumn` views over a real MATLAB
//! fixture (BSD-3, `foreverallama/matio`; see `tests/data/matlab/NOTICE.md`).
//! Expected values come from the generator `tests/data/generators/test_tables_gen.m`.

use hdf5_pure_mat::{MatColumn, MatTable, MatTimetable};
use serde::Deserialize;
use test_util_hdf5::mat_file;

const FIXTURE: &str = "matlab/test_tables_v73.mat";

#[test]
fn mattable_shape_names_and_numeric_columns() {
    #[derive(Deserialize)]
    struct File {
        table_numeric: MatTable,
    }
    let t = mat_file::decode_fixture(test_util::data(FIXTURE), hdf5_pure_mat::from_bytes::<File>)
        .table_numeric;
    assert_eq!(t.num_rows(), 3);
    assert_eq!(t.num_variables(), 2);
    assert_eq!(t.variable_names().collect::<Vec<_>>(), ["Var1", "Var2"]);
    assert!(t.row_names().is_empty());
    assert_eq!(t.column("Var1").unwrap().as_f64().unwrap(), [1.1, 2.2, 3.3]);
    assert_eq!(t.column("Var2").unwrap().as_f64().unwrap(), [4.4, 5.5, 6.6]);
    assert!(t.column("nope").is_none());
}

#[test]
fn mattable_text_datetime_duration_columns() {
    #[derive(Deserialize)]
    struct File {
        table_strings: MatTable,
        table_time: MatTable,
    }
    let f = mat_file::decode_fixture(test_util::data(FIXTURE), hdf5_pure_mat::from_bytes::<File>);

    assert_eq!(
        f.table_strings
            .column("Var1")
            .unwrap()
            .as_strings()
            .unwrap(),
        ["apple", "banana", "cherry"]
    );

    let t = f.table_time;
    match t.column("Time") {
        Some(MatColumn::Datetime(d)) => assert_eq!(
            d.millis_utc,
            vec![
                1_577_836_800_000.0,
                1_577_923_200_000.0,
                1_578_009_600_000.0
            ]
        ),
        other => panic!(
            "Time should be Datetime, got {:?}",
            other.map(MatColumn::kind)
        ),
    }
    match t.column("Duration") {
        Some(MatColumn::Duration(d)) => {
            assert_eq!(d.millis, vec![30_000.0, 60_000.0, 90_000.0]);
        }
        other => panic!(
            "Duration should be Duration, got {:?}",
            other.map(MatColumn::kind)
        ),
    }
}

#[test]
fn mattable_row_names_are_exposed() {
    #[derive(Deserialize)]
    struct File {
        table_row_names: MatTable,
    }
    let t = mat_file::decode_fixture(test_util::data(FIXTURE), hdf5_pure_mat::from_bytes::<File>)
        .table_row_names;
    assert_eq!(t.row_names(), ["R1", "R2", "R3"]);
    assert_eq!(t.variable_names().collect::<Vec<_>>(), ["Col1", "Col2"]);
    assert_eq!(t.column("Col1").unwrap().as_f64().unwrap(), [1.0, 2.0, 3.0]);
}

#[test]
fn mattable_multicolumn_variable_keeps_shape() {
    // `multicoldata = [1,4;2,5;3,6]` is a single 3×2 variable in the table.
    #[derive(Deserialize)]
    struct File {
        table_multi_col_data: MatTable,
    }
    let t = mat_file::decode_fixture(test_util::data(FIXTURE), hdf5_pure_mat::from_bytes::<File>)
        .table_multi_col_data;
    let m = t.column("multicoldata").unwrap().as_matrix().unwrap();
    assert_eq!(m.rows(), 3);
    assert_eq!(m.cols(), 2);
    assert_eq!(m.data(), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn mattable_struct_column_is_other() {
    #[derive(Deserialize)]
    struct File {
        table_with_objects: MatTable,
    }
    let t = mat_file::decode_fixture(test_util::data(FIXTURE), hdf5_pure_mat::from_bytes::<File>)
        .table_with_objects;
    assert_eq!(t.column("C").unwrap().kind(), "other");
}

#[test]
fn mattimetable_datetime_rowtimes() {
    #[derive(Deserialize)]
    struct File {
        timetable_datetime: MatTimetable,
    }
    let tt = mat_file::decode_fixture(test_util::data(FIXTURE), hdf5_pure_mat::from_bytes::<File>)
        .timetable_datetime;
    assert_eq!(tt.num_rows(), 3);
    assert_eq!(tt.variable_names().collect::<Vec<_>>(), ["data1"]);
    assert_eq!(
        tt.column("data1").unwrap().as_f64().unwrap(),
        [1.0, 2.0, 3.0]
    );
    match tt.row_times() {
        Some(MatColumn::Datetime(d)) => assert_eq!(
            d.millis_utc,
            vec![
                1_672_531_200_000.0,
                1_672_617_600_000.0,
                1_672_704_000_000.0
            ]
        ),
        other => panic!(
            "rowTimes should be Datetime, got {:?}",
            other.map(MatColumn::kind)
        ),
    }
}

#[test]
fn table_meta_key_does_not_leak_into_plain_targets() {
    // The reserved metadata entry must be invisible to ordinary targets: a
    // `deny_unknown_fields` struct of just the columns deserializes, and a
    // homogeneous column map sees only the real columns.
    use alloc::collections::BTreeMap;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Strict {
        #[serde(rename = "Var1")]
        var1: Vec<f64>,
        #[serde(rename = "Var2")]
        var2: Vec<f64>,
    }
    #[derive(Deserialize)]
    struct File {
        table_numeric: Strict,
    }

    #[derive(Deserialize)]
    struct MapFile {
        table_numeric: BTreeMap<String, Vec<f64>>,
    }

    let f = mat_file::decode_fixture(test_util::data(FIXTURE), hdf5_pure_mat::from_bytes::<File>);
    assert_eq!(f.table_numeric.var1, vec![1.1, 2.2, 3.3]);
    assert_eq!(f.table_numeric.var2, vec![4.4, 5.5, 6.6]);

    let m = mat_file::decode_fixture(
        test_util::data(FIXTURE),
        hdf5_pure_mat::from_bytes::<MapFile>,
    );
    assert_eq!(m.table_numeric.keys().collect::<Vec<_>>(), ["Var1", "Var2"]);
    assert_eq!(m.table_numeric["Var2"], vec![4.4, 5.5, 6.6]);
}

#[test]
fn mattimetable_rowtimes_from_sample_rate_and_time_step() {
    #[derive(Deserialize)]
    struct File {
        timetable_from_sample_rate: MatTimetable,
        timetable_from_duration: MatTimetable,
        timetable_from_starttime_duration: MatTimetable,
        timetable_from_starttime_datetime: MatTimetable,
        #[serde(rename = "timetable_from_starttime_calendarDuration")]
        timetable_from_starttime_calendar_duration: MatTimetable,
    }
    let f = mat_file::decode_fixture(test_util::data(FIXTURE), hdf5_pure_mat::from_bytes::<File>);
    let millis = |tt: &MatTimetable| match tt.row_times() {
        Some(MatColumn::Duration(d)) => d.millis.clone(),
        Some(MatColumn::Datetime(d)) => d.millis_utc.clone(),
        other => panic!("unexpected row times {:?}", other.map(MatColumn::kind)),
    };
    assert_eq!(millis(&f.timetable_from_sample_rate), [0.0, 0.1, 0.2]);
    assert_eq!(millis(&f.timetable_from_duration), [0.0, 1000.0, 2000.0]);
    assert_eq!(
        millis(&f.timetable_from_starttime_duration),
        [10_000.0, 11_000.0, 12_000.0]
    );
    assert_eq!(
        millis(&f.timetable_from_starttime_datetime),
        [
            1_577_836_800_000.0,
            1_577_836_801_000.0,
            1_577_836_802_000.0
        ]
    );
    // A calendar step (months) has no fixed length in milliseconds.
    assert_eq!(
        f.timetable_from_starttime_calendar_duration
            .row_times()
            .map(MatColumn::kind),
        Some("other")
    );
}

#[test]
fn mattimetable_duration_rowtimes() {
    #[derive(Deserialize)]
    struct File {
        timetable_duration: MatTimetable,
    }
    let tt = mat_file::decode_fixture(test_util::data(FIXTURE), hdf5_pure_mat::from_bytes::<File>)
        .timetable_duration;
    match tt.row_times() {
        Some(MatColumn::Duration(d)) => {
            assert_eq!(d.millis, vec![10_000.0, 20_000.0, 30_000.0]);
        }
        other => panic!(
            "rowTimes should be Duration, got {:?}",
            other.map(MatColumn::kind)
        ),
    }
}
