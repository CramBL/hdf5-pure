use crate::edit::SyncPolicy;

use super::support::{self, Recording, Verdict};

#[rstest::rstest]
#[case::immediate(InitializationWrite::Immediate)]
#[case::borrowed(InitializationWrite::Borrowed)]
#[case::owned(InitializationWrite::Owned)]
fn deferred_initialization_survives_every_completed_write(
    #[case] operation: InitializationWrite,
    #[values(false, true)] staged_creation: bool,
    #[values(false, true)] filtered: bool,
    #[values(false, true)] paged: bool,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] sync: SyncPolicy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("initialize.h5");
    let header = support::deferred_base_with_creation(&path, filtered, paged, staged_creation);
    let recording = Recording::of("initialize", &path, |path| {
        let file = crate::File::open_rw_with_options(
            path,
            crate::FileAccessProperties::new().with_sync_policy(sync),
        )
        .unwrap();
        operation.run(file.dataset("d").unwrap());
        file.close().unwrap();
    });
    let states = core::cell::Cell::new(0_u8);
    recording.replay_every_prefix(
        directory.path(),
        |path| {
            match support::inspect_deferred_pair(path, header) {
                Ok(allocated) => states.set(states.get() | if allocated { 2 } else { 1 }),
                Err(error) => return Verdict::Loud(std::format!("{error:?}")),
            }
            match support::appended_prefix_is_intact(path, 0, 11) {
                Verdict::Clean => {}
                other @ (Verdict::Loud(_) | Verdict::Silent(_)) => return other,
            }
            match support::persisted_free_space_holds_nothing_live(path) {
                Verdict::Clean => {}
                other @ (Verdict::Loud(_) | Verdict::Silent(_)) => return other,
            }
            let before = std::fs::read(path).unwrap();
            let file = crate::File::open(path).unwrap();
            let values = file.dataset("d").unwrap().read::<i32>().unwrap();
            file.close().unwrap();
            assert_eq!(std::fs::read(path).unwrap(), before);
            if values.is_empty() && states.get() & 2 != 0 {
                states.set(states.get() | 4);
            }
            let resumed = crate::File::open_rw_with_options(
                path,
                crate::FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
            )
            .and_then(|file| {
                file.dataset("d")?
                    .append(&(i32::try_from(values.len()).unwrap()..13).collect::<Vec<_>>())?;
                file.close()
            });
            if let Err(error) = resumed {
                return Verdict::Loud(std::format!("resuming initialization: {error:?}"));
            }
            support::appended_prefix_is_intact(path, 13, 13)
        },
        |path| support::appended_all_the_way(path, 11),
    );
    assert_eq!(
        states.get(),
        7,
        "unallocated, allocated empty, and data states must occur"
    );
}

enum InitializationWrite {
    Borrowed,
    Immediate,
    Owned,
}

impl InitializationWrite {
    fn run(self, mut target: crate::Dataset) {
        let values: Vec<i32> = (0..11).collect();
        match self {
            Self::Borrowed => {
                let mut appender = target.buffered_appender().unwrap();
                appender.append(&values).unwrap();
                appender.finish().unwrap();
            }
            Self::Immediate => target.append(&values).unwrap(),
            Self::Owned => {
                let mut appender = target.into_buffered_appender().unwrap();
                appender.append(&values).unwrap();
                appender.finish().unwrap();
            }
        }
    }
}
