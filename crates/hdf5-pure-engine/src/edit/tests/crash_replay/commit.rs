use std::path::Path;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::MaxExtent;

use super::support::{Recording, Verdict};
use crate::PersistedFreeSpacePolicy;
use crate::edit::{AppendBuilder, AppendTarget, SyncPolicy, WriteEngine};
use crate::error::{Error, FormatError};
use crate::file_lock::FileLocking;
use crate::file_space_info::FileSpacePageSize;
use crate::object_path::ObjectPathBuf;
use crate::reader::File;
use crate::source::MetadataCacheConfig;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::writer::FileBuilder;

// Sweeps staged commits with default and paged file space, with and without a metadata cache.
#[test]
fn committing_survives_a_crash_at_every_write() {
    for paged in [false, true] {
        for cached in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("commit.h5");
            commit_base(&path, paged);
            let label = std::format!(
                "commit-{}-{}",
                if paged { "paged" } else { "plain" },
                if cached { "cached" } else { "uncached" }
            );

            let rec = Recording::of(&label, &path, |p| {
                let mut s = if cached {
                    WriteEngine::open_rw(
                        p,
                        MetadataCacheConfig::new(64 * 1024),
                        FileLocking::Enabled,
                        PersistedFreeSpacePolicy::Tolerant,
                    )
                    .unwrap()
                } else {
                    WriteEngine::open_with_locking(p, FileLocking::Enabled).unwrap()
                };
                s.set_sync_policy(SyncPolicy::OnClose);
                for r in 0..CHURN {
                    churn(&mut s, r);
                }
                if paged {
                    s.finalize_persist().unwrap();
                }
                drop(s);
            });

            rec.assert_positioned(1, 0);
            rec.replay_every_prefix(
                dir.path(),
                commit_state_is_one_or_the_other,
                every_round_committed,
            );
        }
    }
}

#[test]
fn committed_datatype_attributes_and_reclamation_survive_a_crash_at_every_write() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("committed-dt-crash.h5");
    let mut b = FileBuilder::new();
    b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    b.commit_datatype("existing_t", Datatype::i32());
    b.commit_datatype("anon_t", Datatype::i32());
    b.set_attr_committed("a_existing", AttrValue::I32(1), "existing_t");
    b.set_attr_committed("a_anon", AttrValue::I32(2), "anon_t");
    b.write(&path).unwrap();

    let rec = Recording::of("committed-dt-crash", &path, |p| {
        let mut s = WriteEngine::open_with_locking(p, FileLocking::Enabled).unwrap();
        s.set_sync_policy(SyncPolicy::OnClose);

        s.delete(&ObjectPathBuf::parse("anon_t").unwrap()).unwrap();
        s.commit_datatype(&ObjectPathBuf::parse("new_t").unwrap(), Datatype::f64())
            .unwrap();
        s.remove_group_attr(&ObjectPathBuf::root(), "a_existing")
            .unwrap();
        s.set_group_attr_committed(
            &ObjectPathBuf::root(),
            "b_existing",
            AttrValue::I32(10),
            ObjectPathBuf::parse("existing_t").unwrap(),
        )
        .unwrap();
        s.set_group_attr_committed(
            &ObjectPathBuf::root(),
            "b_new",
            AttrValue::F64(2.5),
            ObjectPathBuf::parse("new_t").unwrap(),
        )
        .unwrap();
        s.commit().unwrap();

        s.remove_group_attr(&ObjectPathBuf::root(), "a_anon")
            .unwrap();
        s.commit().unwrap();

        drop(s);
    });

    rec.replay_every_prefix(
        dir.path(),
        |prefix_path| {
            let read = (|| -> Result<_, Error> {
                let f = File::open(prefix_path)?;
                let rc = f.root().named_datatype_references("existing_t")?;
                let a_existing = f
                    .root()
                    .attr("a_existing")?
                    .map(|attr| attr.value())
                    .transpose()?;
                let b_existing = f
                    .root()
                    .attr("b_existing")?
                    .map(|attr| attr.value())
                    .transpose()?;
                let b_new = f
                    .root()
                    .attr("b_new")?
                    .map(|attr| attr.value())
                    .transpose()?;
                let new_rc = if b_new.is_some() {
                    Some(f.root().named_datatype_references("new_t")?)
                } else {
                    None
                };
                let a_anon = f
                    .root()
                    .attr("a_anon")?
                    .map(|attr| attr.value())
                    .transpose()?;
                f.close()?;
                Ok((rc, a_existing, b_existing, b_new, new_rc, a_anon))
            })();
            Verdict::of(
                read,
                |(rc, a_existing, b_existing, b_new, new_rc, a_anon)| {
                    if !(2..=3).contains(&rc) {
                        return Err(std::format!(
                            "existing_t refcount out of crash-safe range [2, 3]: {rc}"
                        ));
                    }
                    if let Some(val) = a_existing
                        && val != AttrValue::I32(1)
                    {
                        return Err(std::format!("unexpected a_existing value: {val:?}"));
                    }
                    if let Some(val) = b_existing {
                        if val != AttrValue::I32(10) {
                            return Err(std::format!("unexpected b_existing value: {val:?}"));
                        }
                        if b_new != Some(AttrValue::F64(2.5)) {
                            return Err(std::format!("unexpected b_new value: {b_new:?}"));
                        }
                        if new_rc != Some(2) {
                            return Err(std::format!("unexpected new_t refcount: {new_rc:?}"));
                        }
                    }
                    if let Some(val) = a_anon
                        && val != AttrValue::I32(2)
                    {
                        return Err(std::format!("unexpected a_anon value: {val:?}"));
                    }
                    Ok(())
                },
            )
        },
        |final_path| {
            let f = File::open(final_path)
                .map_err(|e| std::format!("final file did not open: {e:?}"))?;
            if f.root()
                .named_datatype_references("existing_t")
                .map_err(|e| std::format!("{e:?}"))?
                != 2
            {
                return Err("final existing_t refcount != 2".into());
            }
            if f.root()
                .named_datatype_references("new_t")
                .map_err(|e| std::format!("{e:?}"))?
                != 2
            {
                return Err("final new_t refcount != 2".into());
            }
            if f.root()
                .attr("a_anon")
                .map_err(|e| std::format!("{e:?}"))?
                .is_some()
            {
                return Err("final a_anon still present".into());
            }
            if f.root()
                .attr("a_existing")
                .map_err(|e| std::format!("{e:?}"))?
                .is_some()
            {
                return Err("final a_existing still present".into());
            }
            if f.root()
                .attr("b_existing")
                .map_err(|e| std::format!("{e:?}"))?
                .is_none()
            {
                return Err("final b_existing missing".into());
            }
            f.close().map_err(|e| std::format!("{e:?}"))?;
            Ok(())
        },
    );
    dir.close().unwrap();
}

/// Builds the baseline file with growable `d`, `doomed{r}` datasets, and `slot`.
fn commit_base(path: &Path, paged: bool) {
    let mut b = FileBuilder::new();
    if paged {
        b.with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_page_size(FileSpacePageSize::DEFAULT),
        );
    }
    b.create_dataset("d")
        .with_data::<i32>(&(0..COMMIT_BASE).collect::<Vec<i32>>())
        .with_shape(&[COMMIT_BASE as u64])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[COMMIT_STEP as u64]);
    for r in 0..CHURN {
        let v = doomed_values(r);
        b.create_dataset(&std::format!("doomed{r}"))
            .with_data::<i32>(&v)
            .with_shape(&[v.len() as u64]);
    }
    let v = slot_values(0);
    b.create_dataset("slot")
        .with_data::<i32>(&v)
        .with_shape(&[v.len() as u64]);
    b.write(path).unwrap();
}

/// Runs one churn round of in-place append, staged create, delete, replacement, and commit.
fn churn(s: &mut WriteEngine, r: i32) {
    let from = COMMIT_BASE + r * COMMIT_STEP;
    let mut b = AppendBuilder::new();
    b.append::<i32>(&(from..from + COMMIT_STEP).collect::<Vec<_>>());
    s.append_inplace_gathered(AppendTarget::Path(&ObjectPathBuf::parse("d").unwrap()), &b)
        .unwrap();

    let v = added_values(r);
    let mut db = DatasetBuilder::new(&std::format!("added{r}"));
    db.with_data::<i32>(&v).with_shape(&[v.len() as u64]);
    s.stage_created_dataset(
        &ObjectPathBuf::parse(&std::format!("/added{r}")).unwrap(),
        db,
    )
    .unwrap();
    s.delete(&ObjectPathBuf::parse(&std::format!("doomed{r}")).unwrap())
        .unwrap();

    // Deletes and recreates `slot` in one commit so the path stays present in every prefix.
    s.delete(&ObjectPathBuf::parse("slot").unwrap()).unwrap();
    let v = slot_values(r + 1);
    let mut sb = DatasetBuilder::new("slot");
    sb.with_data::<i32>(&v).with_shape(&[v.len() as u64]);
    s.stage_created_dataset(&ObjectPathBuf::parse("/slot").unwrap(), sb)
        .unwrap();

    s.commit().unwrap();

    assert!(!s.has_staged_edits(), "the commit left edits staged");
}

/// Checks that every dataset reflects a consistent prefix of completed rounds.
///
/// Each round creates `added{r}`, deletes `doomed{r}`, and replaces `slot` in one staged commit,
/// while appending to `d` in place beforehand. In every valid prefix, `d` holds a contiguous
/// prefix of its values, each round's `added{r}` and `doomed{r}` match atomically in round order,
/// and `slot` holds the generation matching the committed round count.
fn commit_state_is_one_or_the_other(path: &Path) -> Verdict {
    let read = (|| -> Result<CommitState, Error> {
        let f = File::open(path)?;
        let d = f.dataset("d")?.read::<i32>()?;
        let mut added = Vec::new();
        let mut doomed = Vec::new();
        for r in 0..CHURN {
            added.push(read_optional(&f, &std::format!("added{r}"))?);
            doomed.push(read_optional(&f, &std::format!("doomed{r}"))?);
        }
        // Maps a missing `slot` path to an empty vector so the check below reports it as
        // `Verdict::Silent` with a path-missing reason.
        let slot = match f.dataset("slot") {
            Ok(ds) => ds.read::<i32>()?,
            Err(Error::Format(FormatError::PathNotFound { .. })) => Vec::new(),
            Err(e) => return Err(e),
        };
        Ok((d, added, doomed, slot))
    })();

    Verdict::of(read, |(d, added, doomed, slot)| {
        // Each round appends to `d` in place before committing staged edits, so the length of `d`
        // advances independently of the committed round count.
        let n = d.len() as i32;
        if !(COMMIT_BASE..=COMMIT_BASE + CHURN * COMMIT_STEP).contains(&n) {
            return Err(std::format!(
                "`d` has {n} elements, outside the {COMMIT_BASE}..={} this session can produce",
                COMMIT_BASE + CHURN * COMMIT_STEP
            ));
        }
        if let Some(i) = (0..d.len()).find(|&i| d[i] != i as i32) {
            return Err(std::format!("`d`[{i}] is {} rather than {i}", d[i]));
        }

        for r in 0..CHURN {
            if let Some(a) = &added[r as usize]
                && *a != added_values(r)
            {
                return Err(std::format!(
                    "`added{r}` is present with the wrong bytes (len {}, wanted {})",
                    a.len(),
                    added_values(r).len()
                ));
            }
            if let Some(x) = &doomed[r as usize]
                && *x != doomed_values(r)
            {
                return Err(std::format!(
                    "`doomed{r}` is still present but its bytes have changed"
                ));
            }
            // One superblock write commits the create and delete together.
            if added[r as usize].is_some() != doomed[r as usize].is_none() {
                return Err(std::format!(
                    "round {r} is half-committed: added{r} {}, doomed{r} {}",
                    if added[r as usize].is_some() {
                        "present"
                    } else {
                        "absent"
                    },
                    if doomed[r as usize].is_some() {
                        "present"
                    } else {
                        "absent"
                    }
                ));
            }
        }
        let committed: Vec<bool> = (0..CHURN).map(|r| added[r as usize].is_some()).collect();
        if let Some(r) = (1..CHURN as usize).find(|&r| committed[r] && !committed[r - 1]) {
            return Err(std::format!(
                "round {r} committed but round {} did not, though {r} came second",
                r - 1
            ));
        }

        if slot.is_empty() {
            return Err("`slot` is not in the file, though every commit that \
                        removes it puts its replacement back in the same commit"
                .to_owned());
        }
        let c = committed.iter().filter(|&&b| b).count() as i32;
        if slot != slot_values(c) {
            let found = (0..=CHURN).find(|&g| slot == slot_values(g));
            return Err(match found {
                Some(g) => {
                    std::format!("`slot` holds generation {g} while {c} round(s) have committed")
                }
                None => std::format!(
                    "`slot` holds {} elements, which is no generation this session writes \
                     ({c} round(s) have committed, so generation {c} was expected)",
                    slot.len()
                ),
            });
        }
        Ok(())
    })
}

/// Checks that the final file reflects all [`CHURN`] committed rounds.
///
/// # Errors
///
/// Returns `Err` if opening or reading `d`, `added{r}`, `doomed{r}`, or `slot` fails, or if any
/// dataset does not match its completed state.
fn every_round_committed(path: &Path) -> Result<(), String> {
    let f = File::open(path).map_err(|e| std::format!("the finished file does not open: {e:?}"))?;
    let d = f
        .dataset("d")
        .and_then(|d| d.read::<i32>())
        .map_err(|e| std::format!("the finished `d` does not read: {e:?}"))?;
    let want = COMMIT_BASE + CHURN * COMMIT_STEP;
    if d.iter().copied().ne(0..want) {
        return Err(std::format!("the finished `d` does not hold 0..{want}"));
    }
    for r in 0..CHURN {
        let added = read_optional(&f, &std::format!("added{r}"))
            .map_err(|error| std::format!("the finished `added{r}` does not read: {error:?}"))?;
        if added != Some(added_values(r)) {
            return Err(std::format!(
                "`added{r}` does not hold its committed values"
            ));
        }
        let doomed = read_optional(&f, &std::format!("doomed{r}"))
            .map_err(|error| std::format!("the finished `doomed{r}` does not read: {error:?}"))?;
        if doomed.is_some() {
            return Err(std::format!("`doomed{r}` was never deleted"));
        }
    }
    let slot = f
        .dataset("slot")
        .and_then(|d| d.read::<i32>())
        .map_err(|e| std::format!("the finished `slot` does not read: {e:?}"))?;
    if slot != slot_values(CHURN) {
        return Err(std::format!(
            "`slot` holds {} elements rather than generation {CHURN}'s {}",
            slot.len(),
            slot_values(CHURN).len()
        ));
    }
    Ok(())
}

/// Reads `path` as `i32` values, returning `Ok(None)` only when the path is absent.
///
/// # Errors
///
/// Returns an [`Error`] if opening or reading `path` fails for any reason other than
/// [`FormatError::PathNotFound`] for `path`.
fn read_optional(f: &File, path: &str) -> Result<Option<Vec<i32>>, Error> {
    match f.dataset(path) {
        Ok(ds) => ds.read::<i32>().map(Some),
        Err(Error::Format(FormatError::PathNotFound(missing))) if missing == path => Ok(None),
        Err(e) => Err(e),
    }
}

/// Builds the expected `i32` elements for `added{r}` with a round-dependent length.
fn added_values(r: i32) -> Vec<i32> {
    (0..2048 + r).map(|i| i * 7 + r).collect()
}

/// Builds the expected `i32` elements for `doomed{r}` with a round-dependent length.
fn doomed_values(r: i32) -> Vec<i32> {
    (0..1024 + r).map(|i| i * 3 + r).collect()
}

/// Builds the expected `i32` elements for `slot` at generation `g`.
fn slot_values(g: i32) -> Vec<i32> {
    (0..512 + 37 * g).map(|i| i * 11 + g).collect()
}

/// Values read from `d`, each round's optional `added{r}` and `doomed{r}`, and `slot`.
type CommitState = (
    Vec<i32>,
    Vec<Option<Vec<i32>>>,
    Vec<Option<Vec<i32>>>,
    Vec<i32>,
);

/// Number of churn rounds in one recorded commit session.
const CHURN: i32 = 6;

/// Initial element count for `d`, sized so the file spans multiple gather pages.
const COMMIT_BASE: i32 = 4096;

/// Elements appended to `d` in each churn round.
const COMMIT_STEP: i32 = 1024;
