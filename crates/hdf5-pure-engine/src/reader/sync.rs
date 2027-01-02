//! Synchronization primitives for reader and editing handles across `std` and `no_std` builds.
//!
//! Under `std`, handles share state with [`alloc::sync::Arc`], locks, and atomics, falling back to
//! a mutex for [`RevisionCounter`] on targets without 64-bit atomics. Without `std`, the same
//! wrappers use [`alloc::rc::Rc`], [`core::cell::RefCell`], and [`core::cell::Cell`].

/// Reference-counted pointer shared by [`File`](super::File) and its child handles.
#[cfg(not(feature = "std"))]
pub(super) use alloc::rc::Rc as Shared;
/// Reference-counted pointer shared by [`File`](super::File) and its child handles.
#[cfg(feature = "std")]
pub(super) use alloc::sync::Arc as Shared;
#[cfg(feature = "std")]
use alloc::vec::Vec;
#[cfg(not(feature = "std"))]
pub(super) use core::cell::OnceCell as WriteOnce;
use core::cell::RefCell;
#[cfg(not(feature = "std"))]
use core::cell::{Cell, Ref, RefMut};
use core::mem;
#[cfg(feature = "std")]
use core::ptr;
#[cfg(feature = "std")]
use core::sync::atomic::AtomicBool;
#[cfg(feature = "std")]
use core::sync::atomic::AtomicU8;
#[cfg(all(feature = "std", target_has_atomic = "64"))]
use core::sync::atomic::AtomicU64;
#[cfg(feature = "std")]
use core::sync::atomic::Ordering;
#[cfg(feature = "std")]
pub(super) use std::sync::OnceLock as WriteOnce;
#[cfg(feature = "std")]
use std::sync::{
    Condvar, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard,
    TryLockError,
};

/// Reader-writer lock guarding a file's backing store.
///
/// Uses a read-write lock under `std`, recovering from poison, and a [`core::cell::RefCell`]
/// without `std`. Under `std`, a write that waits for running reads holds back new ones, and the
/// reads that wait for a write run before the next write, and [`read_with`](Self::read_with) and
/// [`write_with`](Self::write_with) panic if the calling thread already holds the same lock.
pub(super) struct ReadWriteLock<T> {
    #[cfg(feature = "std")]
    inner: RwLock<T>,
    #[cfg(not(feature = "std"))]
    inner: RefCell<T>,
    #[cfg(feature = "std")]
    admission: Admission,
}

impl<T> ReadWriteLock<T> {
    pub(super) fn new(value: T) -> Self {
        Self {
            #[cfg(feature = "std")]
            inner: RwLock::new(value),
            #[cfg(not(feature = "std"))]
            inner: RefCell::new(value),
            #[cfg(feature = "std")]
            admission: Admission::default(),
        }
    }

    pub(super) fn read_with<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        #[cfg(feature = "std")]
        {
            let _held = HeldLock::enter(self);
            let guard = self.try_read().unwrap_or_else(|| {
                let _admitted = self.admission.admit_read();
                self.inner.read().unwrap_or_else(PoisonError::into_inner)
            });
            f(&guard)
        }
        #[cfg(not(feature = "std"))]
        {
            let guard = self.inner.borrow();
            f(&guard)
        }
    }

    pub(super) fn write_with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        #[cfg(feature = "std")]
        {
            let _held = HeldLock::enter(self);
            let _admitted = self.admission.admit_write();
            let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
            f(&mut guard)
        }
        #[cfg(not(feature = "std"))]
        {
            let mut guard = self.inner.borrow_mut();
            f(&mut guard)
        }
    }

    pub(super) fn get_mut(&mut self) -> &mut T {
        #[cfg(feature = "std")]
        {
            self.inner.get_mut().unwrap_or_else(PoisonError::into_inner)
        }
        #[cfg(not(feature = "std"))]
        {
            self.inner.get_mut()
        }
    }

    /// Returns a read guard if no write is admitted and `inner` can be locked at once.
    #[cfg(feature = "std")]
    fn try_read(&self) -> Option<RwLockReadGuard<'_, T>> {
        if self.admission.write_admitted.load(Ordering::Relaxed) {
            return None;
        }
        match self.inner.try_read() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(error)) => Some(error.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }
}

/// Thread-local guard that records an active [`ReadWriteLock`] acquisition for the duration of a
/// call.
#[cfg(feature = "std")]
struct HeldLock {
    key: Option<*const ()>,
}

#[cfg(feature = "std")]
impl HeldLock {
    fn enter<T>(lock: &ReadWriteLock<T>) -> Self {
        let key = ptr::from_ref(lock).cast::<()>();
        let recorded = HELD_LOCKS
            .try_with(|held| {
                let mut held = held.borrow_mut();
                assert!(!held.contains(key), "{REENTRANT_LOCK_PANIC}");
                held.push(key);
            })
            .is_ok();
        Self {
            key: recorded.then_some(key),
        }
    }
}

#[cfg(feature = "std")]
impl Drop for HeldLock {
    fn drop(&mut self) {
        if let Some(key) = self.key {
            HELD_LOCKS
                .try_with(|held| {
                    held.borrow_mut().remove(key);
                })
                .ok();
        }
    }
}

/// Per-thread list of [`ReadWriteLock`] pointers currently held by the calling thread.
#[cfg(feature = "std")]
struct HeldLocks {
    inline: [*const (); INLINE_HELD_LOCKS],
    inline_len: usize,
    overflow: Vec<*const ()>,
}

#[cfg(feature = "std")]
impl HeldLocks {
    const fn new() -> Self {
        Self {
            inline: [ptr::null(); INLINE_HELD_LOCKS],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    fn contains(&self, key: *const ()) -> bool {
        self.inline
            .get(..self.inline_len)
            .is_some_and(|entries| entries.contains(&key))
            || self.overflow.contains(&key)
    }

    fn push(&mut self, key: *const ()) {
        if let Some(slot) = self.inline.get_mut(self.inline_len) {
            *slot = key;
            self.inline_len += 1;
        } else {
            self.overflow.push(key);
        }
    }

    fn remove(&mut self, key: *const ()) {
        if let Some(index) = self.overflow.iter().rposition(|&entry| entry == key) {
            self.overflow.swap_remove(index);
            return;
        }
        if let Some(index) = self
            .inline
            .get(..self.inline_len)
            .and_then(|entries| entries.iter().rposition(|&entry| entry == key))
        {
            self.inline_len -= 1;
            if let Some(last) = self.inline.get(self.inline_len).copied()
                && let Some(slot) = self.inline.get_mut(index)
            {
                *slot = last;
            }
        }
    }
}

#[cfg(feature = "std")]
const INLINE_HELD_LOCKS: usize = 8;

#[cfg(feature = "std")]
const REENTRANT_LOCK_PANIC: &str = "re-entrant acquisition of the same ReadWriteLock on one \
    thread: a File handle cannot be re-entered from inside a visitor or Source callback";

#[cfg(feature = "std")]
std::thread_local! {
    static HELD_LOCKS: RefCell<HeldLocks> = const { RefCell::new(HeldLocks::new()) };
}

/// Makes the reads and writes that wait for a [`ReadWriteLock`] take turns.
// `RwLock` lets a thread that locks it in a loop pass the threads that wait for it.
#[cfg(feature = "std")]
#[derive(Default)]
struct Admission {
    // Changes only while `state` is locked.
    write_admitted: AtomicBool,
    state: Mutex<AdmissionState>,
    reads_admitted: Condvar,
    write_possible: Condvar,
}

#[cfg(feature = "std")]
impl Admission {
    /// Waits until no write is admitted, and holds back writes until the result is dropped.
    fn admit_read(&self) -> AdmittedRead<'_> {
        let mut state = self.state();
        if self.write_admitted.load(Ordering::Relaxed) {
            state.waiting_reads += 1;
            // The write that ends admits this read, which holds back the next write.
            while self.write_admitted.load(Ordering::Relaxed) {
                state = self
                    .reads_admitted
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        } else {
            state.admitted_reads += 1;
        }
        AdmittedRead(self)
    }

    /// Waits until no read or write is admitted, and holds back both until the result is dropped.
    fn admit_write(&self) -> AdmittedWrite<'_> {
        let mut state = self.state();
        while self.write_admitted.load(Ordering::Relaxed) || state.admitted_reads > 0 {
            state.waiting_writes += 1;
            state = self
                .write_possible
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
            state.waiting_writes -= 1;
        }
        self.write_admitted.store(true, Ordering::Relaxed);
        AdmittedWrite(self)
    }

    /// Wakes one waiting write if no read is admitted.
    fn notify_write(&self, state: &AdmissionState) {
        if state.admitted_reads == 0 && state.waiting_writes > 0 {
            self.write_possible.notify_one();
        }
    }

    /// Locks `state`, recovering from poison.
    fn state(&self) -> MutexGuard<'_, AdmissionState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(feature = "std")]
#[derive(Default)]
struct AdmissionState {
    waiting_reads: usize,
    // Reads that may lock the value and have not done so yet.
    admitted_reads: usize,
    waiting_writes: usize,
}

/// Holds back writes until dropped.
#[cfg(feature = "std")]
struct AdmittedRead<'a>(&'a Admission);

#[cfg(feature = "std")]
impl Drop for AdmittedRead<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state();
        state.admitted_reads -= 1;
        self.0.notify_write(&state);
    }
}

/// Holds back reads and writes until dropped, and then admits the reads that wait.
#[cfg(feature = "std")]
struct AdmittedWrite<'a>(&'a Admission);

#[cfg(feature = "std")]
impl Drop for AdmittedWrite<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state();
        self.0.write_admitted.store(false, Ordering::Relaxed);
        state.admitted_reads += mem::take(&mut state.waiting_reads);
        if state.admitted_reads > 0 {
            self.0.reads_admitted.notify_all();
        }
        self.0.notify_write(&state);
    }
}

/// Value-only leaf lock for a handle's revision-tagged cached state.
pub(super) struct CachedState<T> {
    #[cfg(feature = "std")]
    inner: RwLock<Option<CachedEntry<T>>>,
    #[cfg(not(feature = "std"))]
    inner: RefCell<Option<CachedEntry<T>>>,
}

impl<T> CachedState<T> {
    pub(super) const fn empty() -> Self {
        Self::from_entry(None)
    }

    pub(super) const fn new(revision: u64, value: T) -> Self {
        Self::from_entry(Some(CachedEntry { revision, value }))
    }

    pub(super) fn is_some(&self) -> bool {
        self.read_guard().is_some()
    }

    pub(super) fn load(&self) -> Option<T>
    where
        T: Clone,
    {
        self.read_guard().as_ref().map(|entry| entry.value.clone())
    }

    pub(super) fn load_at(&self, revision: u64) -> Option<T>
    where
        T: Clone,
    {
        self.read_with_at(revision, Clone::clone)
    }

    pub(super) fn read_with_at<R>(&self, revision: u64, f: impl FnOnce(&T) -> R) -> Option<R> {
        let guard = self.read_guard();
        guard
            .as_ref()
            .filter(|entry| entry.revision == revision)
            .map(|entry| f(&entry.value))
    }

    pub(super) fn store_if_current_or_newer(&self, revision: u64, value: T) {
        let mut entry = Some(CachedEntry { revision, value });
        {
            let mut guard = self.write_guard();
            if guard
                .as_ref()
                .is_none_or(|current| revision >= current.revision)
            {
                mem::swap(&mut *guard, &mut entry);
            }
        }
        drop(entry);
    }

    #[cfg(test)]
    pub(super) fn take(&self) -> Option<T> {
        let entry = self.write_guard().take();
        entry.map(|entry| entry.value)
    }

    const fn from_entry(entry: Option<CachedEntry<T>>) -> Self {
        Self {
            #[cfg(feature = "std")]
            inner: RwLock::new(entry),
            #[cfg(not(feature = "std"))]
            inner: RefCell::new(entry),
        }
    }

    #[cfg(feature = "std")]
    fn read_guard(&self) -> RwLockReadGuard<'_, Option<CachedEntry<T>>> {
        self.inner.read().unwrap_or_else(PoisonError::into_inner)
    }

    #[cfg(not(feature = "std"))]
    fn read_guard(&self) -> Ref<'_, Option<CachedEntry<T>>> {
        self.inner.borrow()
    }

    #[cfg(feature = "std")]
    fn write_guard(&self) -> RwLockWriteGuard<'_, Option<CachedEntry<T>>> {
        self.inner.write().unwrap_or_else(PoisonError::into_inner)
    }

    #[cfg(not(feature = "std"))]
    fn write_guard(&self) -> RefMut<'_, Option<CachedEntry<T>>> {
        self.inner.borrow_mut()
    }
}

impl<T: Clone> Clone for CachedState<T> {
    fn clone(&self) -> Self {
        let entry = self.read_guard().clone();
        Self::from_entry(entry)
    }
}

#[derive(Clone)]
struct CachedEntry<T> {
    revision: u64,
    value: T,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CloseStatus {
    Open,
    StronglyClosed,
    WeaklyClosed,
}

pub(super) struct CloseState {
    #[cfg(feature = "std")]
    inner: AtomicU8,
    #[cfg(not(feature = "std"))]
    inner: Cell<u8>,
}

impl CloseState {
    pub(super) const fn new() -> Self {
        Self {
            #[cfg(feature = "std")]
            inner: AtomicU8::new(CLOSE_STATUS_OPEN),
            #[cfg(not(feature = "std"))]
            inner: Cell::new(CLOSE_STATUS_OPEN),
        }
    }

    pub(super) fn status(&self) -> CloseStatus {
        #[cfg(feature = "std")]
        let raw = self.inner.load(Ordering::Acquire);
        #[cfg(not(feature = "std"))]
        let raw = self.inner.get();
        match raw {
            CLOSE_STATUS_OPEN => CloseStatus::Open,
            CLOSE_STATUS_WEAK => CloseStatus::WeaklyClosed,
            _ => {
                debug_assert_eq!(raw, CLOSE_STATUS_STRONG);
                CloseStatus::StronglyClosed
            }
        }
    }

    pub(super) fn is_write_closed(&self) -> bool {
        self.status() != CloseStatus::Open
    }

    pub(super) fn is_read_closed(&self) -> bool {
        self.status() == CloseStatus::StronglyClosed
    }

    pub(super) fn mark_weakly_closed(&self) {
        debug_assert_eq!(self.status(), CloseStatus::Open);
        self.store(CLOSE_STATUS_WEAK);
    }

    pub(super) fn mark_strongly_closed(&self) {
        debug_assert_ne!(self.status(), CloseStatus::StronglyClosed);
        self.store(CLOSE_STATUS_STRONG);
    }

    fn store(&self, value: u8) {
        #[cfg(feature = "std")]
        self.inner.store(value, Ordering::Release);
        #[cfg(not(feature = "std"))]
        self.inner.set(value);
    }
}

const CLOSE_STATUS_OPEN: u8 = 0;
const CLOSE_STATUS_WEAK: u8 = 1;
const CLOSE_STATUS_STRONG: u8 = 2;

/// Wrapping 64-bit revision counter for invalidating cached handle state.
///
/// Uses a 64-bit atomic with acquire-release ordering under `std` when supported, a mutex under
/// `std` on targets without 64-bit atomics, and a [`core::cell::Cell`] without `std`.
pub(super) struct RevisionCounter {
    #[cfg(all(feature = "std", target_has_atomic = "64"))]
    inner: AtomicU64,
    #[cfg(all(feature = "std", not(target_has_atomic = "64")))]
    inner: Mutex<RevisionValue>,
    #[cfg(not(feature = "std"))]
    inner: Cell<u64>,
}

impl RevisionCounter {
    pub(super) const fn new(initial: u64) -> Self {
        Self {
            #[cfg(all(feature = "std", target_has_atomic = "64"))]
            inner: AtomicU64::new(initial),
            #[cfg(all(feature = "std", not(target_has_atomic = "64")))]
            inner: Mutex::new(RevisionValue(initial)),
            #[cfg(not(feature = "std"))]
            inner: Cell::new(initial),
        }
    }

    pub(super) fn load(&self) -> u64 {
        #[cfg(all(feature = "std", target_has_atomic = "64"))]
        {
            self.inner.load(Ordering::Acquire)
        }
        #[cfg(all(feature = "std", not(target_has_atomic = "64")))]
        {
            self.inner.lock().unwrap_or_else(PoisonError::into_inner).0
        }
        #[cfg(not(feature = "std"))]
        {
            self.inner.get()
        }
    }

    pub(super) fn increment(&self) {
        #[cfg(all(feature = "std", target_has_atomic = "64"))]
        {
            self.inner.fetch_add(1, Ordering::Release);
        }
        #[cfg(all(feature = "std", not(target_has_atomic = "64")))]
        {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            guard.0 = guard.0.wrapping_add(1);
        }
        #[cfg(not(feature = "std"))]
        {
            self.inner.set(self.inner.get().wrapping_add(1));
        }
    }

    #[cfg(feature = "fs")]
    pub(super) fn increment_mut(&mut self) {
        #[cfg(target_has_atomic = "64")]
        {
            let value = self.inner.get_mut();
            *value = value.wrapping_add(1);
        }
        #[cfg(not(target_has_atomic = "64"))]
        {
            let value = self.inner.get_mut().unwrap_or_else(PoisonError::into_inner);
            value.0 = value.0.wrapping_add(1);
        }
    }
}

#[cfg(all(feature = "std", not(target_has_atomic = "64")))]
struct RevisionValue(u64);

#[cfg(test)]
mod tests {
    #[cfg(feature = "std")]
    use alloc::string::String;
    #[cfg(feature = "std")]
    use core::panic::AssertUnwindSafe;
    #[cfg(feature = "std")]
    use std::panic;
    #[cfg(feature = "std")]
    use std::thread;

    #[cfg(feature = "std")]
    use rstest::rstest;

    use super::*;

    #[test]
    fn empty_cached_state_reports_absent_and_stores_initial_value() {
        let state = CachedState::<i32>::empty();
        assert!(!state.is_some());
        assert_eq!(state.load(), None);
        assert_eq!(state.load_at(0), None);

        state.store_if_current_or_newer(2, 20);
        assert!(state.is_some());
        assert_eq!(state.load(), Some(20));
        assert_eq!(state.load_at(2), Some(20));
        assert_eq!(state.load_at(1), None);
    }

    #[test]
    fn cached_state_updates_for_same_or_newer_revision_and_keeps_value_for_older_revision() {
        let state = CachedState::new(3, 30);
        assert!(state.is_some());
        assert_eq!(state.load(), Some(30));
        assert_eq!(state.load_at(3), Some(30));
        assert_eq!(state.load_at(4), None);

        state.store_if_current_or_newer(2, 20);
        assert_eq!(state.load(), Some(30));
        assert_eq!(state.load_at(3), Some(30));
        assert_eq!(state.load_at(2), None);

        state.store_if_current_or_newer(3, 31);
        assert_eq!(state.load(), Some(31));
        assert_eq!(state.load_at(3), Some(31));

        state.store_if_current_or_newer(5, 50);
        assert_eq!(state.load(), Some(50));
        assert_eq!(state.load_at(5), Some(50));
        assert_eq!(state.load_at(3), None);
    }

    #[test]
    fn cached_state_read_with_at_borrows_non_clone_value_at_matching_revision() {
        struct NonClone(u32);

        let state = CachedState::<NonClone>::empty();
        assert_eq!(state.read_with_at(0, |value| value.0), None);

        state.store_if_current_or_newer(7, NonClone(42));
        assert_eq!(state.read_with_at(6, |value| value.0), None);
        assert_eq!(state.read_with_at(7, |value| value.0), Some(42));
        assert_eq!(state.read_with_at(8, |value| value.0), None);
    }

    #[test]
    fn cached_state_clone_copies_entry_independently_and_take_clears_slot() {
        let state = CachedState::new(4, 40);
        let cloned = state.clone();
        assert!(cloned.is_some());
        assert_eq!(cloned.load_at(4), Some(40));

        assert_eq!(state.take(), Some(40));
        assert!(!state.is_some());
        assert_eq!(state.load(), None);
        assert_eq!(state.take(), None);
        assert!(cloned.is_some());
        assert_eq!(cloned.load_at(4), Some(40));

        let empty_clone = state.clone();
        assert!(!empty_clone.is_some());
        assert_eq!(empty_clone.load(), None);
    }

    #[cfg(feature = "std")]
    #[test]
    fn poisoned_cached_state_recovers_for_reads_presence_clone_updates_and_take() {
        let state = CachedState::new(2, 20);
        let payload = panic::catch_unwind(AssertUnwindSafe(|| {
            let _guard = state.inner.write().unwrap();
            panic!("poison cached state");
        }))
        .unwrap_err();
        assert_eq!(
            payload.downcast_ref::<&str>().copied(),
            Some("poison cached state")
        );
        assert!(state.inner.is_poisoned());

        assert!(state.is_some());
        assert_eq!(state.load(), Some(20));
        assert_eq!(state.load_at(2), Some(20));
        assert_eq!(state.load_at(1), None);
        assert_eq!(state.read_with_at(2, |value| *value * 2), Some(40));
        assert_eq!(state.read_with_at(1, |value| *value * 2), None);
        assert_eq!(state.clone().load_at(2), Some(20));

        state.store_if_current_or_newer(1, 10);
        assert_eq!(state.load_at(2), Some(20));

        state.store_if_current_or_newer(3, 30);
        assert_eq!(state.load_at(3), Some(30));

        assert_eq!(state.take(), Some(30));
        assert!(!state.is_some());
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::read_in_read(LockAccess::Read, LockAccess::Read)]
    #[case::write_in_read(LockAccess::Read, LockAccess::Write)]
    #[case::read_in_write(LockAccess::Write, LockAccess::Read)]
    #[case::write_in_write(LockAccess::Write, LockAccess::Write)]
    fn nested_acquisition_of_the_same_lock_on_one_thread_panics(
        #[case] outer: LockAccess,
        #[case] inner: LockAccess,
    ) {
        let lock = ReadWriteLock::new(0);
        let payload = panic::catch_unwind(AssertUnwindSafe(|| {
            acquire_lock(&lock, outer, || acquire_lock(&lock, inner, || {}));
        }))
        .unwrap_err();
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied());
        assert_eq!(message, Some(REENTRANT_LOCK_PANIC));
        assert_eq!(lock.read_with(|value| *value), 0);
        lock.write_with(|value| *value = 1);
        assert_eq!(lock.read_with(|value| *value), 1);
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::read_in_read(LockAccess::Read, LockAccess::Read)]
    #[case::write_in_read(LockAccess::Read, LockAccess::Write)]
    #[case::read_in_write(LockAccess::Write, LockAccess::Read)]
    #[case::write_in_write(LockAccess::Write, LockAccess::Write)]
    fn nested_acquisition_of_two_distinct_locks_on_one_thread_succeeds(
        #[case] outer: LockAccess,
        #[case] inner: LockAccess,
    ) {
        let first = ReadWriteLock::new(1);
        let second = ReadWriteLock::new(2);
        let mut ran = false;
        acquire_lock(&first, outer, || {
            acquire_lock(&second, inner, || {
                ran = true;
            });
        });
        assert!(ran);
    }

    #[cfg(feature = "std")]
    #[test]
    fn nested_acquisition_past_inline_capacity_tracks_every_held_lock() {
        let locks: Vec<ReadWriteLock<i32>> = (0..INLINE_HELD_LOCKS + 2)
            .map(|index| ReadWriteLock::new(i32::try_from(index).unwrap()))
            .collect();
        nest_reads(&locks, &locks[0], &locks[INLINE_HELD_LOCKS + 1]);
        assert_eq!(locks[0].read_with(|value| *value), 0);
        assert_eq!(locks[INLINE_HELD_LOCKS + 1].read_with(|value| *value), 9);
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::read(LockAccess::Read)]
    #[case::write(LockAccess::Write)]
    fn lock_can_be_reacquired_on_one_thread_after_closure_panic(#[case] access: LockAccess) {
        let lock = ReadWriteLock::new(0);
        let payload = panic::catch_unwind(AssertUnwindSafe(|| {
            acquire_lock(&lock, access, || panic!("closure panicked"));
        }))
        .unwrap_err();
        assert_eq!(
            payload.downcast_ref::<&str>().copied(),
            Some("closure panicked")
        );
        assert_eq!(lock.read_with(|value| *value), 0);
        lock.write_with(|value| *value = 7);
        assert_eq!(lock.read_with(|value| *value), 7);
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_read_that_starts_while_a_write_waits_returns_the_written_value() {
        let lock = ReadWriteLock::new(0);
        thread::scope(|scope| {
            lock.read_with(|_| {
                scope.spawn(|| lock.write_with(|value| *value = 1));
                while !lock.admission.write_admitted.load(Ordering::Relaxed) {
                    thread::yield_now();
                }
            });
            assert_eq!(lock.read_with(|value| *value), 1);
        });
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_read_that_waits_during_a_write_runs_before_the_next_write() {
        let lock = ReadWriteLock::new(0);
        thread::scope(|scope| {
            let read = lock.write_with(|value| {
                let read = scope.spawn(|| lock.read_with(|value| *value));
                while lock.admission.state().waiting_reads == 0 {
                    thread::yield_now();
                }
                *value = 1;
                read
            });
            lock.write_with(|value| *value = 2);
            assert_eq!(read.join().unwrap(), 1);
        });
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_write_that_panics_admits_the_reads_and_writes_that_wait() {
        let lock = ReadWriteLock::new(0);
        thread::scope(|scope| {
            let panicked = scope.spawn(|| {
                lock.write_with(|_| {
                    scope.spawn(|| lock.read_with(|_| ()));
                    scope.spawn(|| lock.write_with(|value| *value = 1));
                    loop {
                        let state = lock.admission.state();
                        if state.waiting_reads == 1 && state.waiting_writes == 1 {
                            break;
                        }
                        drop(state);
                        thread::yield_now();
                    }
                    panic!("the write panics");
                })
            });
            assert_eq!(
                panicked.join().unwrap_err().downcast_ref(),
                Some(&"the write panics")
            );
        });
        assert_eq!(lock.read_with(|value| *value), 1);
    }

    #[cfg(feature = "std")]
    #[derive(Clone, Copy)]
    enum LockAccess {
        Read,
        Write,
    }

    #[cfg(feature = "std")]
    fn acquire_lock(lock: &ReadWriteLock<i32>, access: LockAccess, body: impl FnOnce()) {
        match access {
            LockAccess::Read => lock.read_with(|_| body()),
            LockAccess::Write => lock.write_with(|_| body()),
        }
    }

    #[cfg(feature = "std")]
    fn nest_reads(
        locks: &[ReadWriteLock<i32>],
        first: &ReadWriteLock<i32>,
        last: &ReadWriteLock<i32>,
    ) {
        match locks.split_first() {
            Some((head, tail)) => head.read_with(|_| nest_reads(tail, first, last)),
            None => {
                for repeated in [first, last] {
                    let payload = panic::catch_unwind(AssertUnwindSafe(|| {
                        repeated.read_with(|_| {});
                    }))
                    .unwrap_err();
                    assert_eq!(
                        payload
                            .downcast_ref::<String>()
                            .map(String::as_str)
                            .or_else(|| payload.downcast_ref::<&str>().copied()),
                        Some(REENTRANT_LOCK_PANIC)
                    );
                }
            }
        }
    }
}
