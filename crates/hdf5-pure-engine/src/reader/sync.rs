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
#[cfg(not(feature = "std"))]
use core::cell::{Cell, RefCell};
#[cfg(feature = "std")]
use core::sync::atomic::AtomicBool;
#[cfg(all(feature = "std", target_has_atomic = "64"))]
use core::sync::atomic::AtomicU64;
#[cfg(feature = "std")]
use core::sync::atomic::Ordering;
#[cfg(feature = "std")]
use std::sync::{Mutex, PoisonError, RwLock};

/// Exclusive lock guarding a file's editing session.
///
/// Uses a mutex under `std`, recovering from poison, and a [`core::cell::RefCell`] without `std`.
pub(super) struct SessionLock<T> {
    #[cfg(feature = "std")]
    inner: Mutex<T>,
    #[cfg(not(feature = "std"))]
    inner: RefCell<T>,
}

impl<T> SessionLock<T> {
    #[cfg(any(feature = "fs", test))]
    pub(super) fn new(value: T) -> Self {
        Self {
            #[cfg(feature = "std")]
            inner: Mutex::new(value),
            #[cfg(not(feature = "std"))]
            inner: RefCell::new(value),
        }
    }

    pub(super) fn with<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        #[cfg(feature = "std")]
        {
            let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            f(&guard)
        }
        #[cfg(not(feature = "std"))]
        {
            let guard = self.inner.borrow();
            f(&guard)
        }
    }

    pub(super) fn with_mut<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        #[cfg(feature = "std")]
        {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            f(&mut guard)
        }
        #[cfg(not(feature = "std"))]
        {
            let mut guard = self.inner.borrow_mut();
            f(&mut guard)
        }
    }
}

/// Reader-writer lock guarding a handle's cached resolution state.
///
/// Uses a read-write lock under `std`, recovering from poison, and a [`core::cell::RefCell`]
/// without `std`.
pub(super) struct HandleLock<T> {
    #[cfg(feature = "std")]
    inner: RwLock<T>,
    #[cfg(not(feature = "std"))]
    inner: RefCell<T>,
}

impl<T> HandleLock<T> {
    pub(super) fn new(value: T) -> Self {
        Self {
            #[cfg(feature = "std")]
            inner: RwLock::new(value),
            #[cfg(not(feature = "std"))]
            inner: RefCell::new(value),
        }
    }

    pub(super) fn read_with<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        #[cfg(feature = "std")]
        {
            let guard = self.inner.read().unwrap_or_else(PoisonError::into_inner);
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
            let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
            f(&mut guard)
        }
        #[cfg(not(feature = "std"))]
        {
            let mut guard = self.inner.borrow_mut();
            f(&mut guard)
        }
    }
}

/// Monotonic flag recording whether an editing session has been closed.
///
/// Uses an atomic boolean with acquire-release ordering under `std` and a [`core::cell::Cell`]
/// without `std`.
pub(super) struct ClosedFlag {
    #[cfg(feature = "std")]
    inner: AtomicBool,
    #[cfg(not(feature = "std"))]
    inner: Cell<bool>,
}

impl ClosedFlag {
    pub(super) const fn new(closed: bool) -> Self {
        Self {
            #[cfg(feature = "std")]
            inner: AtomicBool::new(closed),
            #[cfg(not(feature = "std"))]
            inner: Cell::new(closed),
        }
    }

    pub(super) fn is_closed(&self) -> bool {
        #[cfg(feature = "std")]
        {
            self.inner.load(Ordering::Acquire)
        }
        #[cfg(not(feature = "std"))]
        {
            self.inner.get()
        }
    }

    pub(super) fn mark_closed(&self) {
        #[cfg(feature = "std")]
        self.inner.store(true, Ordering::Release);
        #[cfg(not(feature = "std"))]
        self.inner.set(true);
    }
}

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
