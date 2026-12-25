//! Observes the session acquisitions that reads and `with_engine_mut` make on the current thread.

use core::cell::RefCell;

/// Runs `operation` and counts its session acquisitions, calling `before` ahead of each.
pub(crate) fn observe_acquisitions<R>(
    before: impl FnMut(usize) + 'static,
    operation: impl FnOnce() -> R,
) -> (R, usize) {
    OBSERVER.set(Some(Observer {
        before: Box::new(before),
        acquisitions: 0,
    }));
    let result = operation();
    (result, OBSERVER.take().unwrap().acquisitions)
}

pub(super) fn notify_acquisition() {
    // The observer is absent while its callback runs, so the callback can use the session.
    let Some(mut observer) = OBSERVER.take() else {
        return;
    };
    (observer.before)(observer.acquisitions);
    observer.acquisitions += 1;
    OBSERVER.set(Some(observer));
}

struct Observer {
    before: Box<dyn FnMut(usize)>,
    acquisitions: usize,
}

thread_local! {
    static OBSERVER: RefCell<Option<Observer>> = const { RefCell::new(None) };
}
