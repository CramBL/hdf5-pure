use core::cell::RefCell;

use hdf5_pure_core::FormatError;
use hdf5_pure_core::MessageType;
use hdf5_pure_format::__private::OwnedBody;
use hdf5_pure_format::__private::SharedLocation;
use hdf5_pure_format::__private::SharedMessageRef;
use hdf5_pure_format::__private::SharedResolver;

/// Caches the most recently resolved shared datatype or dataspace message.
#[derive(Clone, Debug, Default)]
pub struct SharedMessageCache {
    slot: Option<CachedSharedMessage>,
}

impl SharedMessageCache {
    pub const fn new() -> Self {
        Self { slot: None }
    }

    pub fn resolver<'a, R: SharedResolver>(&'a mut self, inner: R) -> CachingResolver<'a, R> {
        CachingResolver {
            cache: RefCell::new(self),
            inner,
        }
    }

    fn lookup(&self, target: MessageType, location: SharedLocation) -> Option<OwnedBody> {
        self.slot
            .as_ref()
            .filter(|entry| entry.target == target && entry.location == location)
            .map(|entry| entry.body.clone())
    }

    fn store(&mut self, target: MessageType, location: SharedLocation, body: OwnedBody) {
        self.slot = Some(CachedSharedMessage {
            target,
            location,
            body,
        });
    }
}

/// Resolves shared messages through `R`, caching the latest datatype or dataspace body in
/// [`SharedMessageCache`].
#[derive(Debug)]
pub struct CachingResolver<'a, R> {
    cache: RefCell<&'a mut SharedMessageCache>,
    inner: R,
}

impl<R: SharedResolver> SharedResolver for CachingResolver<'_, R> {
    fn resolve(
        &self,
        reference: &SharedMessageRef,
        target: MessageType,
    ) -> Result<OwnedBody, FormatError> {
        if !is_cacheable(target) {
            return self.inner.resolve(reference, target);
        }
        if let Some(body) = self.cache.borrow().lookup(target, reference.location) {
            return Ok(body);
        }
        let resolved = self.inner.resolve(reference, target)?;
        self.cache
            .borrow_mut()
            .store(target, reference.location, resolved.clone());
        Ok(resolved)
    }
}

#[derive(Clone, Debug)]
struct CachedSharedMessage {
    target: MessageType,
    location: SharedLocation,
    body: OwnedBody,
}

fn is_cacheable(target: MessageType) -> bool {
    target == MessageType::DATATYPE || target == MessageType::DATASPACE
}
