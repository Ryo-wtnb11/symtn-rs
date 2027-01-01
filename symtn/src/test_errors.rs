use crate::typed::{Error, OperationError, PayloadRepresentation};

pub(crate) trait ErrorKind {
    fn is_invalid_argument(&self, reason: &str) -> bool;
    fn is_internal(&self, reason: &str) -> bool;
    fn is_destination_shared(&self) -> bool;
    fn is_unsupported_destination(&self, representation: PayloadRepresentation) -> bool;
    /// `Error::Operation` whose payload `accept` takes.
    fn fails_in_operation(&self, accept: impl Fn(&OperationError) -> bool) -> bool;
}

impl<T> ErrorKind for Result<T, Error> {
    fn is_invalid_argument(&self, reason: &str) -> bool {
        matches!(self, Err(Error::InvalidArgument(text)) if text.contains(reason))
    }

    fn is_internal(&self, reason: &str) -> bool {
        matches!(self, Err(Error::Internal(what)) if what.contains(reason))
    }

    fn is_destination_shared(&self) -> bool {
        matches!(self, Err(Error::DestinationShared))
    }

    fn is_unsupported_destination(&self, representation: PayloadRepresentation) -> bool {
        matches!(self, Err(Error::UnsupportedDestination { representation: found }) if *found == representation)
    }

    fn fails_in_operation(&self, accept: impl Fn(&OperationError) -> bool) -> bool {
        matches!(self, Err(Error::Operation(operation)) if accept(operation))
    }
}

/// The typed cause of an `Error::CheckedGenericPlan`, with the provider
/// error type inferred from the pattern it is matched against.
pub(crate) fn plan_cause<E: std::error::Error + 'static>(
    error: &Error,
) -> Option<&crate::error::CheckedGenericPlanError<E>> {
    let Error::CheckedGenericPlan(cause) = error else {
        return None;
    };
    cause.downcast_ref()
}
