/// Global safety ceiling for untrusted metadata; each checkpoint enforces its own native limit.
pub(crate) const MAX_CONTEXT_TOKENS: usize = 1_048_576;
