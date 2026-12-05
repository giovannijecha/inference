use inference_core::Error;
use inference_wire::{http::HttpError, json};

pub(super) type Result<T> = std::result::Result<T, ApiError>;

#[derive(Debug)]
pub(super) struct ApiError {
    pub(super) status: u16,
    pub(super) code: &'static str,
    pub(super) message: String,
}

impl ApiError {
    pub(super) fn bad(message: impl Into<String>) -> Self {
        Self::new(400, "invalid_request", message)
    }

    pub(super) fn unsupported(message: impl Into<String>) -> Self {
        Self::new(400, "unsupported_request", message)
    }

    pub(super) fn new(status: u16, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }

    pub(super) fn object(&self) -> String {
        let kind = if self.status >= 500 {
            "server_error"
        } else {
            "invalid_request_error"
        };
        format!(
            "{{\"message\":{},\"type\":\"{kind}\",\"code\":\"{}\",\"param\":null}}",
            json::quote(&self.message),
            self.code
        )
    }

    pub(super) fn json(&self) -> String {
        format!("{{\"error\":{}}}", self.object())
    }
}

impl From<Error> for ApiError {
    fn from(error: Error) -> Self {
        match error {
            Error::Invalid(message) => Self::bad(message),
            Error::Unsupported(message) => Self::unsupported(message),
            Error::Device(message) => Self::new(500, "native_device_error", message),
            Error::Io(_) => Self::new(
                500,
                "generation_failed",
                "native generation or output failed",
            ),
        }
    }
}

impl From<HttpError> for ApiError {
    fn from(error: HttpError) -> Self {
        Self::new(error.status, "http_request_error", error.message)
    }
}
