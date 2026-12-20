use crate::transport::http::HttpError;
use inference_engine::Error;
use inference_engine::json;

pub(crate) type Result<T> = std::result::Result<T, ApiError>;

#[derive(Debug)]
pub struct ApiError {
    pub(crate) status: u16,
    pub(crate) code: &'static str,
    pub(crate) message: String,
}

impl ApiError {
    pub(crate) fn bad(message: impl Into<String>) -> Self {
        Self::new(400, "invalid_request", message)
    }

    pub(crate) fn unsupported(message: impl Into<String>) -> Self {
        Self::new(400, "unsupported_request", message)
    }

    pub(crate) fn new(status: u16, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }

    pub(crate) fn object(&self) -> String {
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

    pub fn json(&self) -> String {
        format!("{{\"error\":{}}}", self.object())
    }

    /// Anthropic Messages error envelope for route and stream failures.
    pub(crate) fn messages_json(&self) -> String {
        let kind = match self.status {
            401 => "authentication_error",
            403 => "permission_error",
            404 => "not_found_error",
            413 => "request_too_large",
            429 => "rate_limit_error",
            529 => "overloaded_error",
            500..=599 => "api_error",
            _ => "invalid_request_error",
        };
        format!(
            r#"{{"type":"error","error":{{"type":"{kind}","message":{}}}}}"#,
            json::quote(&self.message),
        )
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
