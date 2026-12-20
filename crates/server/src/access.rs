//! Authorization is checked before looking up model IDs or touching the registry.
use super::{ApiError, Server, error::Result, transport::http::Request};
use std::{
    io,
    net::{IpAddr, Ipv4Addr},
};

pub struct Access {
    pub admin_token: String,
    pub inference_token: Option<String>,
    pub allow_lan: bool,
    pub allow_remote_admin: bool,
}

fn matches_token(actual: &str, expected: &str) -> bool {
    if actual.len() != 64 || expected.len() != 64 {
        return false;
    }
    let mut diff = 0u8;
    for (a, b) in actual.bytes().zip(expected.bytes()) {
        diff |= std::hint::black_box(a ^ b);
    }
    diff == 0
}

impl Access {
    pub(crate) fn validate(&self) -> Result<()> {
        let valid = |s: &str| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit());
        if !valid(&self.admin_token)
            || self
                .inference_token
                .as_deref()
                .is_some_and(|t| !valid(t) || matches_token(t, &self.admin_token))
            || (self.allow_lan && self.inference_token.is_none())
            || (self.allow_remote_admin && !self.allow_lan)
        {
            return Err(ApiError::bad("invalid credential or LAN configuration"));
        }
        Ok(())
    }
}

impl Server {
    /// Explicit credentials for a library-owned registry without a settings store.
    pub fn with_access(mut self, access: Access) -> Result<Self> {
        access.validate()?;
        self.access = Some(access);
        Ok(self)
    }

    pub(crate) fn check_bind(&self, ip: IpAddr) -> io::Result<()> {
        if ip == Ipv4Addr::LOCALHOST
            || (self.access.as_ref().is_some_and(|a| a.allow_lan)
                && matches!(ip,IpAddr::V4(v) if v.is_private()))
        {
            return Ok(());
        }
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "use loopback or enable an authenticated private IPv4 listener",
        ))
    }

    pub(crate) fn authorize(&self, request: &mut Request) -> Result<()> {
        let admin = request.path.starts_with("/admin/")
            || matches!(
                request.path.as_str(),
                "/health?detail=1" | "/metrics" | "/v1/models/load" | "/v1/models/unload"
            );
        let unauthorized = || ApiError::new(401, "unauthorized", "valid authentication required");
        let credential = request.credential.take();
        if !admin && !request.remote && credential.is_none() {
            return Ok(());
        }
        let access = self.access.as_ref().ok_or_else(unauthorized)?;
        let expected = if admin {
            if request.remote && !access.allow_remote_admin {
                return Err(ApiError::new(
                    403,
                    "remote_admin_disabled",
                    "remote administration is disabled",
                ));
            }
            &access.admin_token
        } else {
            access.inference_token.as_ref().ok_or_else(unauthorized)?
        };
        let credential = credential.ok_or_else(unauthorized)?;
        if !matches_token(&credential, expected) {
            return Err(unauthorized());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn credentials_must_be_distinct_and_complete() {
        let mut a = Access {
            admin_token: "a".repeat(64),
            inference_token: None,
            allow_lan: true,
            allow_remote_admin: false,
        };
        assert!(a.validate().is_err());
        a.inference_token = Some(a.admin_token.clone());
        assert!(a.validate().is_err());
        a.inference_token = Some("b".repeat(64));
        assert!(a.validate().is_ok());
        assert!(!matches_token(&"a".repeat(63), &a.admin_token));
        assert!(!matches_token(&("a".repeat(63) + "b"), &a.admin_token));
    }

    #[test]
    fn loopback_and_lan_have_separate_roles() {
        let registry = crate::ModelRegistry::new(Default::default(), |_| unreachable!());
        let access = Access {
            admin_token: "a".repeat(64),
            inference_token: Some("b".repeat(64)),
            allow_lan: true,
            allow_remote_admin: false,
        };
        let mut server = Server::initialize(registry, Default::default())
            .unwrap()
            .with_access(access)
            .unwrap();
        assert!(server.check_bind("0.0.0.0".parse().unwrap()).is_err());
        assert!(server.check_bind("192.168.10.3".parse().unwrap()).is_ok());
        let request = |path: &str, remote, token: Option<&str>| Request {
            method: "GET".into(),
            path: path.into(),
            body: String::new(),
            keep_alive: false,
            remote,
            credential: token.map(|s| s.repeat(64)),
            unsupported_version: false,
        };
        assert!(
            server
                .authorize(&mut request("/health", false, None))
                .is_ok()
        );
        for path in [
            "/metrics",
            "/admin/v1/status",
            "/health?detail=1",
            "/v1/models/load",
            "/v1/models/unload",
        ] {
            assert_eq!(
                server
                    .authorize(&mut request(path, false, None))
                    .unwrap_err()
                    .status,
                401
            );
            assert!(
                server
                    .authorize(&mut request(path, false, Some("b")))
                    .is_err()
            );
            assert!(
                server
                    .authorize(&mut request(path, false, Some("a")))
                    .is_ok()
            );
            assert_eq!(
                server
                    .authorize(&mut request(path, true, Some("a")))
                    .unwrap_err()
                    .status,
                403
            );
        }
        for path in [
            "/health",
            "/v1/models",
            "/v1/messages",
            "/v1/responses",
            "/v1/chat/completions",
            "/unknown",
        ] {
            assert!(server.authorize(&mut request(path, true, None)).is_err());
            assert!(
                server
                    .authorize(&mut request(path, true, Some("a")))
                    .is_err()
            );
            let mut r = request(path, true, Some("b"));
            server.authorize(&mut r).unwrap();
            assert!(r.credential.is_none());
        }
        server.access.as_mut().unwrap().allow_remote_admin = true;
        assert!(
            server
                .authorize(&mut request("/metrics", true, Some("a")))
                .is_ok()
        );
    }
}
