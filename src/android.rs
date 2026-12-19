//! Setting up secure connections on Android.
//!
//! Certificates are checked by the system, which on Android is reached through the JVM.
//! Call [`init_with_env`] or [`init_with_refs`] once, before the first request to an
//! `https` address; until then such requests fail with [`crate::Error::NotInitialized`].
//! Plain `http` addresses, such as a model server on the local network, need no setup.
//!
//! The application also has to include the small Kotlin part of `rustls-platform-verifier`
//! in its build; the readme shows how.

use std::sync::atomic::{AtomicBool, Ordering};

/// The JNI bindings these functions take, so that the caller's types match.
pub use jni;

use jni::objects::{Global, JClassLoader, JObject};

static READY: AtomicBool = AtomicBool::new(false);

/// Sets up the certificate checks from a JNI environment and the application context.
pub fn init_with_env(env: &mut jni::Env, context: JObject) -> Result<(), jni::errors::Error> {
    rustls_platform_verifier::android::init_with_env(env, context)?;
    READY.store(true, Ordering::Release);
    Ok(())
}

/// Sets up the certificate checks from references the application already holds.
pub fn init_with_refs(
    java_vm: jni::JavaVM,
    context: Global<JObject<'static>>,
    loader: Global<JClassLoader<'static>>,
) {
    rustls_platform_verifier::android::init_with_refs(java_vm, context, loader);
    READY.store(true, Ordering::Release);
}

/// Whether requests to `https` addresses may be sent.
pub fn is_initialized() -> bool {
    READY.load(Ordering::Acquire)
}
