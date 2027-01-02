// Design: "Device model and backends", Checked Tetrabridge GPU views; ADR-0099, ADR-0109, ADR-0110.
//! The checked Tetrabridge adapter (feature `tetrabridge`).

use tetrabridge::Context;

use crate::{Client, DeviceError, Result};

impl Client {
    /// Stub; M27.T2 implements it.
    pub fn from_bridge(_context: &Context) -> Result<Self> {
        Err(DeviceError::UnsupportedBackend("stub"))
    }
}
